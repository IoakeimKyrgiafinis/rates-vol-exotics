#include "rvx/reserve/stress.hpp"

#include "rvx/vol/sabr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

constexpr double kRhoClip = 0.99;

StressScenario scenario(const char* name, StressKind k, double p) { return {name, k, p}; }

// The valuation restricted to the reduced model set of the stress runs: the Cheyette default variant only (none for a single-exercise trade, whose normalised reserve is 0).
TradeValuation reduced_copy(const TradeValuation& tv, const std::string& default_name) {
    TradeValuation out = tv;
    out.variants.clear();
    for (const auto& v : tv.variants) {
        if (v.group == Group::Factor && (tv.n_exercises < 2 || v.name != default_name)) continue;
        out.variants.push_back(v);
    }
    return out;
}

} // namespace

const char* to_string(StressKind k) noexcept {
    switch (k) {
    case StressKind::Base: return "base";
    case StressKind::ParallelVol: return "parallel_vol";
    case StressKind::SmileNu: return "smile_nu";
    case StressKind::SmileRho: return "smile_rho";
    case StressKind::CurveTwist: return "curve_twist";
    case StressKind::KappaShift: return "kappa_shift";
    }
    return "?";
}

std::vector<StressScenario> default_stress_scenarios() {
    return {scenario("base", StressKind::Base, 0.0),
            scenario("vol +20bp", StressKind::ParallelVol, 20e-4),
            scenario("vol -20bp", StressKind::ParallelVol, -20e-4),
            scenario("nu x0.5", StressKind::SmileNu, 0.5),
            scenario("nu x1.5", StressKind::SmileNu, 1.5),
            scenario("rho +0.2", StressKind::SmileRho, 0.2),
            scenario("rho -0.2", StressKind::SmileRho, -0.2),
            scenario("steepener", StressKind::CurveTwist, 25e-4),
            scenario("flattener", StressKind::CurveTwist, -25e-4),
            scenario("kappa +0.02", StressKind::KappaShift, 0.02),
            scenario("kappa -0.02", StressKind::KappaShift, -0.02)};
}

std::vector<double> twist_shifts(const std::vector<double>& tenors, double short_shift, double long_shift, double t_short, double t_long) {
    if (!(t_short < t_long)) bad("twist_shifts: t_short must be < t_long.");
    std::vector<double> out;
    for (double t : tenors) {
        const double w = std::clamp((t - t_short) / (t_long - t_short), 0.0, 1.0);
        out.push_back(short_shift + (long_shift - short_shift) * w);
    }
    return out;
}

risk::MarketState smile_stressed(const risk::MarketState& state, double nu_multiplier, double rho_shift) {
    if (!(nu_multiplier >= 0.0) || !std::isfinite(nu_multiplier)) bad("smile_stressed: nu_multiplier must be finite and >= 0.");
    if (!std::isfinite(rho_shift)) bad("smile_stressed: rho_shift must be finite.");
    const vol::SabrCube& cube = state.cube();
    std::vector<vol::SabrCubeCell> cells;
    for (std::size_t i = 0; i < cube.expiries().size(); ++i)
        for (std::size_t j = 0; j < cube.tenors().size(); ++j) {
            const vol::SabrCubeCell& c = cube.cell(i, j);
            vol::SabrCubeCell n = c;
            n.params.nu = c.params.nu * nu_multiplier;
            n.params.rho = std::clamp(c.params.rho + rho_shift, -kRhoClip, kRhoClip);
            n.params.alpha = vol::sabr_atm_alpha(c.forward, c.expiry, cube.cell_atm_vol(i, j), n.params.beta, n.params.rho, n.params.nu, n.params.shift);
            cells.push_back(n);
        }
    return risk::MarketState(state.par(), std::move(cells), state.dynamics(), cube.fixed_freq(), state.options());
}

risk::MarketState apply_market_stress(const risk::MarketState& state, const StressScenario& sc) {
    switch (sc.kind) {
    case StressKind::Base:
    case StressKind::KappaShift: return state;
    case StressKind::ParallelVol: return state.bumped_all_atm_vol(sc.param);
    case StressKind::SmileNu: return smile_stressed(state, sc.param, 0.0);
    case StressKind::SmileRho: return smile_stressed(state, 1.0, sc.param);
    case StressKind::CurveTwist: {
        const auto shifts = twist_shifts(state.par().tenors, -sc.param, sc.param);
        risk::MarketState s = state;
        for (std::size_t i = 0; i < shifts.size(); ++i)
            if (shifts[i] != 0.0) s = s.bumped_pillar(i, shifts[i]);
        return s;
    }
    }
    bad("apply_market_stress: unknown scenario kind.");
}

StressResult run_stress(const risk::MarketState& base, const std::vector<TradeValuation>& base_valuations, const ModelSet& models, const std::vector<StressScenario>& scenarios,
                        const StressOptions& options, const Progress& progress) {
    if (scenarios.empty()) bad("run_stress: the scenario list is empty.");
    if (base_valuations.empty()) bad("run_stress: base_valuations is empty.");
    options.reserve.validate();
    const ModelSet reduced = models.mc_default_only();
    const ModelSet lgm_only = models.without_cheyette();
    const std::string default_name = models.default_cheyette_name();

    std::vector<TradeValuation> base_reduced;
    std::vector<ReserveInput> base_inputs;
    std::vector<TradeReserve> base_reserves;
    for (const auto& tv : base_valuations) {
        base_reduced.push_back(reduced_copy(tv, default_name));
        base_inputs.push_back(make_reserve_input(base_reduced.back(), ReserveBasis::Normalised));
        base_reserves.push_back(compute_reserve(base_inputs.back(), options.reserve));
    }
    const BookReserve base_book = book_reserve(base_inputs, base_reserves, options.reserve);

    StressResult result;

    auto make_result = [&](const StressScenario& sc, const std::vector<TradeValuation>& vals) {
        StressScenarioResult out;
        out.scenario = sc;
        std::vector<ReserveInput> inputs;
        std::vector<TradeReserve> reserves;
        for (std::size_t i = 0; i < vals.size(); ++i) {
            const TradeValuation& tv = vals[i];
            inputs.push_back(make_reserve_input(tv, ReserveBasis::Normalised));
            reserves.push_back(compute_reserve(inputs.back(), options.reserve));
            const TradeReserve& r = reserves.back();
            StressTradeRow row;
            row.trade_id = tv.id;
            row.quantity = tv.quantity;
            row.desk_value = tv.desk().raw;
            row.pnl = tv.quantity * (tv.desk().raw - base_valuations[i].desk().raw);
            row.defined = r.defined;
            row.reserve = r.defined ? r.reserve : 0.0;
            row.half_range = r.defined ? r.half_range : 0.0;
            row.min_variant = r.min_variant;
            row.max_variant = r.max_variant;
            row.binding_variant = r.binding_variant;
            row.kappa_star = tv.desk_kappa;
            row.band_lo = tv.band_lo;
            row.band_hi = tv.band_hi;
            row.kappa_flags = tv.kappa_flags;
            if (tv.n_exercises >= 2 && sc.kind != StressKind::Base)
                row.ordering_changed = r.min_variant != base_reserves[i].min_variant || r.max_variant != base_reserves[i].max_variant;
            out.book_pnl += row.pnl;
            if (row.ordering_changed) ++out.n_ordering_changes;
            out.trades.push_back(std::move(row));
        }
        const BookReserve bk = book_reserve(inputs, reserves, options.reserve);
        out.book_reserve = bk.reserve;
        out.book_reserve_netted = bk.reserve_netted;
        out.n_undefined = bk.n_undefined;
        out.delta_reserve = bk.reserve - base_book.reserve;
        return out;
    };

    {
        result.base_full = make_result({"base (full set)", StressKind::Base, 0.0}, base_valuations);
        result.base_full.model_set = "full";
        result.base_full.delta_reserve = 0.0;
        result.base_full_reserve = result.base_full.book_reserve;
    }

    for (const StressScenario& sc : scenarios) {
        if (progress) progress("stress: " + sc.name);
        if (sc.kind == StressKind::Base) {
            result.scenarios.push_back(make_result(sc, base_reduced));
            continue;
        }
        const risk::MarketState market = apply_market_stress(base, sc);
        std::vector<TradeValuation> vals;
        for (std::size_t i = 0; i < base_valuations.size(); ++i) {
            const TradeValuation& b0 = base_valuations[i];
            const Position pos{b0.id, b0.trade, b0.quantity};
            ValuationOptions vo = options.valuation;
            vo.run_ab = false;
            vo.cache = nullptr;
            vo.kappa_fixed.reset();
            vo.kappa_shift = 0.0;
            TradeValuation tv;
            if (sc.kind == StressKind::KappaShift) {
                if (b0.has_kappa_fit) {
                    vo.kappa_fixed = b0.kappa;
                    vo.kappa_shift = sc.param;
                }
                vo.secondary_rule = false; // the LGM kappa is moved away from its fit on purpose
                tv = value_trade(pos, market, lgm_only, vo, progress);
                if (b0.n_exercises >= 2) {
                    std::vector<VariantValue> fac;
                    for (const auto& v : base_reduced[i].variants)
                        if (v.group == Group::Factor) fac.push_back(v);
                    tv.variants.insert(tv.variants.end() - 1, fac.begin(), fac.end()); // before the sabr_floor row
                }
            } else {
                if (!options.refit_kappa && b0.has_kappa_fit) vo.kappa_fixed = b0.kappa;
                tv = value_trade(pos, market, b0.n_exercises < 2 ? lgm_only : reduced, vo, progress);
            }
            vals.push_back(std::move(tv));
        }
        result.scenarios.push_back(make_result(sc, vals));
    }
    return result;
}

void write_stress_csv(const StressResult& result, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_stress_csv: cannot write " + path);
    std::fprintf(f, "scenario,kind,param,trade_id,quantity,desk_value,pnl,defined,reserve,half_range,min_variant,max_variant,binding_variant,ordering_changed,kappa_star,band_lo,band_hi,"
                    "reserve_netted,delta_reserve,n_ordering_changes,model_set,kappa_flags\n");
    auto clean = [](std::string s) {
        for (char& c : s)
            if (c == ',' || c == '"') c = ';';
        return s;
    };
    auto write_scenario = [&](const StressScenarioResult& s) {
        for (const auto& t : s.trades)
            std::fprintf(f, "%s,%s,%g,%s,%g,%.4f,%.4f,%d,%.4f,%.4f,%s,%s,%s,%d,%.6f,%.6f,%.6f,,,,%s,%s\n", clean(s.scenario.name).c_str(), to_string(s.scenario.kind), s.scenario.param,
                         clean(t.trade_id).c_str(), t.quantity, t.desk_value, t.pnl, t.defined ? 1 : 0, t.reserve, t.half_range, t.min_variant.c_str(), t.max_variant.c_str(),
                         t.binding_variant.c_str(), t.ordering_changed ? 1 : 0, t.kappa_star, t.band_lo, t.band_hi, s.model_set.c_str(), clean(t.kappa_flags).c_str());
        std::fprintf(f, "%s,%s,%g,BOOK,,,%.4f,,%.4f,,,,,,,,,%.4f,%.4f,%zu,%s,\n", clean(s.scenario.name).c_str(), to_string(s.scenario.kind), s.scenario.param, s.book_pnl, s.book_reserve,
                     s.book_reserve_netted, s.delta_reserve, s.n_ordering_changes, s.model_set.c_str());
    };
    write_scenario(result.base_full);
    for (const auto& s : result.scenarios) write_scenario(s);
    std::fclose(f);
}

} // namespace rvx::reserve
