#include "rvx/reserve/divergence.hpp"

#include "rvx/mc/lsm.hpp"
#include "rvx/mc/lsm_upper.hpp"
#include "rvx/mc/path_generator.hpp"
#include "rvx/risk/risk_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <variant>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

const double kNaN = std::numeric_limits<double>::quiet_NaN();

trade::BermudanSwaption as_bermudan(const risk::Trade& t) {
    if (const auto* e = std::get_if<trade::EuropeanSwaption>(&t)) {
        e->validate();
        trade::BermudanSwaption b;
        b.exercise_times = {e->expiry};
        b.end = e->leg.end;
        b.freq = e->leg.freq;
        b.strike = e->strike;
        b.payer = e->payer;
        b.notional = e->notional;
        b.validate();
        return b;
    }
    const auto& b = std::get<trade::BermudanSwaption>(t);
    b.validate();
    return b;
}

std::string fmt(const char* f, double v) {
    char buf[96];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

VariantValue make_value(const Variant& v) {
    VariantValue out;
    out.name = v.name;
    out.family = v.family;
    out.group = v.group;
    out.in_reserve = v.in_reserve;
    if (v.family == Family::Lgm) out.kappa = v.kappa;
    return out;
}

void set_priced(VariantValue& out, double raw, double raw_se, double own_european, double premium, double premium_se, double floor) {
    out.priced = true;
    out.raw = raw;
    out.raw_se = raw_se;
    out.own_european = own_european;
    out.switch_premium = premium;
    out.switch_premium_se = premium_se;
    out.normalised = floor + premium;
    out.normalised_se = premium_se;
}

// A variant after calibration (and, for LGM, the cheap grid pricing) but before the secondary-fit rule and any Monte Carlo.
struct Prepared {
    Variant variant;
    VariantValue value;
    bool clean{false};                                    // clean calibration: counts in the reference RMSE and may be admitted
    std::optional<calib::CheyetteCalibrationResult> cheyette_cal;
};

// The secondary RMSE that enters the admissibility rule of an LGM variant is the metric of the kappa fit: LGM calibrated to the strip with `metric_mode` (default Atm) at the variant's
// kappa. A StrikeMatched variant (the desk, the band) is thus scored like the fit that produced its kappa, independently of the trade's strike; the RMSE of its own StrikeMatched
// calibration (which absorbs the smile of an off-ATM strike) is reported separately as secondary_rmse_own_bp.
Prepared prepare_lgm(const Variant& v, const risk::MarketState& state, const trade::BermudanSwaption& b, double floor, const model::LgmGridOptions& grid,
                     const std::vector<SecondaryInstrument>& secondary, calib::LgmCalibMode metric_mode) {
    Prepared p;
    p.variant = v;
    VariantValue& out = p.value;
    out = make_value(v);
    try {
        const auto cal = calib::calibrate_lgm(state.curve(), state.cube(), b, v.kappa, v.lgm_mode);
        out.calib_status = cal.all_exact() ? "exact" : "floored";
        if (!secondary.empty()) {
            out.secondary_rmse_own_bp = secondary_rmse_bp(cal.model, secondary);
            if (v.lgm_mode == metric_mode) {
                out.secondary_rmse_bp = out.secondary_rmse_own_bp;
            } else {
                const auto mcal = calib::calibrate_lgm(state.curve(), state.cube(), b, v.kappa, metric_mode);
                out.secondary_rmse_bp = mcal.all_exact() ? secondary_rmse_bp(mcal.model, secondary) : kNaN;
            }
        }
        const auto res = model::lgm_bermudan_price(cal.model, b, grid);
        set_priced(out, res.price, 0.0, res.max_european, res.switch_premium, 0.0, floor);
        p.clean = cal.all_exact();
        out.admissible = p.clean;
        if (!out.admissible) out.reason = "LGM strip calibration has " + std::to_string(cal.violations.size()) + " floored zeta cell(s)";
    } catch (const std::exception& e) {
        out.calib_status = "error";
        out.admissible = false;
        p.clean = false;
        out.reason = std::string("LGM calibration or pricing failed: ") + e.what();
    }
    return p;
}

Prepared prepare_cheyette(const Variant& v, const risk::MarketState& state, const trade::BermudanSwaption& b, const std::vector<SecondaryInstrument>& secondary) {
    Prepared p;
    p.variant = v;
    VariantValue& out = p.value;
    out = make_value(v);
    try {
        p.cheyette_cal.emplace(calib::calibrate_cheyette(state.curve(), state.cube(), b, v.cheyette));
    } catch (const std::exception& e) {
        out.calib_status = "error";
        out.reason = std::string("Cheyette calibration failed: ") + e.what();
        return p;
    }
    const calib::CheyetteCalibrationResult& cal = *p.cheyette_cal;
    out.calib_status = calib::to_string(cal.status);
    out.calib_rmse_bp = cal.rmse_bp;
    out.cheyette_b = cal.b;
    if (!secondary.empty()) {
        try {
            out.secondary_rmse_bp = out.secondary_rmse_own_bp = secondary_rmse_bp(cal.model, secondary);
        } catch (const std::exception&) {
            out.secondary_rmse_bp = out.secondary_rmse_own_bp = kNaN;
        }
    }
    std::string why;
    if (cal.status != calib::CheyetteCalibStatus::Converged) why += std::string("calibration status ") + calib::to_string(cal.status) + "; ";
    if (!cal.all_exact()) why += std::to_string(cal.violations.size()) + " NoRoot expiry(ies); ";
    if (v.cheyette.mode == calib::CheyetteCalibMode::Full && cal.at_bound) why += "skew b at a bound; ";
    if (!why.empty()) {
        out.admissible = false;
        out.reason = why.substr(0, why.size() - 2); // not priced: the model is not the one the variant names
        return p;
    }
    p.clean = true;
    out.admissible = true;
    return p;
}

// Monte Carlo pricing of a Cheyette variant whose calibration is clean and which passed the secondary-fit rule (the Andersen-Broadie gap rule is applied here).
void price_cheyette(Prepared& p, const trade::BermudanSwaption& b, double floor, const McSettings& mcs, bool run_ab) {
    const Variant& v = p.variant;
    VariantValue& out = p.value;
    const calib::CheyetteCalibrationResult& cal = *p.cheyette_cal;

    mc::CheyetteSimOptions reg_so;
    reg_so.steps_per_year = mcs.steps_per_year;
    reg_so.n_threads = mcs.n_threads;
    mc::CheyetteSimOptions prc_so = reg_so;
    prc_so.rqmc_replicates = mcs.pricing_replicates;
    mc::LsmReplicatedOptions ro;
    ro.n_rules = mcs.n_rules;
    ro.n_regression = mcs.n_regression;
    ro.n_pricing = mcs.n_pricing;
    ro.seed = mcs.seed;
    ro.lsm.basis = mc::LsmBasis::two_factor();
    ro.lsm.pricing_replicates = mcs.pricing_replicates;
    const auto rep = mc::lsm_price_rule_replicated(b, mc::CheyetteGenerator(cal.model, reg_so), mc::CheyetteGenerator(cal.model, prc_so), ro);
    std::vector<double> euro, premium;
    for (const auto& r : rep.rules) {
        euro.push_back(r.max_european);
        premium.push_back(r.low - r.max_european);
    }
    const mc::MeanSe pm = mc::mean_and_se(premium, 1);
    set_priced(out, rep.low, rep.low_se, mc::mean_and_se(euro, 1).mean, pm.mean, pm.se, floor);
    out.admissible = true;

    if (v.ab_bound && run_ab) {
        mc::CheyetteSimOptions po = reg_so;
        po.rng = mc::RngKind::Pseudo;
        mc::LsmUpperOptions uo;
        uo.n_outer = mcs.ab_outer;
        uo.n_inner = mcs.ab_inner;
        uo.n_threads = mcs.n_threads;
        const mc::LsmResult& first = rep.rules.front();
        const auto up = mc::lsm_upper_bound(first, mc::CheyetteGenerator(cal.model, po), mcs.ab_seed, uo);
        out.has_ab = true;
        out.ab_gap = up.gap;
        out.ab_gap_se = up.gap_se;
        out.ab_gap_rel = first.low > 0.0 ? up.gap / first.low : (up.gap > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        if (!(out.ab_gap_rel < mcs.max_ab_gap)) {
            out.admissible = false;
            out.reason = "Andersen-Broadie gap " + fmt("%.3f", 100.0 * out.ab_gap_rel) + "% of the price >= " + fmt("%.3f", 100.0 * mcs.max_ab_gap) + "%";
        }
    }
}

std::string kappa_flags_text(const KappaImplied& k) {
    std::string s;
    auto add = [&](const char* t) {
        if (!s.empty()) s += "; ";
        s += t;
    };
    if (k.at_grid_edge) add("kappa* at the scan edge");
    if (k.open_low) add("band open low");
    if (k.open_high) add("band open high");
    if (!k.identified()) add("kappa not identified");
    return s;
}

std::string csv_text(std::string s) {
    for (char& c : s)
        if (c == ',' || c == '"' || c == '\n') c = ';';
    return s;
}

} // namespace

SecondaryVerdict secondary_fit_rule(const std::vector<SecondaryCheck>& checks, double delta_bp) {
    if (!(delta_bp >= 0.0) || !std::isfinite(delta_bp)) bad("secondary_fit_rule: delta_bp must be finite and >= 0.");
    SecondaryVerdict out;
    out.excluded.assign(checks.size(), false);
    double ref = std::numeric_limits<double>::infinity();
    for (const auto& c : checks)
        if (c.clean && std::isfinite(c.rmse_bp)) ref = std::min(ref, c.rmse_bp);
    if (!std::isfinite(ref)) return out;
    out.reference_bp = ref;
    out.applied = true;
    for (std::size_t i = 0; i < checks.size(); ++i)
        if (checks[i].clean && !checks[i].exempt && !(checks[i].rmse_bp <= ref + delta_bp)) out.excluded[i] = true;
    return out;
}

const VariantValue* TradeValuation::find(const std::string& name) const {
    for (const auto& v : variants)
        if (v.name == name) return &v;
    return nullptr;
}

TradeValuation value_trade(const Position& position, const risk::MarketState& state, const ModelSet& models, const ValuationOptions& options, const Progress& progress) {
    if (!std::isfinite(position.quantity)) bad("value_trade: quantity must be finite.");
    const trade::BermudanSwaption b = as_bermudan(position.trade);
    TradeValuation tv;
    tv.id = position.id;
    tv.description = risk::describe(position.trade);
    tv.trade = position.trade;
    tv.quantity = position.quantity;
    tv.notional = risk::trade_notional(position.trade);
    tv.n_exercises = b.n_exercises();
    tv.bermudan = std::holds_alternative<trade::BermudanSwaption>(position.trade);

    // European floor on the cube
    const risk::SabrEuropeanPricer sabr;
    tv.sabr_floor = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < b.n_exercises(); ++k) {
        const double p = sabr.price(risk::Trade(b.coterminal(k)), state);
        tv.sabr_european.push_back(p);
        tv.sabr_floor = std::max(tv.sabr_floor, p);
    }

    // market-implied kappa and band
    std::optional<std::pair<double, double>> band;
    tv.desk_kappa = models.options().default_kappa;
    if (b.n_exercises() >= 2) {
        try {
            tv.kappa = options.kappa_fixed ? *options.kappa_fixed : fit_kappa_implied(state.curve(), state.cube(), b, options.kappa);
        } catch (const std::exception& e) {
            throw std::runtime_error("value_trade (" + position.id + "): the market-implied kappa fit failed: " + e.what());
        }
        tv.has_kappa_fit = true;
        tv.kappa_shift = options.kappa_shift;
        tv.desk_kappa = tv.kappa.kappa_star + options.kappa_shift;
        tv.band_lo = tv.kappa.band_lo + options.kappa_shift;
        tv.band_hi = tv.kappa.band_hi + options.kappa_shift;
        band = std::make_pair(tv.band_lo, tv.band_hi);
    } else {
        tv.band_lo = tv.band_hi = tv.desk_kappa;
    }

    if (tv.has_kappa_fit) tv.kappa_flags = kappa_flags_text(tv.kappa);

    // secondary set of the trade (the same for every variant); a single-exercise trade may have none (every secondary tenor co-terminal), then no RMSE is reported
    std::vector<SecondaryInstrument> secondary;
    if (b.n_exercises() >= 2) {
        secondary = make_secondary_set(state.curve(), state.cube(), b, options.kappa);
    } else {
        try {
            secondary = make_secondary_set(state.curve(), state.cube(), b, options.kappa);
        } catch (const std::exception&) {
            secondary.clear();
        }
    }
    tv.n_secondary = secondary.size();

    // calibrate every variant (and price the LGM ones on the grid, cheap), score it on the secondary set
    std::vector<Prepared> prep;
    for (const Variant& v : models.variants(tv.desk_kappa, band)) {
        if (v.family == Family::Lgm) prep.push_back(prepare_lgm(v, state, b, tv.sabr_floor, models.options().lgm_grid, secondary, options.kappa.mode));
        else prep.push_back(prepare_cheyette(v, state, b, secondary));
    }

    // secondary-fit rule: reference = minimum RMSE over the clean variants, delta shared with the kappa band; the desk is exempt, single-exercise trades are exempt (reported only)
    std::vector<SecondaryCheck> checks;
    for (const Prepared& p : prep) checks.push_back({p.value.secondary_rmse_bp, p.clean, p.variant.group == Group::Desk});
    const double delta = options.kappa.delta_bp;
    const SecondaryVerdict verdict = secondary_fit_rule(checks, delta);
    tv.secondary_delta_bp = delta;
    tv.secondary_reference_bp = verdict.reference_bp;
    tv.secondary_rule = options.secondary_rule && b.n_exercises() >= 2 && verdict.applied;
    if (tv.secondary_rule) {
        for (std::size_t i = 0; i < prep.size(); ++i) {
            if (!verdict.excluded[i]) continue;
            VariantValue& val = prep[i].value;
            val.admissible = false;
            val.secondary_excluded = true;
            val.reason = std::isfinite(val.secondary_rmse_bp)
                             ? "secondary fit: RMSE " + fmt("%.2f", val.secondary_rmse_bp) + " bp > reference " + fmt("%.2f", verdict.reference_bp) + " bp + delta " + fmt("%.2f", delta) + " bp"
                             : std::string("secondary fit: RMSE not computable (infeasible strip calibration or a model vol outside the no-arbitrage range)");
        }
    }

    // Monte Carlo for the admitted Cheyette variants only
    for (Prepared& p : prep) {
        if (p.variant.family == Family::Cheyette && p.clean) {
            if (p.value.secondary_excluded) {
                if (progress && p.variant.run_mc) progress(position.id + ": " + p.variant.name + " (" + p.value.reason + "; MC skipped)");
            } else if (!p.variant.run_mc) {
                p.value.admissible = false;
                p.value.reason = "not priced: Monte Carlo restricted to the default Cheyette variant (cost control)";
            } else {
                const VariantValue* cached = options.cache ? options.cache->find(position.id, p.variant.name) : nullptr;
                if (cached) {
                    p.value = *cached;
                } else {
                    if (progress) progress(position.id + ": " + p.variant.name);
                    price_cheyette(p, b, tv.sabr_floor, models.options().mc, options.run_ab);
                    if (options.cache) options.cache->store(position.id, p.value);
                }
            }
        }
        tv.variants.push_back(std::move(p.value));
    }
    {
        VariantValue f;
        f.name = "sabr_floor";
        f.family = Family::SabrEuropean;
        f.group = Group::Floor;
        f.in_reserve = false;
        f.admissible = true;
        f.calib_status = "market";
        set_priced(f, tv.sabr_floor, 0.0, tv.sabr_floor, 0.0, 0.0, tv.sabr_floor);
        tv.variants.push_back(f);
    }
    attach_divergence(tv, std::numeric_limits<double>::quiet_NaN());
    return tv;
}

std::vector<TradeValuation> value_book(const std::vector<Position>& book, const risk::MarketState& state, const ModelSet& models, const ValuationOptions& options,
                                       const Progress& progress) {
    std::vector<TradeValuation> out;
    out.reserve(book.size());
    for (const auto& p : book) {
        if (progress) progress("valuing " + p.id);
        out.push_back(value_trade(p, state, models, options, progress));
    }
    return out;
}

double desk_parallel_vega(const risk::MarketState& state, const TradeValuation& tv, const ModelSet& models) {
    risk::BookEntry e{tv.id, tv.trade, 1.0, nullptr};
    if (tv.bermudan) {
        risk::LgmPricerOptions po;
        po.kappa = tv.desk_kappa;
        po.mode = calib::LgmCalibMode::StrikeMatched;
        po.grid = models.options().lgm_grid;
        e.pricer = std::make_shared<risk::LgmBermudanPricer>(po);
    } else {
        e.pricer = std::make_shared<risk::SabrEuropeanPricer>();
    }
    risk::RiskOptions ro;
    ro.gamma = false;
    ro.bucketed_dv01 = false;
    ro.parallel_vega = true;
    ro.bucketed_vega = false;
    ro.sabr_params = false;
    ro.dynamics_deltas = false;
    ro.held_zeta = false;
    return risk::RiskEngine(ro).risk(e, state).vega_parallel;
}

void attach_divergence(TradeValuation& tv, double desk_vega_per_bp) {
    tv.desk_vega_per_bp = desk_vega_per_bp;
    const VariantValue& d = tv.variants.front();
    const bool vega_ok = std::isfinite(desk_vega_per_bp) && desk_vega_per_bp != 0.0;
    for (auto& v : tv.variants) {
        v.raw_div = v.priced && d.priced ? v.raw - d.raw : kNaN;
        v.norm_div = v.priced && d.priced ? v.normalised - d.normalised : kNaN;
        v.raw_div_bp = 1e4 * v.raw_div / tv.notional;
        v.norm_div_bp = 1e4 * v.norm_div / tv.notional;
        v.raw_div_rel = d.priced && d.raw != 0.0 ? v.raw_div / d.raw : kNaN;
        v.norm_div_rel = d.priced && d.normalised != 0.0 ? v.norm_div / d.normalised : kNaN;
        v.raw_div_vega_bp = vega_ok ? v.raw_div / desk_vega_per_bp : kNaN;
        v.norm_div_vega_bp = vega_ok ? v.norm_div / desk_vega_per_bp : kNaN;
    }
}

void write_models_csv(const std::vector<TradeValuation>& valuations, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_models_csv: cannot write " + path);
    std::fprintf(f, "trade_id,description,quantity,notional,desk_kappa,band_lo,band_hi,sabr_floor_bp,family,variant,group,in_reserve,kappa,admissible,priced,reason,raw_bp,raw_se_bp,"
                    "own_european_bp,switch_premium_bp,switch_premium_se_bp,normalised_bp,normalised_se_bp,raw_div_bp,norm_div_bp,raw_div_rel,norm_div_rel,raw_div_vega_bp,"
                    "norm_div_vega_bp,calib_status,calib_rmse_bp,cheyette_b,ab_gap_bp,ab_gap_se_bp,ab_gap_rel,secondary_rmse_bp,secondary_rmse_own_bp,secondary_reference_bp,secondary_excluded,kappa_flags\n");
    for (const auto& tv : valuations) {
        const double sc = 1e4 / tv.notional;
        for (const auto& v : tv.variants)
            std::fprintf(f, "%s,%s,%g,%.0f,%.8g,%.8g,%.8g,%.6f,%s,%s,%s,%d,%.8g,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6g,%.6g,%.6g,%.6g,%s,%.6f,%.6f,%.6f,%.6f,%.6g,%.6f,%.6f,%.6f,%d,%s\n",
                         csv_text(tv.id).c_str(), csv_text(tv.description).c_str(), tv.quantity, tv.notional, tv.desk_kappa, tv.band_lo, tv.band_hi, sc * tv.sabr_floor,
                         to_string(v.family), v.name.c_str(), to_string(v.group), v.in_reserve ? 1 : 0, v.kappa, v.admissible ? 1 : 0, v.priced ? 1 : 0,
                         csv_text(v.reason).c_str(), sc * v.raw, sc * v.raw_se, sc * v.own_european, sc * v.switch_premium, sc * v.switch_premium_se, sc * v.normalised,
                         sc * v.normalised_se, v.raw_div_bp, v.norm_div_bp, v.raw_div_rel, v.norm_div_rel, v.raw_div_vega_bp, v.norm_div_vega_bp, v.calib_status.c_str(),
                         v.calib_rmse_bp, v.cheyette_b, v.has_ab ? sc * v.ab_gap : kNaN, v.has_ab ? sc * v.ab_gap_se : kNaN, v.ab_gap_rel, v.secondary_rmse_bp,
                         v.secondary_rmse_own_bp, tv.secondary_reference_bp, v.secondary_excluded ? 1 : 0, csv_text(tv.kappa_flags).c_str());
    }
    std::fclose(f);
}

void write_kappa_csv(const std::vector<TradeValuation>& valuations, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_kappa_csv: cannot write " + path);
    std::fprintf(f, "trade_id,row_type,kappa,rmse_bp,feasible,in_band,kappa_star,rmse_star_bp,band_lo,band_hi,open_low,open_high,at_grid_edge,delta_bp,n_instruments,note\n");
    for (const auto& tv : valuations) {
        if (!tv.has_kappa_fit) continue;
        const KappaImplied& k = tv.kappa;
        for (const auto& p : k.curve)
            std::fprintf(f, "%s,curve,%.6f,%.6f,%d,%d,,,,,,,,,,%s\n", csv_text(tv.id).c_str(), p.kappa, p.rmse_bp, p.ok ? 1 : 0, p.ok && p.kappa >= k.band_lo && p.kappa <= k.band_hi ? 1 : 0,
                         csv_text(p.note).c_str());
        std::fprintf(f, "%s,summary,,,,,%.8f,%.6f,%.8f,%.8f,%d,%d,%d,%.4f,%zu,\n", csv_text(tv.id).c_str(), k.kappa_star, k.rmse_star_bp, k.band_lo, k.band_hi, k.open_low ? 1 : 0,
                     k.open_high ? 1 : 0, k.at_grid_edge ? 1 : 0, k.delta_bp, k.n_instruments);
    }
    std::fclose(f);
}

} // namespace rvx::reserve
