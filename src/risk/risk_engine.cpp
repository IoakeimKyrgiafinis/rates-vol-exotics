#include "rvx/risk/risk_engine.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <utility>

namespace rvx::risk {
namespace {
int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
} // namespace


namespace {

constexpr double kBp = 1e-4;

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

void positive(double v, const char* name) {
    if (!(v > 0.0) || !std::isfinite(v)) bad(std::string("BumpSizes: ") + name + " must be finite and > 0.");
}

// ---- scenario plan --------------------------------------------------------------------------------------------------------------------------------------

enum class Kind { Base, Parallel, Pillar, AllVol, CellVol, CellRho, CellNu };

struct Spec {
    Kind kind{Kind::Base};
    SmileDynamics dyn{SmileDynamics::StickyAtm};
    std::size_t i{}, j{};
    double h{};
    bool curve{false}; // a curve scenario under the state's dynamics: the ones the held-calibration pricers revalue
    std::string label;
};

struct Plan {
    std::vector<Spec> specs;
    int base{-1}, par_up{-1}, par_dn{-1}, gam_up{-1}, gam_dn{-1}, vol_up{-1}, vol_dn{-1};
    std::vector<int> pil_up, pil_dn;
    std::vector<int> dyn_up, dyn_dn; // one pair per RiskOptions::dynamics (aliases of par_up / par_dn for the state's own dynamics)
    std::vector<int> cell_up, cell_dn, rho_up, rho_dn, nu_up, nu_dn; // per cell, row-major; -1 = side not scheduled (one-sided / skipped rho and nu cells)
    std::vector<SabrBumpKind> rho_kind, nu_kind;                       // per cell, row-major

    int add(Spec s) {
        specs.push_back(std::move(s));
        return static_cast<int>(specs.size()) - 1;
    }
};

std::string label(const char* what, double h) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s %+g", what, h);
    return buf;
}

std::string label_ij(const char* what, std::size_t i, std::size_t j, double h) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s (%zu, %zu) %+g", what, i, j, h);
    return buf;
}

SabrBumpKind bump_kind(bool up_ok, bool dn_ok) {
    if (up_ok && dn_ok) return SabrBumpKind::Central;
    if (up_ok) return SabrBumpKind::Forward;
    if (dn_ok) return SabrBumpKind::Backward;
    return SabrBumpKind::Skipped;
}

Plan make_plan(const RiskOptions& o, const MarketState& base) {
    Plan p;
    const SmileDynamics sd = base.dynamics();
    p.base = p.add({Kind::Base, sd, 0, 0, 0.0, true, "base"});
    p.par_up = p.add({Kind::Parallel, sd, 0, 0, +o.bumps.curve, true, label("parallel curve", +o.bumps.curve)});
    p.par_dn = p.add({Kind::Parallel, sd, 0, 0, -o.bumps.curve, true, label("parallel curve", -o.bumps.curve)});
    if (o.gamma) {
        p.gam_up = p.add({Kind::Parallel, sd, 0, 0, +o.bumps.gamma, true, label("parallel curve (gamma)", +o.bumps.gamma)});
        p.gam_dn = p.add({Kind::Parallel, sd, 0, 0, -o.bumps.gamma, true, label("parallel curve (gamma)", -o.bumps.gamma)});
    }
    if (o.bucketed_dv01)
        for (std::size_t k = 0; k < base.n_pillars(); ++k) {
            p.pil_up.push_back(p.add({Kind::Pillar, sd, k, 0, +o.bumps.curve, true, label_ij("pillar", k, 0, +o.bumps.curve)}));
            p.pil_dn.push_back(p.add({Kind::Pillar, sd, k, 0, -o.bumps.curve, true, label_ij("pillar", k, 0, -o.bumps.curve)}));
        }
    if (o.dynamics_deltas)
        for (SmileDynamics d : o.dynamics) {
            if (d == sd) {
                p.dyn_up.push_back(p.par_up);
                p.dyn_dn.push_back(p.par_dn);
            } else {
                const std::string nm = std::string("parallel curve, ") + to_string(d);
                p.dyn_up.push_back(p.add({Kind::Parallel, d, 0, 0, +o.bumps.curve, false, label(nm.c_str(), +o.bumps.curve)}));
                p.dyn_dn.push_back(p.add({Kind::Parallel, d, 0, 0, -o.bumps.curve, false, label(nm.c_str(), -o.bumps.curve)}));
            }
        }
    if (o.parallel_vega) {
        p.vol_up = p.add({Kind::AllVol, sd, 0, 0, +o.bumps.vol, false, label("parallel ATM vol", +o.bumps.vol)});
        p.vol_dn = p.add({Kind::AllVol, sd, 0, 0, -o.bumps.vol, false, label("parallel ATM vol", -o.bumps.vol)});
    }
    const std::size_t ne = base.cube().expiries().size(), nt = base.cube().tenors().size();
    for (std::size_t i = 0; i < ne; ++i)
        for (std::size_t j = 0; j < nt; ++j) {
            if (o.bucketed_vega) {
                p.cell_up.push_back(p.add({Kind::CellVol, sd, i, j, +o.bumps.vol, false, label_ij("ATM vol", i, j, +o.bumps.vol)}));
                p.cell_dn.push_back(p.add({Kind::CellVol, sd, i, j, -o.bumps.vol, false, label_ij("ATM vol", i, j, -o.bumps.vol)}));
            }
            if (o.sabr_params) {
                // a side of the bump that would leave the SABR domain (|rho| < 1, nu >= 0: the cube helpers throw there) is not scheduled
                const vol::SabrParams& sp = base.cube().cell(i, j).params;
                const double hr = o.bumps.rho, hn = o.bumps.nu;
                const SabrBumpKind rk = bump_kind(std::abs(sp.rho + hr) < 1.0, std::abs(sp.rho - hr) < 1.0);
                const SabrBumpKind nk = bump_kind(std::isfinite(sp.nu + hn), sp.nu - hn >= 0.0);
                p.rho_kind.push_back(rk);
                p.nu_kind.push_back(nk);
                const bool r_up = rk == SabrBumpKind::Central || rk == SabrBumpKind::Forward, r_dn = rk == SabrBumpKind::Central || rk == SabrBumpKind::Backward;
                const bool n_up = nk == SabrBumpKind::Central || nk == SabrBumpKind::Forward, n_dn = nk == SabrBumpKind::Central || nk == SabrBumpKind::Backward;
                p.rho_up.push_back(r_up ? p.add({Kind::CellRho, sd, i, j, +hr, false, label_ij("rho", i, j, +hr)}) : -1);
                p.rho_dn.push_back(r_dn ? p.add({Kind::CellRho, sd, i, j, -hr, false, label_ij("rho", i, j, -hr)}) : -1);
                p.nu_up.push_back(n_up ? p.add({Kind::CellNu, sd, i, j, +hn, false, label_ij("nu", i, j, +hn)}) : -1);
                p.nu_dn.push_back(n_dn ? p.add({Kind::CellNu, sd, i, j, -hn, false, label_ij("nu", i, j, -hn)}) : -1);
            }
        }
    return p;
}

MarketState build_state(const Spec& s, const MarketState& base) {
    switch (s.kind) {
    case Kind::Base: return base;
    case Kind::Parallel: return s.dyn == base.dynamics() ? base.bumped_parallel(s.h) : base.with_dynamics(s.dyn).bumped_parallel(s.h);
    case Kind::Pillar: return base.bumped_pillar(s.i, s.h);
    case Kind::AllVol: return base.bumped_all_atm_vol(s.h);
    case Kind::CellVol: return base.bumped_atm_vol(s.i, s.j, s.h);
    case Kind::CellRho: return base.bumped_rho(s.i, s.j, s.h);
    case Kind::CellNu: return base.bumped_nu(s.i, s.j, s.h);
    }
    bad("RiskEngine: unknown scenario.");
}

// ---- deterministic parallel loop with exception capture --------------------------------------------------------------------------------------------------

struct Failure {
    bool set{false};
    bool invalid{false};
    std::string msg;
};

// Runs f(k) for k in [0, n); the lowest-index failure is rethrown (same exception class) with `context(k)` prepended.
template <class F, class Ctx>
void parallel_for(std::size_t n, bool parallel, int n_threads, F&& f, Ctx&& context) {
    std::vector<Failure> fails(n);
    [[maybe_unused]] const int threads = parallel ? (n_threads > 0 ? n_threads : max_threads()) : 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (long k = 0; k < static_cast<long>(n); ++k) {
        try {
            f(static_cast<std::size_t>(k));
        } catch (const std::invalid_argument& e) {
            fails[static_cast<std::size_t>(k)] = {true, true, e.what()};
        } catch (const std::exception& e) {
            fails[static_cast<std::size_t>(k)] = {true, false, e.what()};
        }
    }
    for (std::size_t k = 0; k < n; ++k)
        if (fails[k].set) {
            const std::string m = "RiskEngine: " + context(k) + ": " + fails[k].msg;
            if (fails[k].invalid) throw std::invalid_argument(m);
            throw std::runtime_error(m);
        }
}

// ---- accumulation -----------------------------------------------------------------------------------------------------------------------------------------

void add_vec(std::vector<double>& acc, const std::vector<double>& x, double q) {
    if (acc.empty()) acc.assign(x.size(), 0.0);
    for (std::size_t k = 0; k < x.size(); ++k) acc[k] += q * x[k];
}

// acc += q x (scalars and vectors); standard errors accumulate as |q| se (no independence assumed).
void axpy(TradeRisk& acc, const TradeRisk& x, double q) {
    acc.price += q * x.price;
    acc.price_se += std::abs(q) * x.price_se;
    if (acc.pillar_tenors.empty()) acc.pillar_tenors = x.pillar_tenors;
    add_vec(acc.dv01, x.dv01, q);
    acc.dv01_parallel += q * x.dv01_parallel;
    acc.dv01_parallel_se += std::abs(q) * x.dv01_parallel_se;
    acc.dv01_bucket_sum += q * x.dv01_bucket_sum;
    acc.dv01_sum_minus_parallel += q * x.dv01_sum_minus_parallel;
    acc.gamma += q * x.gamma;
    acc.gamma_se += std::abs(q) * x.gamma_se;
    if (acc.expiries.empty()) {
        acc.expiries = x.expiries;
        acc.tenors = x.tenors;
    }
    add_vec(acc.vega, x.vega, q);
    add_vec(acc.rho_risk, x.rho_risk, q);
    add_vec(acc.nu_risk, x.nu_risk, q);
    if (acc.rho_bump.empty()) {
        acc.rho_bump = x.rho_bump;
        acc.nu_bump = x.nu_bump;
    }
    acc.vega_parallel += q * x.vega_parallel;
    acc.vega_parallel_se += std::abs(q) * x.vega_parallel_se;
    acc.vega_bucket_sum += q * x.vega_bucket_sum;
    acc.vega_sum_minus_parallel += q * x.vega_sum_minus_parallel;
    acc.rho_sum += q * x.rho_sum;
    acc.nu_sum += q * x.nu_sum;
    if (acc.dynamics_delta.empty()) {
        acc.dynamics_delta = x.dynamics_delta;
        for (auto& d : acc.dynamics_delta) d.delta = 0.0;
    }
    for (std::size_t k = 0; k < x.dynamics_delta.size(); ++k) acc.dynamics_delta[k].delta += q * x.dynamics_delta[k].delta;
}

} // namespace

const char* to_string(SabrBumpKind k) noexcept {
    switch (k) {
    case SabrBumpKind::Central: return "central";
    case SabrBumpKind::Forward: return "forward";
    case SabrBumpKind::Backward: return "backward";
    case SabrBumpKind::Skipped: return "skipped";
    }
    return "?";
}

void BumpSizes::validate() const {
    positive(curve, "curve");
    positive(gamma, "gamma");
    positive(vol, "vol");
    positive(rho, "rho");
    positive(nu, "nu");
}

void RiskOptions::validate() const {
    bumps.validate();
    if (n_threads < 0) bad("RiskOptions: n_threads must be >= 0.");
}

RiskEngine::RiskEngine(RiskOptions options) : options_(std::move(options)) { options_.validate(); }

RiskReport RiskEngine::risk(const Book& book, const MarketState& base) const {
    const auto t0 = std::chrono::steady_clock::now();
    const RiskOptions& o = options_;
    for (const auto& e : book) {
        if (!e.pricer) bad("RiskEngine: trade '" + e.id + "' has no pricer.");
        if (!std::isfinite(e.quantity)) bad("RiskEngine: trade '" + e.id + "' has a non-finite quantity.");
        if (!(trade_notional(e.trade) > 0.0)) bad("RiskEngine: trade '" + e.id + "' needs a notional > 0 (the sign of a position is the quantity).");
    }

    const Plan plan = make_plan(o, base);
    const std::size_t n_states = plan.specs.size(), n_trades = book.size();

    // 1. market states
    std::vector<std::optional<MarketState>> states(n_states);
    parallel_for(
        n_states, o.parallel, o.n_threads, [&](std::size_t s) { states[s].emplace(build_state(plan.specs[s], base)); },
        [&](std::size_t s) { return "scenario " + plan.specs[s].label; });

    // 2. revaluations: (trade, state) with the trade's pricer, and (trade, curve state) with the held-calibration variant
    std::vector<std::shared_ptr<const BookPricer>> held(n_trades);
    if (o.held_zeta)
        for (std::size_t t = 0; t < n_trades; ++t) held[t] = book[t].pricer->held_variant(base);
    struct Job {
        std::size_t t;
        int s;
        bool held;
    };
    std::vector<Job> safe_jobs, serial_jobs;
    for (std::size_t t = 0; t < n_trades; ++t) {
        auto& target = book[t].pricer->scenarios_parallel_safe() ? safe_jobs : serial_jobs;
        for (std::size_t s = 0; s < n_states; ++s) target.push_back({t, static_cast<int>(s), false});
        if (held[t]) {
            auto& htarget = held[t]->scenarios_parallel_safe() ? safe_jobs : serial_jobs;
            for (std::size_t s = 0; s < n_states; ++s)
                if (plan.specs[s].curve) htarget.push_back({t, static_cast<int>(s), true});
        }
    }
    std::vector<std::vector<PriceEstimate>> res(n_trades, std::vector<PriceEstimate>(n_states)), hres(n_trades, std::vector<PriceEstimate>(n_states));
    const auto run = [&](const Job& j) {
        const BookEntry& e = book[j.t];
        const BookPricer& p = j.held ? *held[j.t] : *e.pricer;
        (j.held ? hres : res)[j.t][static_cast<std::size_t>(j.s)] = p.estimate(e.trade, *states[static_cast<std::size_t>(j.s)]);
    };
    const auto job_context = [&](const std::vector<Job>& jobs, std::size_t k) {
        const Job& j = jobs[k];
        return "trade '" + book[j.t].id + "' (" + (j.held ? held[j.t]->name() : book[j.t].pricer->name()) + "), scenario " +
               plan.specs[static_cast<std::size_t>(j.s)].label;
    };
    parallel_for(safe_jobs.size(), o.parallel, o.n_threads, [&](std::size_t k) { run(safe_jobs[k]); },
                 [&](std::size_t k) { return job_context(safe_jobs, k); });
    parallel_for(serial_jobs.size(), false, 1, [&](std::size_t k) { run(serial_jobs[k]); }, [&](std::size_t k) { return job_context(serial_jobs, k); });

    // 3. assemble
    const std::size_t ne = base.cube().expiries().size(), nt = base.cube().tenors().size();
    const auto central = [&](const std::vector<PriceEstimate>& r, int up, int dn, double h, double unit) {
        return (r[static_cast<std::size_t>(up)].price - r[static_cast<std::size_t>(dn)].price) / (2.0 * h) * unit;
    };
    // risk of a cell bumped by +-h with the differencing the plan chose: central, forward or backward (same h); NaN for a skipped cell
    const auto cell_diff = [&](const std::vector<PriceEstimate>& r, int up, int dn, SabrBumpKind kind, double h, double unit) {
        const double p0 = r[static_cast<std::size_t>(plan.base)].price;
        switch (kind) {
        case SabrBumpKind::Central: return central(r, up, dn, h, unit);
        case SabrBumpKind::Forward: return (r[static_cast<std::size_t>(up)].price - p0) / h * unit;
        case SabrBumpKind::Backward: return (p0 - r[static_cast<std::size_t>(dn)].price) / h * unit;
        case SabrBumpKind::Skipped: break;
        }
        return std::nan("");
    };
    // standard error of a linear combination of scenario prices, formed replicate by replicate (common random numbers); 0 for a deterministic pricer (no
    // replicates), NaN when there is a single replicate (nothing to measure the spread with)
    const auto combo_se = [&](const std::vector<PriceEstimate>& r, std::initializer_list<std::pair<int, double>> terms) {
        std::size_t R = 0;
        for (const auto& [s, w] : terms) {
            (void)w;
            const std::size_t n = r[static_cast<std::size_t>(s)].replicates.size();
            if (n == 1) return std::nan("");
            if (n < 2 || (R != 0 && n != R)) return 0.0;
            R = n;
        }
        std::vector<double> v(R, 0.0);
        for (const auto& [s, w] : terms)
            for (std::size_t k = 0; k < R; ++k) v[k] += w * r[static_cast<std::size_t>(s)].replicates[k];
        double m = 0.0;
        for (double x : v) m += x;
        m /= static_cast<double>(R);
        double ss = 0.0;
        for (double x : v) ss += (x - m) * (x - m);
        return std::sqrt(ss / static_cast<double>(R - 1) / static_cast<double>(R));
    };

    RiskReport rep;
    rep.options = o;
    rep.base_dynamics = base.dynamics();
    rep.n_scenarios = n_states;
    rep.n_pricings = safe_jobs.size() + serial_jobs.size();
    rep.book.id = "BOOK";
    rep.book.description = "book (sum of quantity x trade risk)";
    rep.book.quantity = 1.0;
    for (std::size_t t = 0; t < n_trades; ++t) {
        const BookEntry& e = book[t];
        const auto& r = res[t];
        TradeRisk tr;
        tr.id = e.id;
        tr.description = describe(e.trade);
        tr.pricer = e.pricer->name();
        tr.quantity = e.quantity;
        tr.notional = trade_notional(e.trade);
        tr.price = r[static_cast<std::size_t>(plan.base)].price;
        tr.price_se = r[static_cast<std::size_t>(plan.base)].se;

        const double hc = o.bumps.curve, hg = o.bumps.gamma, hv = o.bumps.vol;
        tr.dv01_parallel = central(r, plan.par_up, plan.par_dn, hc, kBp);
        tr.dv01_parallel_se = combo_se(r, {{plan.par_up, kBp / (2.0 * hc)}, {plan.par_dn, -kBp / (2.0 * hc)}});
        tr.pillar_tenors = base.par().tenors;
        if (o.bucketed_dv01) {
            for (std::size_t k = 0; k < plan.pil_up.size(); ++k) {
                tr.dv01.push_back(central(r, plan.pil_up[k], plan.pil_dn[k], hc, kBp));
                tr.dv01_bucket_sum += tr.dv01.back();
            }
            tr.dv01_sum_minus_parallel = tr.dv01_bucket_sum - tr.dv01_parallel;
        }
        if (o.gamma) {
            const double u = kBp * kBp / (hg * hg);
            tr.gamma = (r[static_cast<std::size_t>(plan.gam_up)].price - 2.0 * tr.price + r[static_cast<std::size_t>(plan.gam_dn)].price) * u;
            tr.gamma_se = combo_se(r, {{plan.gam_up, u}, {plan.base, -2.0 * u}, {plan.gam_dn, u}});
        }

        tr.expiries = base.cube().expiries();
        tr.tenors = base.cube().tenors();
        if (o.parallel_vega) {
            tr.vega_parallel = central(r, plan.vol_up, plan.vol_dn, hv, kBp);
            tr.vega_parallel_se = combo_se(r, {{plan.vol_up, kBp / (2.0 * hv)}, {plan.vol_dn, -kBp / (2.0 * hv)}});
        }
        if (o.bucketed_vega) {
            for (std::size_t k = 0; k < ne * nt; ++k) {
                tr.vega.push_back(central(r, plan.cell_up[k], plan.cell_dn[k], hv, kBp));
                tr.vega_bucket_sum += tr.vega.back();
            }
            if (o.parallel_vega) tr.vega_sum_minus_parallel = tr.vega_bucket_sum - tr.vega_parallel;
        }
        if (o.sabr_params)
            for (std::size_t k = 0; k < ne * nt; ++k) {
                tr.rho_bump.push_back(plan.rho_kind[k]);
                tr.nu_bump.push_back(plan.nu_kind[k]);
                tr.rho_risk.push_back(cell_diff(r, plan.rho_up[k], plan.rho_dn[k], plan.rho_kind[k], o.bumps.rho, 0.01));
                tr.nu_risk.push_back(cell_diff(r, plan.nu_up[k], plan.nu_dn[k], plan.nu_kind[k], o.bumps.nu, 0.01));
                if (plan.rho_kind[k] != SabrBumpKind::Skipped) tr.rho_sum += tr.rho_risk.back();
                if (plan.nu_kind[k] != SabrBumpKind::Skipped) tr.nu_sum += tr.nu_risk.back();
            }
        if (o.dynamics_deltas)
            for (std::size_t k = 0; k < o.dynamics.size(); ++k)
                tr.dynamics_delta.push_back({o.dynamics[k], central(r, plan.dyn_up[k], plan.dyn_dn[k], hc, kBp)});

        // held calibration; a trade without one reports its ordinary DV01 / gamma there (nothing to hold), flagged by has_held = false
        tr.dv01_held = tr.dv01;
        tr.dv01_parallel_held = tr.dv01_parallel;
        tr.dv01_bucket_sum_held = tr.dv01_bucket_sum;
        tr.gamma_held = tr.gamma;
        if (held[t]) {
            const auto& h = hres[t];
            tr.has_held = true;
            tr.dv01_parallel_held = central(h, plan.par_up, plan.par_dn, hc, kBp);
            tr.dv01_held.clear();
            tr.dv01_bucket_sum_held = 0.0;
            for (std::size_t k = 0; k < plan.pil_up.size(); ++k) {
                tr.dv01_held.push_back(central(h, plan.pil_up[k], plan.pil_dn[k], hc, kBp));
                tr.dv01_bucket_sum_held += tr.dv01_held.back();
            }
            if (o.gamma)
                tr.gamma_held = (h[static_cast<std::size_t>(plan.gam_up)].price - 2.0 * h[static_cast<std::size_t>(plan.base)].price +
                                 h[static_cast<std::size_t>(plan.gam_dn)].price) *
                                kBp * kBp / (hg * hg);
        }
        rep.trades.push_back(std::move(tr));
    }

    // book: sum of quantity x trade risk (the held block of a trade without a calibration to hold carries its ordinary values)
    for (const TradeRisk& tr : rep.trades) {
        axpy(rep.book, tr, tr.quantity);
        add_vec(rep.book.dv01_held, tr.dv01_held, tr.quantity);
        rep.book.dv01_parallel_held += tr.quantity * tr.dv01_parallel_held;
        rep.book.dv01_bucket_sum_held += tr.quantity * tr.dv01_bucket_sum_held;
        rep.book.gamma_held += tr.quantity * tr.gamma_held;
        rep.book.has_held = rep.book.has_held || tr.has_held;
    }
    if (rep.trades.empty()) {
        rep.book.pillar_tenors = base.par().tenors;
        rep.book.expiries = base.cube().expiries();
        rep.book.tenors = base.cube().tenors();
    }

    // StickyStrike refit summary over every scenario state that refitted
    for (std::size_t s = 0; s < n_states; ++s) {
        const RebaseReport& rr = states[s]->rebase_report();
        if (rr.cells.empty()) continue;
        ++rep.strike_refit.n_states;
        rep.strike_refit.n_cells += rr.cells.size();
        rep.strike_refit.n_failed += rr.n_failed();
        rep.strike_refit.n_not_converged += rr.n_not_converged();
        rep.strike_refit.max_rmse_bp = std::max(rep.strike_refit.max_rmse_bp, [&] {
            double m = 0.0;
            for (const auto& c : rr.cells)
                if (!c.failed) m = std::max(m, c.rmse_bp);
            return m;
        }());
        rep.strike_refit.max_abs_err_bp = std::max(rep.strike_refit.max_abs_err_bp, rr.max_abs_err_bp());
    }
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

TradeRisk RiskEngine::risk(const BookEntry& entry, const MarketState& base) const { return risk(Book{entry}, base).trades.front(); }

// ---- CSV ---------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

struct File {
    std::FILE* f{};
    explicit File(const std::string& path) : f(std::fopen(path.c_str(), "w")) {
        if (!f) throw std::runtime_error("write_risk_csvs: cannot write " + path);
    }
    ~File() {
        if (f) std::fclose(f);
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

std::string csv_quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) out += c == '"' ? std::string("\"\"") : std::string(1, c);
    return out + "\"";
}

} // namespace

void write_risk_csvs(const RiskReport& report, const std::string& dir) {
    std::filesystem::create_directories(dir);
    std::vector<const TradeRisk*> rows;
    for (const auto& t : report.trades) rows.push_back(&t);
    rows.push_back(&report.book);

    {
        File f(dir + "/risk_dv01.csv");
        std::fprintf(f.f, "# dv01 = (V(+1bp) - V(-1bp)) / 2 per 1 bp par-rate bump, price units per unit quantity, payers positive, receivers negative; "
                          "dv01_held_calibration = same with the model calibration held (= dv01 when the trade has nothing to hold: has_held = 0 in risk_summary.csv)\n");
        std::fprintf(f.f, "trade_id,quantity,pillar_tenor_years,dv01,dv01_held_calibration\n");
        for (const TradeRisk* t : rows)
            for (std::size_t k = 0; k < t->dv01.size(); ++k)
                std::fprintf(f.f, "%s,%.10g,%.10g,%.10g,%.10g\n", csv_quote(t->id).c_str(), t->quantity, t->pillar_tenors[k], t->dv01[k],
                             k < t->dv01_held.size() ? t->dv01_held[k] : t->dv01[k]);
    }
    {
        File f(dir + "/risk_vega.csv");
        std::fprintf(f.f, "trade_id,quantity,expiry_years,tenor_years,vega\n");
        for (const TradeRisk* t : rows)
            for (std::size_t i = 0; i < t->expiries.size(); ++i)
                for (std::size_t j = 0; j < t->tenors.size() && i * t->tenors.size() + j < t->vega.size(); ++j)
                    std::fprintf(f.f, "%s,%.10g,%.10g,%.10g,%.10g\n", csv_quote(t->id).c_str(), t->quantity, t->expiries[i], t->tenors[j],
                                 t->vega[i * t->tenors.size() + j]);
    }
    {
        File f(dir + "/risk_sabr.csv");
        std::fprintf(f.f, "trade_id,quantity,expiry_years,tenor_years,rho_risk,nu_risk,rho_bump,nu_bump\n");
        for (const TradeRisk* t : rows)
            for (std::size_t i = 0; i < t->expiries.size(); ++i)
                for (std::size_t j = 0; j < t->tenors.size() && i * t->tenors.size() + j < t->rho_risk.size(); ++j) {
                    const std::size_t k = i * t->tenors.size() + j;
                    std::fprintf(f.f, "%s,%.10g,%.10g,%.10g,%.10g,%.10g,%s,%s\n", csv_quote(t->id).c_str(), t->quantity, t->expiries[i], t->tenors[j],
                                 t->rho_risk[k], t->nu_risk[k], to_string(t->rho_bump[k]), to_string(t->nu_bump[k]));
                }
    }
    {
        File f(dir + "/risk_summary.csv");
        std::fprintf(f.f, "trade_id,description,pricer,quantity,notional,price,price_bp_of_notional,dv01_parallel,gamma,vega_parallel,dv01_bucket_sum,"
                          "dv01_sum_minus_parallel,vega_bucket_sum,vega_sum_minus_parallel,rho_risk_sum,nu_risk_sum,dv01_parallel_held,gamma_held,has_held");
        for (const auto& d : report.options.dynamics) std::fprintf(f.f, ",delta_%s", to_string(d));
        std::fprintf(f.f, ",dv01_parallel_se,gamma_se,vega_parallel_se\n");
        for (const TradeRisk* t : rows) {
            std::fprintf(f.f, "%s,%s,%s,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d", csv_quote(t->id).c_str(),
                         csv_quote(t->description).c_str(), t->pricer.c_str(), t->quantity, t->notional, t->price,
                         t->notional > 0.0 ? 1e4 * t->price / t->notional : std::nan(""), t->dv01_parallel, t->gamma, t->vega_parallel, t->dv01_bucket_sum,
                         t->dv01_sum_minus_parallel, t->vega_bucket_sum, t->vega_sum_minus_parallel, t->rho_sum, t->nu_sum, t->dv01_parallel_held,
                         t->gamma_held, t->has_held ? 1 : 0);
            for (std::size_t k = 0; k < report.options.dynamics.size(); ++k)
                std::fprintf(f.f, ",%.10g", k < t->dynamics_delta.size() ? t->dynamics_delta[k].delta : std::nan(""));
            std::fprintf(f.f, ",%.6g,%.6g,%.6g\n", t->dv01_parallel_se, t->gamma_se, t->vega_parallel_se);
        }
    }
}

} // namespace rvx::risk
