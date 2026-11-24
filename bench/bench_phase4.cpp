// Phase 4 performance checks against the spec budgets (10nc1 ATM payer, 9 exercise dates, calibrated models, all threads):
//   - Longstaff-Schwartz on LGM paths, 2 x 50,000 paths (simulation of both sets + regression + pricing)                    < 0.5 s
//   - Longstaff-Schwartz on 2-factor Cheyette paths (24 steps / year, two-factor basis), 2 x 50,000 paths                    < 3 s
//   - Andersen-Broadie upper bound on LGM with the defaults (500 outer x 200 inner paths, outer paths and nested simulation)  < 2 s
// For information: the same with one thread, and the upper bound on the Cheyette paths. Exit code 1 (via bench/bench_main.cpp) when a budget is missed.
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/lsm_upper.hpp"
#include "rvx/mc/path_generator.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace rvx;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) { return 1e3 * std::chrono::duration<double>(Clock::now() - t0).count(); }

// Best-of-reps and mean time of f in milliseconds (after one cold call); budget in milliseconds (>= 1e8: information only).
template <class F>
void time_it(const char* label, double budget_ms, int reps, F&& f, bool& ok) {
    const auto c0 = Clock::now();
    f();
    const double cold = ms_since(c0);
    double best = 1e18, sum = 0.0;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        f();
        const double ms = ms_since(t0);
        best = std::min(best, ms);
        sum += ms;
    }
    const bool info = budget_ms >= 1e8;
    const bool met = best < budget_ms;
    if (info) std::printf("%-66s cold %.1f ms, best of %d %.1f ms, mean %.1f ms (information)\n", label, cold, reps, best, sum / reps);
    else std::printf("%-66s cold %.1f ms, best of %d %.1f ms, mean %.1f ms (budget %.0f ms) %s\n", label, cold, reps, best, sum / reps, budget_ms, met ? "ok" : "MISSED");
    ok = ok && (met || info);
}

} // namespace

int run_bench_phase4() {
    const auto pq = market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv");
    const auto curve = curve::bootstrap_par_curve(pq.tenors, pq.par_yields);
    const auto smiles = market::group_swaption_smiles(market::load_swaption_smiles_csv(RVX_MARKET_DIR "/sample_swaption_smiles.csv"));
    std::vector<vol::SabrCubeCell> cells;
    for (const auto& s : smiles) {
        calib::SmileQuotes q;
        q.expiry = s.expiry;
        q.tenor = s.tenor;
        q.forward = vol::swap_forward_annuity(curve, s.expiry, s.tenor).forward;
        for (std::size_t i = 0; i < s.strike_offset_bp.size(); ++i) {
            q.strikes.push_back(q.forward + 1e-4 * s.strike_offset_bp[i]);
            q.normal_vols.push_back(1e-4 * s.normal_vol_bp[i]);
        }
        const auto r = calib::calibrate_sabr(q, {});
        cells.push_back({s.expiry, s.tenor, r.params, q.forward, r.status});
    }
    const vol::SabrCube cube(curve, cells);

    const double atm = trade::leg_par_rate(curve, trade::FixedLeg{1.0, 10.0, 1}).forward;
    const auto b = trade::make_bermudan_nc(10.0, 1.0, 1, atm, true);
    const auto lgm = calib::calibrate_lgm(curve, cube, b, 0.03).model;
    const auto chey = calib::calibrate_cheyette(curve, cube, b).model;

    bool ok = true;
    volatile double sink = 0.0;
    constexpr std::size_t kN = 50000, kReps = 8;

    // ---- LSM on LGM paths ---------------------------------------------------------------------------------------------------------------------------
    auto lsm_lgm = [&](int n_threads) {
        mc::LgmSimOptions a;
        a.n_threads = n_threads;
        mc::LgmSimOptions p = a;
        p.rqmc_replicates = kReps;
        const auto reg = mc::simulate_lgm(lgm, b.exercise_times, kN, 11, a);
        const auto prc = mc::simulate_lgm(lgm, b.exercise_times, kN, 22, p);
        mc::LsmOptions o;
        o.pricing_replicates = kReps;
        sink = sink + mc::lsm_price(b, reg, prc, o).low;
    };
    time_it("LSM 10nc1 on LGM, 2 x 50,000 Sobol paths (sim + regression + pricing)", 500.0, 10, [&] { lsm_lgm(0); }, ok);
    time_it("LSM 10nc1 on LGM, 2 x 50,000 paths, 1 thread (info)", 1e9, 5, [&] { lsm_lgm(1); }, ok);

    // ---- LSM on Cheyette paths ----------------------------------------------------------------------------------------------------------------------
    auto lsm_chey = [&](int n_threads) {
        mc::CheyetteSimOptions a;
        a.n_threads = n_threads;
        a.steps_per_year = 24.0;
        mc::CheyetteSimOptions p = a;
        p.rqmc_replicates = kReps;
        const auto reg = mc::simulate_cheyette(chey, b.exercise_times, kN, 11, a);
        const auto prc = mc::simulate_cheyette(chey, b.exercise_times, kN, 22, p);
        mc::LsmOptions o;
        o.basis = mc::LsmBasis::two_factor();
        o.pricing_replicates = kReps;
        sink = sink + mc::lsm_price(b, reg, prc, o).low;
    };
    time_it("LSM 10nc1 on Cheyette 2F (24/yr), 2 x 50,000 paths (sim + LSM)", 3000.0, 5, [&] { lsm_chey(0); }, ok);
    time_it("LSM 10nc1 on Cheyette 2F, 2 x 50,000 paths, 1 thread (info)", 1e9, 2, [&] { lsm_chey(1); }, ok);

    // ---- Andersen-Broadie upper bound ---------------------------------------------------------------------------------------------------------------
    mc::LgmSimOptions lo;
    lo.rng = mc::RngKind::Pseudo;
    const mc::LgmGenerator lgen(lgm, lo);
    mc::CheyetteSimOptions co;
    co.rng = mc::RngKind::Pseudo;
    co.steps_per_year = 24.0;
    const mc::CheyetteGenerator cgen(chey, co);
    mc::LsmResult low_lgm, low_chey;
    {
        mc::LgmSimOptions a;
        mc::LgmSimOptions p = a;
        p.rqmc_replicates = kReps;
        mc::LsmOptions o;
        o.pricing_replicates = kReps;
        low_lgm = mc::lsm_price(b, mc::simulate_lgm(lgm, b.exercise_times, 1u << 14, 11, a), mc::simulate_lgm(lgm, b.exercise_times, 1u << 14, 22, p), o);
        mc::CheyetteSimOptions ca;
        ca.steps_per_year = 24.0;
        mc::CheyetteSimOptions cp = ca;
        cp.rqmc_replicates = kReps;
        o.basis = mc::LsmBasis::two_factor();
        low_chey = mc::lsm_price(b, mc::simulate_cheyette(chey, b.exercise_times, 1u << 14, 11, ca), mc::simulate_cheyette(chey, b.exercise_times, 1u << 14, 22, cp), o);
    }
    time_it("AB upper bound 10nc1 on LGM, 500 outer x 200 inner (defaults)", 2000.0, 10, [&] { sink = sink + mc::lsm_upper_bound(low_lgm, lgen, 33).upper; }, ok);
    mc::LsmUpperOptions one;
    one.n_threads = 1;
    time_it("AB upper bound 10nc1 on LGM, defaults, 1 thread (info)", 1e9, 3, [&] { sink = sink + mc::lsm_upper_bound(low_lgm, lgen, 33, one).upper; }, ok);
    time_it("AB upper bound 10nc1 on Cheyette 2F, defaults (info)", 1e9, 3, [&] { sink = sink + mc::lsm_upper_bound(low_chey, cgen, 33).upper; }, ok);
    time_it("AB upper bound 10nc1 on Cheyette 2F, defaults, 1 thread (info)", 1e9, 1, [&] { sink = sink + mc::lsm_upper_bound(low_chey, cgen, 33, one).upper; }, ok);

    std::printf("%s\n", ok ? "budgets met" : "BUDGET MISSED");
    return ok ? 0 : 1;
}
