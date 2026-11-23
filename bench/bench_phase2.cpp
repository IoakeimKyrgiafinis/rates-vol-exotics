// Phase 2 performance checks against the spec budgets:
//   - LGM calibration to the 9-exercise 10nc1 co-terminal strip (cube vols, StrikeMatched, kappa = 0.03)  < 2 ms
//   - grid Bermudan 10nc1 (annual, defaults: 401 grid points, 7 sd, 48 quadrature nodes)                  < 5 ms
//   - exact simulation of 10,000 paths x 40 dates (all threads; one thread and both RNGs reported)        < 10 ms
// Exit code 1 (via bench/bench_main.cpp) when a budget is missed. The budget uses the default thread count: the simulation is
// OpenMP-parallel over path blocks, the one-thread time is printed for information.
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/model/lgm_bermudan.hpp"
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

// best-of-reps wall time of f (after one cold call), and the mean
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
    const bool met = best < budget_ms;
    std::printf("%-58s cold %.3f ms, best of %d %.3f ms, mean %.3f ms (budget %.0f ms) %s\n", label, cold, reps, best, sum / reps, budget_ms,
                met ? "ok" : "MISSED");
    ok = ok && met;
}

} // namespace

int run_bench_phase2() {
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

    bool ok = true;
    const double atm = trade::leg_par_rate(curve, trade::FixedLeg{1.0, 10.0, 1}).forward;
    const auto bermudan = trade::make_bermudan_nc(10.0, 1.0, 1, atm, true);
    const double kappa = 0.03;

    volatile double sink = 0.0;
    time_it("calibration 10nc1 (9 co-terminal Europeans, StrikeMatched)", 2.0, 200,
            [&] { sink = sink + calib::calibrate_lgm(curve, cube, bermudan, kappa).cells.back().zeta; }, ok);
    time_it("calibration 10nc1 (9 co-terminal Europeans, Atm)", 2.0, 200,
            [&] { sink = sink + calib::calibrate_lgm(curve, cube, bermudan, kappa, calib::LgmCalibMode::Atm).cells.back().zeta; }, ok);

    const auto cal = calib::calibrate_lgm(curve, cube, bermudan, kappa);
    time_it("grid Bermudan 10nc1 (n_x 401, 7 sd, 48 nodes)", 5.0, 200, [&] { sink = sink + model::lgm_bermudan_price(cal.model, bermudan).price; }, ok);
    const auto b20 = trade::make_bermudan_nc(20.0, 5.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{5.0, 20.0, 1}).forward, true);
    const auto cal20 = calib::calibrate_lgm(curve, cube, b20, kappa);
    time_it("grid Bermudan 20nc5 (15 exercises, information only)", 1e9, 100, [&] { sink = sink + model::lgm_bermudan_price(cal20.model, b20).price; }, ok);

    std::vector<double> dates;
    for (int i = 1; i <= 40; ++i) dates.push_back(0.25 * i); // 40 dates over 10 years
    for (const auto rng : {mc::RngKind::Sobol, mc::RngKind::Pseudo}) {
        const char* name = rng == mc::RngKind::Sobol ? "Sobol + Brownian bridge" : "pseudo (mt19937_64)";
        char label[96];
        mc::LgmSimOptions o;
        o.rng = rng;
        std::snprintf(label, sizeof label, "simulation 10,000 x 40, %s, all threads", name);
        time_it(label, 10.0, 100, [&] { sink = sink + mc::simulate_lgm(cal.model, dates, 10000, 1, o).x(39)[0]; }, ok);
        o.n_threads = 1;
        std::snprintf(label, sizeof label, "simulation 10,000 x 40, %s, 1 thread (info)", name);
        time_it(label, 1e9, 30, [&] { sink = sink + mc::simulate_lgm(cal.model, dates, 10000, 1, o).x(39)[0]; }, ok);
    }
    std::printf("%s\n", ok ? "budgets met" : "BUDGET MISSED");
    return ok ? 0 : 1;
}
