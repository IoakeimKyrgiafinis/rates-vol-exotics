// Phase 3 performance checks against the spec budgets:
//   - Euler simulation of the 2-factor Cheyette model, 10,000 paths to 10y at 24 steps / year (40 quarterly dates)  < 100 ms (all threads)
//   - approximate European swaption (build the integrals + one implied vol), 10y10y and 1y5y                          < 20 us
//   - calibration of the 10nc1 co-terminal strip (9 expiries, SABR cube targets, b by the outer Brent loop)          < 50 ms
// Exit code 1 (via bench/bench_main.cpp) when a budget is missed. The simulation is OpenMP-parallel over path blocks: the budget uses the default
// thread count, the one-thread time is printed for information.
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace rvx;
using Clock = std::chrono::steady_clock;

namespace {

double us_since(Clock::time_point t0) { return 1e6 * std::chrono::duration<double>(Clock::now() - t0).count(); }

// Best-of-reps and mean time per call of f (f is called `inner` times per repetition, after one cold call), in microseconds; budget in microseconds.
template <class F>
void time_it(const char* label, double budget_us, int reps, int inner, F&& f, bool& ok) {
    const auto c0 = Clock::now();
    f();
    const double cold = us_since(c0);
    double best = 1e18, sum = 0.0;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < inner; ++i) f();
        const double us = us_since(t0) / inner;
        best = std::min(best, us);
        sum += us;
    }
    const bool met = best < budget_us;
    const bool info = budget_us >= 1e8;
    const bool in_ms = info ? best >= 1000.0 : budget_us >= 1000.0; // print milliseconds for the slow items, microseconds otherwise
    const double s = in_ms ? 1e-3 : 1.0;
    const char* unit = in_ms ? "ms" : "us";
    if (info) std::printf("%-58s cold %.3f %s, best of %d %.3f %s, mean %.3f %s (information)\n", label, s * cold, unit, reps, s * best, unit, s * sum / reps, unit);
    else std::printf("%-58s cold %.3f %s, best of %d %.3f %s, mean %.3f %s (budget %.0f %s) %s\n", label, s * cold, unit, reps, s * best, unit, s * sum / reps, unit,
                     s * budget_us, unit, met ? "ok" : "MISSED");
    ok = ok && (met || info);
}

model::CheyetteParams bench_params(double b) {
    model::CheyetteParams p;
    p.b = b;
    p.knots = {1.0, 2.0, 3.0, 5.0, 7.0, 10.0};
    p.lambdas = {0.0085, 0.0090, 0.0092, 0.0092, 0.0088, 0.0082};
    return p;
}

} // namespace

int run_bench_phase3() {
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
    volatile double sink = 0.0;

    // simulation: 10,000 paths, 40 quarterly dates to 10y, 24 steps / year (240 Euler steps)
    const model::CheyetteModel model(curve, bench_params(10.0));
    std::vector<double> dates;
    for (int i = 1; i <= 40; ++i) dates.push_back(0.25 * i);
    for (const auto rng : {mc::RngKind::Sobol, mc::RngKind::Pseudo}) {
        const char* name = rng == mc::RngKind::Sobol ? "Sobol + Brownian bridge" : "pseudo (mt19937_64)";
        char label[96];
        mc::CheyetteSimOptions o;
        o.rng = rng;
        std::snprintf(label, sizeof label, "simulation 10,000 x 10y (24/yr), %s, all threads", name);
        time_it(label, 100e3, 20, 1, [&] { sink = sink + mc::simulate_cheyette(model, dates, 10000, 1, o).x1(39)[0]; }, ok);
        o.n_threads = 1;
        std::snprintf(label, sizeof label, "simulation 10,000 x 10y (24/yr), %s, 1 thread (info)", name);
        time_it(label, 1e9, 5, 1, [&] { sink = sink + mc::simulate_cheyette(model, dates, 10000, 1, o).x1(39)[0]; }, ok);
    }

    // approximate swaption: building the integrals dominates; one implied vol at +100 bp is included
    for (const auto& [expiry, tenor] : {std::pair{10.0, 10.0}, std::pair{1.0, 5.0}}) {
        const trade::FixedLeg leg{expiry, expiry + tenor, 1};
        const double K = trade::leg_par_rate(curve, leg).forward + 0.01;
        char label[96];
        std::snprintf(label, sizeof label, "approx swaption %gy%gy (build + implied vol)", expiry, tenor);
        time_it(label, 20.0, 50, 200, [&] { sink = sink + model::CheyetteSwaptionApprox(model, leg).implied_vol(K); }, ok);
    }

    // calibration of the 10nc1 strip (9 expiries), full (lambda bootstrap + b)
    const double atm = trade::leg_par_rate(curve, trade::FixedLeg{1.0, 10.0, 1}).forward;
    const auto b10 = trade::make_bermudan_nc(10.0, 1.0, 1, atm, true);
    time_it("calibration 10nc1 (9 expiries, bootstrap + outer b)", 50e3, 20, 1,
            [&] { sink = sink + calib::calibrate_cheyette(curve, cube, b10).b; }, ok);
    calib::CheyetteCalibOptions fixed;
    fixed.mode = calib::CheyetteCalibMode::FixedSkew;
    time_it("calibration 10nc1, FixedSkew b = 0 (bootstrap only, info)", 1e9, 50, 1,
            [&] { sink = sink + calib::calibrate_cheyette(curve, cube, b10, fixed).b; }, ok);
    const auto b20 = trade::make_bermudan_nc(20.0, 5.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{5.0, 20.0, 1}).forward, true);
    time_it("calibration 20nc5 (15 expiries, information only)", 1e9, 20, 1, [&] { sink = sink + calib::calibrate_cheyette(curve, cube, b20).b; }, ok);

    std::printf("%s\n", ok ? "budgets met" : "BUDGET MISSED");
    return ok ? 0 : 1;
}
