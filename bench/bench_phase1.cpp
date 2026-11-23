// Phase 1 performance checks against the spec budgets:
//   - calibration of the 24-cell SABR cube (24 smiles x 9 strikes, AtmExact, 4 built-in starts each) < 50 ms
// plus per-call costs of the SABR formulas (informational): sabr_normal_vol (beta = 0 and beta = 0.5), sabr_atm_alpha.
// Exit code 1 when the calibration budget is missed (run_bench_phase1 is called from bench/bench_main.cpp).
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace rvx;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

template <class F>
static double ns_per_call(F&& f, long n) {
    volatile double sink = 0.0;
    double acc = 0.0;
    const auto t0 = Clock::now();
    for (long i = 0; i < n; ++i) acc += f(i);
    const auto t1 = Clock::now();
    sink = acc;
    (void)sink;
    return 1e9 * secs(t0, t1) / static_cast<double>(n);
}

int run_bench_phase1() {
    const auto pq = market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv");
    const auto curve = curve::bootstrap_par_curve(pq.tenors, pq.par_yields);
    const auto smiles = market::group_swaption_smiles(market::load_swaption_smiles_csv(RVX_MARKET_DIR "/sample_swaption_smiles.csv"));

    std::vector<calib::SmileQuotes> quotes;
    for (const auto& s : smiles) {
        calib::SmileQuotes q;
        q.expiry = s.expiry;
        q.tenor = s.tenor;
        q.forward = vol::swap_forward_annuity(curve, s.expiry, s.tenor).forward;
        for (std::size_t i = 0; i < s.strike_offset_bp.size(); ++i) {
            q.strikes.push_back(q.forward + 1e-4 * s.strike_offset_bp[i]);
            q.normal_vols.push_back(1e-4 * s.normal_vol_bp[i]);
        }
        quotes.push_back(std::move(q));
    }

    const calib::SabrCalibrationOptions opt;
    auto run = [&](int& total_it, double& worst_rmse) {
        total_it = 0;
        worst_rmse = 0.0;
        for (const auto& q : quotes) {
            const auto r = calib::calibrate_sabr(q, opt);
            total_it += r.total_iterations;
            worst_rmse = std::max(worst_rmse, r.rmse_bp);
        }
    };
    int it = 0;
    double worst = 0.0;
    const auto c0 = Clock::now();
    run(it, worst); // cold call, includes first-touch effects
    const double cold_ms = 1e3 * secs(c0, Clock::now());
    double best_ms = 1e9, sum_ms = 0.0;
    constexpr int reps = 20;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        run(it, worst);
        const double ms = 1e3 * secs(t0, Clock::now());
        best_ms = std::min(best_ms, ms);
        sum_ms += ms;
    }
    std::printf("calibration of %zu cells x %zu strikes (AtmExact, beta = 0, 4 starts): cold %.3f ms, best of %d %.3f ms, mean %.3f ms "
                "(budget 50 ms), %d LM iterations in total, worst RMSE %.4f bp\n",
                quotes.size(), quotes.front().strikes.size(), cold_ms, reps, best_ms, sum_ms / reps, it, worst);

    const vol::SabrParams p0{0.0085, 0.0, -0.3, 0.4, 0.0};
    const vol::SabrParams p5{0.05, 0.5, -0.3, 0.4, 0.0};
    const double F = 0.03;
    constexpr long N = 5'000'000;
    const double t_n0 = ns_per_call([&](long i) { return vol::sabr_normal_vol(F, F + 1e-7 * static_cast<double>(i % 4000 - 2000), 5.0, p0); }, N);
    const double t_n5 = ns_per_call([&](long i) { return vol::sabr_normal_vol(F, F + 1e-7 * static_cast<double>(i % 4000 - 2000), 5.0, p5); }, N);
    const double t_a = ns_per_call([&](long i) { return vol::sabr_atm_alpha(F, 5.0, 0.01 + 1e-9 * static_cast<double>(i % 1000), 0.5, -0.3, 0.4); }, N / 5);
    std::printf("sabr_normal_vol: %.1f ns/call (beta = 0), %.1f ns/call (beta = 0.5); sabr_atm_alpha (beta = 0.5): %.1f ns/call\n", t_n0, t_n5,
                t_a);

    const bool ok = best_ms < 50.0;
    std::printf("%s\n", ok ? "budget met" : "BUDGET MISSED");
    return ok ? 0 : 1;
}
