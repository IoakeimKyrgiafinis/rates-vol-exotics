// Phase 5 performance checks against the spec budgets (the demo book of examples/risk_demo.cpp, all threads):
//   - full LGM / SABR risk of the six-position book (bucketed DV01, gamma, bucketed vega, rho / nu, three dynamics, held-zeta DV01)             < 3 s
//   - Cheyette (2-factor, Longstaff-Schwartz, CRN, frozen rule) parallel DV01 + parallel vega of one 10nc2 Bermudan, rule construction included  < 10 s
// For information: the same on one thread. Exit code 1 (via bench/bench_main.cpp) when a budget is missed.
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/risk/pricer.hpp"
#include "rvx/risk/risk_engine.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

using namespace rvx;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) { return 1e3 * std::chrono::duration<double>(Clock::now() - t0).count(); }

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
    if (info) std::printf("%-76s cold %.0f ms, best of %d %.0f ms, mean %.0f ms (information)\n", label, cold, reps, best, sum / reps);
    else std::printf("%-76s cold %.0f ms, best of %d %.0f ms, mean %.0f ms (budget %.0f ms) %s\n", label, cold, reps, best, sum / reps, budget_ms, met ? "ok" : "MISSED");
    ok = ok && (met || info);
}

trade::EuropeanSwaption european(const curve::DiscountCurve& c, double expiry, double tenor, double offset, bool payer) {
    trade::EuropeanSwaption e;
    e.expiry = expiry;
    e.leg = trade::FixedLeg{expiry, expiry + tenor, 1};
    e.strike = trade::leg_par_rate(c, e.leg).forward + offset;
    e.payer = payer;
    e.notional = 100e6;
    return e;
}

trade::BermudanSwaption bermudan(const curve::DiscountCurve& c, double end, double lockout, double offset, bool payer) {
    const double atm = trade::leg_par_rate(c, trade::FixedLeg{lockout, end, 1}).forward;
    return trade::make_bermudan_nc(end, lockout, 1, atm + offset, payer, 100e6);
}

} // namespace

int run_bench_phase5() {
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
    const risk::MarketState state(pq, cells);
    const auto sabr = std::make_shared<risk::SabrEuropeanPricer>();
    const auto lgm = std::make_shared<risk::LgmBermudanPricer>();
    const risk::Book book = {
        {"E 5y10y payer ATM", european(curve, 5.0, 10.0, 0.0, true), +1.0, sabr},
        {"E 2y10y receiver ATM-50", european(curve, 2.0, 10.0, -0.005, false), -1.0, sabr},
        {"E 10y10y payer ATM+100", european(curve, 10.0, 10.0, 0.01, true), +1.0, sabr},
        {"B 10nc2 payer ATM", bermudan(curve, 10.0, 2.0, 0.0, true), +1.0, lgm},
        {"B 20nc5 receiver ATM", bermudan(curve, 20.0, 5.0, 0.0, false), -1.0, lgm},
        {"B 10nc5 payer ATM+100", bermudan(curve, 10.0, 5.0, 0.01, true), +1.0, lgm},
    };

    bool ok = true;
    const risk::RiskEngine all_threads;
    risk::RiskOptions one;
    one.parallel = false;
    const risk::RiskEngine single(one);
    time_it("full LGM / SABR risk of the 6-position book, 181 scenarios, all threads", 3000.0, 5, [&] { (void)all_threads.risk(book, state); }, ok);
    time_it("full LGM / SABR risk of the 6-position book, 1 thread", 1e9, 2, [&] { (void)single.risk(book, state); }, ok);

    // Cheyette: a fresh pricer every time, so the rule (2^17 regression paths) is part of the measured cost
    const risk::BookEntry base_entry{"B 10nc2 payer ATM", bermudan(curve, 10.0, 2.0, 0.0, true), 1.0, nullptr};
    risk::RiskOptions lite;
    lite.gamma = false;
    lite.bucketed_dv01 = false;
    lite.bucketed_vega = false;
    lite.sabr_params = false;
    lite.dynamics_deltas = false;
    lite.held_zeta = false;
    const auto cheyette_run = [&](int threads) {
        risk::CheyettePricerOptions co;
        co.n_threads = threads;
        risk::BookEntry e = base_entry;
        e.pricer = std::make_shared<risk::CheyetteBermudanPricer>(state, co);
        (void)risk::RiskEngine(lite).risk(e, state);
    };
    time_it("Cheyette 10nc2: parallel DV01 + parallel vega, rule on 2^17 paths + 5 scenarios, all threads", 10000.0, 2, [&] { cheyette_run(0); }, ok);
    time_it("Cheyette 10nc2: parallel DV01 + parallel vega, 1 thread", 1e9, 1, [&] { cheyette_run(1); }, ok);
    return ok ? 0 : 1;
}
