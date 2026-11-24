// Phase 5 demo: bump-and-revalue rates and vol risk of a book of European and Bermudan swaptions.
//
//   rvx_risk_demo [out_dir]
//
// 1. Bootstraps the discount curve from market/sample_par_curve.csv, calibrates the 24 fixture smiles and builds the market state (par quotes + SABR cube,
//    StickyAtm dynamics) as in the earlier demos.
// 2. Book (100m notional each, signed quantity): long 5y10y payer ATM, short 2y10y receiver ATM - 50 bp, long 10y10y payer ATM + 100 bp (SABR cube pricing); long
//    10nc2 payer ATM, short 20nc5 receiver ATM, long 10nc5 payer ATM + 100 bp (1-factor LGM, kappa 0.03, StrikeMatched, calibrated to the co-terminal strip of the cube).
// 3. Risk engine: bucketed DV01 per par pillar, parallel DV01 and gamma, bucketed vega on the 6 x 4 expiry x tenor grid, SABR rho / nu risk per cell, parallel deltas under
//    StickyAtm / SabrBackbone / StickyStrike, and for the LGM Bermudans the DV01 with the calibration held (zeta fixed). Writes risk_dv01.csv, risk_vega.csv,
//    risk_sabr.csv and risk_summary.csv into out_dir (default results/); python/plot_risk.py turns them into SVG heatmaps and bar charts.
// 4. Cheyette check on the 10nc2 payer ATM: parallel DV01, gamma and parallel vega under Longstaff-Schwartz (2-factor Cheyette, common random numbers, frozen exercise rule) next to the LGM.
#include "rvx/calib/lgm_calibrator.hpp"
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
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace rvx;
using namespace rvx::risk;

namespace {

constexpr double kNotional = 100e6;

trade::EuropeanSwaption european(const curve::DiscountCurve& c, double expiry, double tenor, double offset, bool payer) {
    trade::EuropeanSwaption e;
    e.expiry = expiry;
    e.leg = trade::FixedLeg{expiry, expiry + tenor, 1};
    e.strike = trade::leg_par_rate(c, e.leg).forward + offset;
    e.payer = payer;
    e.notional = kNotional;
    return e;
}

trade::BermudanSwaption bermudan(const curve::DiscountCurve& c, double end, double lockout, double offset, bool payer) {
    const double atm = trade::leg_par_rate(c, trade::FixedLeg{lockout, end, 1}).forward;
    return trade::make_bermudan_nc(end, lockout, 1, atm + offset, payer, kNotional);
}

// Cells of the cube with a non-zero interpolation weight for the query (expiry, tenor): the stencil the Bermudan's co-terminal strip reads.
void stencil_axis(const std::vector<double>& x, double v, std::vector<std::size_t>& out) {
    if (x.size() == 1 || v <= x.front()) out = {0};
    else if (v >= x.back()) out = {x.size() - 1};
    else {
        const std::size_t hi = static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), v) - x.begin());
        out = {hi - 1};
        if (v != x[hi - 1]) out.push_back(hi);
    }
}

std::vector<bool> strip_stencil(const vol::SabrCube& cube, const trade::BermudanSwaption& b) {
    std::vector<bool> in(cube.expiries().size() * cube.tenors().size(), false);
    for (double t : b.exercise_times) {
        std::vector<std::size_t> is, js;
        stencil_axis(cube.expiries(), t, is);
        stencil_axis(cube.tenors(), b.end - t, js);
        for (auto i : is)
            for (auto j : js) in[i * cube.tenors().size() + j] = true;
    }
    return in;
}

double bp_of(double amount, double notional) { return 1e4 * amount / notional; }

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string out_dir = argc > 1 ? argv[1] : RVX_RESULTS_DIR;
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
        const MarketState state(pq, cells, SmileDynamics::StickyAtm);
        const auto& cube = state.cube();

        const auto sabr = std::make_shared<SabrEuropeanPricer>();
        const auto lgm = std::make_shared<LgmBermudanPricer>(); // kappa 0.03, StrikeMatched, recalibrate on every scenario
        const Book book = {
            {"E 5y10y payer ATM", european(curve, 5.0, 10.0, 0.0, true), +1.0, sabr},
            {"E 2y10y receiver ATM-50", european(curve, 2.0, 10.0, -0.005, false), -1.0, sabr},
            {"E 10y10y payer ATM+100", european(curve, 10.0, 10.0, 0.01, true), +1.0, sabr},
            {"B 10nc2 payer ATM", bermudan(curve, 10.0, 2.0, 0.0, true), +1.0, lgm},
            {"B 20nc5 receiver ATM", bermudan(curve, 20.0, 5.0, 0.0, false), -1.0, lgm},
            {"B 10nc5 payer ATM+100", bermudan(curve, 10.0, 5.0, 0.01, true), +1.0, lgm},
        };

        std::printf("Book: 6 positions, notional %.0f m each; LGM kappa 0.03 StrikeMatched; bumps: curve 1 bp central, gamma 10 bp parallel, vol 1 bp central, rho / nu 0.01 central\n",
                    kNotional / 1e6);
        for (const auto& e : book) {
            if (const auto* b = std::get_if<trade::BermudanSwaption>(&e.trade)) {
                const auto cal = calib::calibrate_lgm(curve, cube, *b, 0.03);
                std::printf("  %-26s %s; LGM strip calibration: %zu cells, %s\n", e.id.c_str(), describe(e.trade).c_str(), cal.cells.size(),
                            cal.all_exact() ? "all Exact (no floored zeta cell)" : "FLOORED CELLS");
            } else {
                std::printf("  %-26s %s\n", e.id.c_str(), describe(e.trade).c_str());
            }
        }

        const RiskEngine engine; // defaults: everything on, OpenMP over scenarios
        const RiskReport rep = engine.risk(book, state);
        write_risk_csvs(rep, out_dir);
        std::printf("\nrisk run: %zu market scenarios, %zu revaluations in %.2f s (all threads)\n", rep.n_scenarios, rep.n_pricings, rep.seconds);
        std::printf("StickyStrike refits: %zu scenario states, %zu cells, %zu failed, %zu not Converged, worst RMSE %.4f bp, worst single-strike error %.4f bp\n",
                    rep.strike_refit.n_states, rep.strike_refit.n_cells, rep.strike_refit.n_failed, rep.strike_refit.n_not_converged, rep.strike_refit.max_rmse_bp,
                    rep.strike_refit.max_abs_err_bp);

        // ---- (a) risk profile of the book -----------------------------------------------------------------------------------------------------------------
        std::printf("\n== (a) risk profile (currency units of a 100m notional per unit quantity; DV01 / vega per 1 bp, gamma = change of DV01 per 1 bp, rho / nu risk per 0.01) ==\n");
        std::printf("%-26s %4s %12s %10s %12s %10s %12s %12s\n", "position", "qty", "price", "price_bp", "DV01", "gamma", "vega", "rho sum / nu sum");
        for (const auto& t : rep.trades)
            std::printf("%-26s %+4.0f %12.0f %10.2f %12.1f %10.2f %12.1f %12.0f / %.0f\n", t.id.c_str(), t.quantity, t.price, bp_of(t.price, t.notional), t.dv01_parallel,
                        t.gamma, t.vega_parallel, t.rho_sum, t.nu_sum);
        const auto& bk = rep.book;
        std::printf("%-26s %4s %12.0f %10s %12.1f %10.2f %12.1f %12.0f / %.0f\n", "BOOK (quantity-weighted)", "", bk.price, "", bk.dv01_parallel, bk.gamma, bk.vega_parallel,
                    bk.rho_sum, bk.nu_sum);

        std::printf("\nadditivity (quantity-weighted book): sum of bucket DV01 %.2f vs parallel %.2f (difference %.4f); sum of cell vega %.2f vs parallel %.2f (difference %.4f)\n",
                    bk.dv01_bucket_sum, bk.dv01_parallel, bk.dv01_sum_minus_parallel, bk.vega_bucket_sum, bk.vega_parallel, bk.vega_sum_minus_parallel);

        std::printf("\nbucketed DV01 per par pillar (book, per 1 bp):\n%8s", "pillar");
        for (double tn : state.par().tenors) std::printf(" %8.3g", tn);
        std::printf("\n%8s", "DV01");
        for (double d : bk.dv01) std::printf(" %8.0f", d);
        std::printf("\n");

        std::printf("\nbook vega per 1 bp of cell ATM vol (rows: expiry, columns: tenor):\n%8s", "");
        for (double tn : bk.tenors) std::printf(" %9gy", tn);
        std::printf("\n");
        for (std::size_t i = 0; i < bk.expiries.size(); ++i) {
            std::printf("%7gy ", bk.expiries[i]);
            for (std::size_t j = 0; j < bk.tenors.size(); ++j) std::printf(" %9.0f ", bk.vega[i * bk.tenors.size() + j]);
            std::printf("\n");
        }

        // ---- (b) where the Bermudan vega sits ---------------------------------------------------------------------------------------------------------------
        std::printf("\n== (b) Bermudan vega on the expiry x tenor grid (LGM recalibrated): co-terminal strip stencil and the five largest cells ==\n");
        for (std::size_t k = 0; k < book.size(); ++k) {
            const auto* b = std::get_if<trade::BermudanSwaption>(&book[k].trade);
            if (!b) continue;
            const TradeRisk& t = rep.trades[k];
            const auto in = strip_stencil(cube, *b);
            double sum_in = 0.0, sum_abs = 0.0, sum_abs_out = 0.0;
            std::size_t n_in = 0;
            std::vector<std::pair<double, std::size_t>> mag;
            for (std::size_t c = 0; c < t.vega.size(); ++c) {
                sum_abs += std::abs(t.vega[c]);
                if (in[c]) {
                    sum_in += t.vega[c];
                    ++n_in;
                } else {
                    sum_abs_out += std::abs(t.vega[c]);
                }
                mag.push_back({std::abs(t.vega[c]), c});
            }
            std::sort(mag.begin(), mag.end(), [](auto& a, auto& b2) { return a.first > b2.first; });
            std::printf("%-26s %zu of %zu cells in the strip stencil, vega %.0f (parallel %.0f); |vega| outside the stencil %.2e (%.1e of total)\n  largest:", book[k].id.c_str(), n_in,
                        t.vega.size(), sum_in, t.vega_parallel, sum_abs_out, sum_abs > 0 ? sum_abs_out / sum_abs : 0.0);
            for (int m = 0; m < 5; ++m) {
                const std::size_t c = mag[static_cast<std::size_t>(m)].second;
                std::printf("  %gy x %gy: %.0f", t.expiries[c / t.tenors.size()], t.tenors[c % t.tenors.size()], t.vega[c]);
            }
            std::printf("\n");
        }

        // ---- (c) recalibrated vs held-zeta DV01 -------------------------------------------------------------------------------------------------------------
        std::printf("\n== (c) LGM Bermudans: parallel DV01 with recalibration (market sensitivity) vs zeta held (model sensitivity) ==\n");
        std::printf("%-26s %14s %14s %14s %12s %12s\n", "position", "DV01 recalib.", "DV01 held", "difference", "gamma recal.", "gamma held");
        for (const auto& t : rep.trades)
            if (t.has_held)
                std::printf("%-26s %14.1f %14.1f %14.1f %12.2f %12.2f\n", t.id.c_str(), t.dv01_parallel, t.dv01_parallel_held, t.dv01_parallel - t.dv01_parallel_held, t.gamma,
                            t.gamma_held);
        std::printf("bucketed DV01 of 10nc2 payer (recalibrated | held), per pillar:\n%8s", "pillar");
        for (double tn : state.par().tenors) std::printf(" %8.3g", tn);
        for (std::size_t k = 0; k < book.size(); ++k)
            if (rep.trades[k].id == "B 10nc2 payer ATM") {
                std::printf("\n%8s", "recal");
                for (double d : rep.trades[k].dv01) std::printf(" %8.0f", d);
                std::printf("\n%8s", "held");
                for (double d : rep.trades[k].dv01_held) std::printf(" %8.0f", d);
                std::printf("\n");
            }

        // ---- (d) smile dynamics -----------------------------------------------------------------------------------------------------------------------------
        std::printf("\n== (d) parallel delta (per 1 bp, central) under the three smile dynamics ==\n%-26s", "position");
        for (const auto& d : rep.options.dynamics) std::printf(" %14s", to_string(d));
        std::printf(" %14s %14s\n", "backbone-atm", "strike-atm");
        for (const auto& t : rep.trades) {
            std::printf("%-26s", t.id.c_str());
            for (const auto& d : t.dynamics_delta) std::printf(" %14.1f", d.delta);
            std::printf(" %14.1f %14.1f\n", t.dynamics_delta[1].delta - t.dynamics_delta[0].delta, t.dynamics_delta[2].delta - t.dynamics_delta[0].delta);
        }
        std::printf("%-26s", "BOOK");
        for (const auto& d : bk.dynamics_delta) std::printf(" %14.1f", d.delta);
        std::printf(" %14.1f %14.1f\n", bk.dynamics_delta[1].delta - bk.dynamics_delta[0].delta, bk.dynamics_delta[2].delta - bk.dynamics_delta[0].delta);
        std::printf("(the cube has beta = 0: the ATM vol does not move along the backbone, so SabrBackbone equals StickyAtm exactly; StickyStrike differs by the skew)\n");

        // ---- (e) Cheyette vs LGM risk -----------------------------------------------------------------------------------------------------------------------
        std::printf("\n== (e) 10nc2 payer ATM: LGM grid vs 2-factor Cheyette LSM (CRN, frozen rule, 2^17 regression paths, 8 x 2^12 Sobol pricing paths per scenario) ==\n");
        const auto t_chey0 = std::chrono::steady_clock::now();
        const Book one = {book[3]};
        RiskOptions lite;
        lite.bucketed_dv01 = false;
        lite.bucketed_vega = false;
        lite.sabr_params = false;
        lite.dynamics_deltas = false;
        lite.held_zeta = false;
        const TradeRisk lg = engine.risk(one.front(), state);
        const auto chey_pricer = std::make_shared<CheyetteBermudanPricer>(state);
        BookEntry ce = one.front();
        ce.pricer = chey_pricer;
        const RiskEngine lite_engine(lite);
        const TradeRisk ch = lite_engine.risk(ce, state);
        const double chey_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_chey0).count();
        std::printf("%-12s %14s %14s %14s %14s\n", "", "price", "DV01", "gamma", "parallel vega");
        std::printf("%-12s %14.0f %14.1f %14.2f %14.1f\n", "LGM grid", lg.price, lg.dv01_parallel, lg.gamma, lg.vega_parallel);
        std::printf("%-12s %14.0f %14.1f %14.2f %14.1f\n", "Cheyette LSM", ch.price, ch.dv01_parallel, ch.gamma, ch.vega_parallel);
        std::printf("%-12s %14.0f %14.1f %14.2f %14.1f   (s.e.; price s.e. is the pricing set only)\n", "  s.e.", ch.price_se, ch.dv01_parallel_se, ch.gamma_se, ch.vega_parallel_se);
        std::printf("%-12s %+13.1f%% %+13.1f%% %+13.1f%% %+13.1f%%   (Cheyette / LGM - 1)\n", "", 100.0 * (ch.price / lg.price - 1.0), 100.0 * (ch.dv01_parallel / lg.dv01_parallel - 1.0),
                    100.0 * (ch.gamma / lg.gamma - 1.0), 100.0 * (ch.vega_parallel / lg.vega_parallel - 1.0));
        std::printf("Cheyette gamma is INDICATIVE ONLY: the frozen exercise rule is optimal at the base scenario, not at the +-10 bp scenarios, so the second difference carries a rule bias on\n"
                    "top of its Monte Carlo noise (s.e. above); DV01 and vega only need the first-order (envelope) argument. Cheyette price is %.1f%% below the LGM grid: the Phase 4 model effect\n"
                    "(2-factor correlation), and its s.e. is the pricing set only.\n",
                    100.0 * (1.0 - ch.price / lg.price));
        std::printf("Cheyette risk run %.1f s (rule on 2^17 paths + 7 scenarios)\n", chey_s);
        std::printf("\nwrote %s/{risk_dv01,risk_vega,risk_sabr,risk_summary}.csv\n", out_dir.c_str());
        return rep.strike_refit.n_failed == 0 ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_risk_demo: %s\n", e.what());
        return 1;
    }
}
