// Phase 6 demo: model uncertainty, reserve sizing, desk limits and stress tests for the Phase 5 book.
//
//   rvx_reserve_demo [out_dir] [--quick]
//
// 1. Market: the fixture par curve and the 24 calibrated fixture smiles (SABR cube, StickyAtm dynamics), as in the earlier demos.
// 2. Book (100m notional each, signed): long 5y10y payer ATM, short 2y10y receiver ATM - 50 bp, long 10y10y payer ATM + 100 bp (SABR cube), long 10nc2 payer ATM, short 20nc5
//    receiver ATM, long 10nc5 payer ATM + 100 bp. Every trade is valued under the model set: desk LGM StrikeMatched at the market-implied kappa*, LGM across the admissible kappa
//    band, LGM Atm calibration, the Cheyette 2F grid (rho x kappa2, skew fitted) and FixedSkew b = 0 (Longstaff-Schwartz, rule-replicated, 24 steps / year), and the SABR European floor.
//    kappa* is fitted with the Atm strip calibration (independent of the trade's strike); a variant is admitted only if its RMSE on the cube's secondary set is within delta (0.5 bp)
//    of the best variant's (the Cheyette grid is calibrated and scored for every trade, the Monte Carlo runs for the admitted variants only).
// 3. Divergence raw and normalised (V_norm = SABR European floor + the variant's switch premium), reserve per trade and for the book (sum and netted), attribution, vega-normalised
//    scores and book limits, the structure limit table (ATM Bermudans maturity x lockout, payer / receiver, long / short) and the stress tests.
// Writes reserve_models.csv, reserve_trades.csv, reserve_book.csv, reserve_limits.csv, reserve_stress.csv, reserve_delta_sensitivity.csv and kappa_implied.csv into out_dir (default results/);
// python/run_reserve_report.py turns them into results/reserve_report.md and SVGs. The run prints progress; --quick uses small path counts (a smoke test, not the study).
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/reserve/divergence.hpp"
#include "rvx/reserve/kappa_implied.hpp"
#include "rvx/reserve/limits.hpp"
#include "rvx/reserve/model_set.hpp"
#include "rvx/reserve/reserve.hpp"
#include "rvx/reserve/sensitivity.hpp"
#include "rvx/reserve/stress.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

using namespace rvx;
using namespace rvx::reserve;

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

double bp_of(double amount, double notional) { return 1e4 * amount / notional; }

} // namespace

int main(int argc, char** argv) {
    try {
        std::string out_dir = RVX_RESULTS_DIR;
        bool quick = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--quick") == 0) quick = true;
            else out_dir = argv[i];
        }
        std::filesystem::create_directories(out_dir);
        const auto t0 = std::chrono::steady_clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        const Progress progress = [&](const std::string& what) { std::printf("  [%7.1f s] %s\n", elapsed(), what.c_str()); std::fflush(stdout); };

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
        const risk::MarketState state(pq, cells, risk::SmileDynamics::StickyAtm);

        const std::vector<Position> book = {
            {"E 5y10y payer ATM", european(curve, 5.0, 10.0, 0.0, true), +1.0},
            {"E 2y10y receiver ATM-50", european(curve, 2.0, 10.0, -0.005, false), -1.0},
            {"E 10y10y payer ATM+100", european(curve, 10.0, 10.0, 0.01, true), +1.0},
            {"B 10nc2 payer ATM", bermudan(curve, 10.0, 2.0, 0.0, true), +1.0},
            {"B 20nc5 receiver ATM", bermudan(curve, 20.0, 5.0, 0.0, false), -1.0},
            {"B 10nc5 payer ATM+100", bermudan(curve, 10.0, 5.0, 0.01, true), +1.0},
        };

        ModelSetOptions mo;
        if (quick) {
            mo.mc.n_regression = 1u << 12;
            mo.mc.n_pricing = 1u << 12;
            mo.mc.n_rules = 2;
            mo.mc.ab_outer = 60;
            mo.mc.ab_inner = 40;
        }
        const ModelSet models(mo);
        // The structure table values 22 Bermudans with the same full model set: the 10 Cheyette variants are calibrated and scored on every structure's secondary set (cheap) and the
        // Monte Carlo (about 5 s per variant and structure) runs for the admitted ones only.
        const ReserveOptions ropt; // k_se = 2
        const LimitOptions lopt;   // score threshold 2 bp, budget 1m

        std::printf("Phase 6 demo%s: %zu positions, notional %.0f m each; Cheyette variants: %zu x (%zu rules x (2^%d regression + 2^%d pricing) Sobol paths), %.0f steps / year\n",
                    quick ? " (--quick: small path counts)" : "", book.size(), kNotional / 1e6, models.cheyette_variants().size(), mo.mc.n_rules,
                    static_cast<int>(std::lround(std::log2(static_cast<double>(mo.mc.n_regression)))), static_cast<int>(std::lround(std::log2(static_cast<double>(mo.mc.n_pricing)))),
                    mo.mc.steps_per_year);

        // ---- valuation of the book ---------------------------------------------------------------------------------------------------------------------------
        McCache cache; // the Cheyette prices of the book, shared with the delta sensitivity below
        ValuationOptions book_vo;
        book_vo.cache = &cache;
        std::vector<TradeValuation> vals = value_book(book, state, models, book_vo, progress);
        for (auto& tv : vals) attach_divergence(tv, desk_parallel_vega(state, tv, models));
        std::vector<ReserveInput> in_n, in_r;
        std::vector<TradeReserve> res_n, res_r;
        for (const auto& tv : vals) {
            in_n.push_back(make_reserve_input(tv, ReserveBasis::Normalised));
            in_r.push_back(make_reserve_input(tv, ReserveBasis::Raw));
            res_n.push_back(compute_reserve(in_n.back(), ropt));
            res_r.push_back(compute_reserve(in_r.back(), ropt));
        }
        const BookReserve bk = book_reserve(in_n, res_n, ropt), bk_raw = book_reserve(in_r, res_r, ropt);
        const auto tl = trade_limits(vals, res_n, lopt);
        const BookLimits bl = book_limits(vals, res_n, tl, lopt);
        write_models_csv(vals, out_dir + "/reserve_models.csv");
        write_trades_csv(out_dir + "/reserve_trades.csv", vals, res_n, res_r, tl);
        write_book_csv(out_dir + "/reserve_book.csv", bk, bk_raw, bl);
        std::printf("[%7.1f s] book valued\n", elapsed());

        // ---- structure limits --------------------------------------------------------------------------------------------------------------------------------
        std::vector<TradeValuation> struct_vals;
        const auto rows = structure_limits(state, models, {}, ropt, lopt, {}, progress, &struct_vals);
        write_structures_csv(out_dir + "/reserve_limits.csv", rows);
        {
            std::vector<TradeValuation> all = vals;
            all.insert(all.end(), struct_vals.begin(), struct_vals.end());
            write_kappa_csv(all, out_dir + "/kappa_implied.csv");
        }
        std::printf("[%7.1f s] structure table done\n", elapsed());

        // ---- stress ------------------------------------------------------------------------------------------------------------------------------------------
        const StressResult sr = run_stress(state, vals, models, default_stress_scenarios(), {}, progress);
        write_stress_csv(sr, out_dir + "/reserve_stress.csv");
        std::printf("[%7.1f s] stress tests done\n", elapsed());

        // ---- sensitivity of the reserve to the secondary-fit tolerance delta -------------------------------------------------------------------------------------------
        const std::vector<double> sens_deltas = {0.5, 2.0, 5.0};
        const DeltaSensitivity ds = delta_sensitivity(book, state, models, sens_deltas, book_vo, ropt, progress);
        write_delta_sensitivity_csv(ds, out_dir + "/reserve_delta_sensitivity.csv");
        std::printf("[%7.1f s] delta sensitivity done\n", elapsed());

        // ================================== headline tables ==========================================================================================================
        std::printf("\n== (a) market-implied kappa per Bermudan (LGM Atm-calibrated to the co-terminal strip: kappa* does not depend on the trade strike; RMSE of the 1y / 2y-tenor secondary Europeans vs the cube) ==\n");
        std::printf("%-26s %8s %10s %9s %9s %6s %s\n", "trade", "kappa*", "RMSE* bp", "band lo", "band hi", "#inst", "flags");
        auto kappa_line = [&](const TradeValuation& tv) {
            if (!tv.has_kappa_fit) return;
            const auto& k = tv.kappa;
            std::printf("%-26s %8.4f %10.4f %9.4f %9.4f %6zu %s\n", tv.id.c_str(), k.kappa_star, k.rmse_star_bp, k.band_lo, k.band_hi, k.n_instruments,
                        tv.kappa_flags.empty() ? "" : ("FLAG: " + tv.kappa_flags).c_str());
        };
        for (const auto& tv : vals) kappa_line(tv);
        std::printf("(band = {kappa : RMSE <= RMSE* + %.1f bp}; RMSE range over the scanned kappa grid -0.05 .. 0.20:", KappaImpliedOptions{}.delta_bp);
        for (const auto& tv : vals)
            if (tv.has_kappa_fit) std::printf(" %.2f", tv.kappa.rmse_range_bp);
        std::printf(" bp)\n");

        std::printf("\n== (b) value of every variant (bp of notional; raw = the model's own price, norm = SABR European floor + switch premium; div = minus the desk) ==\n");
        for (const auto& tv : vals) {
            std::printf("\n%-26s qty %+.0f  desk kappa %.4f  SABR floor %.2f bp  desk vega %.0f per bp  (%s)\n", tv.id.c_str(), tv.quantity, tv.desk_kappa, bp_of(tv.sabr_floor, tv.notional),
                        tv.desk_vega_per_bp, tv.description.c_str());
            if (!tv.kappa_flags.empty()) std::printf("  KAPPA FIT FLAG: %s\n", tv.kappa_flags.c_str());
            std::printf("  secondary-fit rule %s: reference RMSE %.2f bp, delta %.2f bp, %zu secondary instruments\n", tv.secondary_rule ? "applied" : "not applied (single exercise)",
                        tv.secondary_reference_bp, tv.secondary_delta_bp, tv.n_secondary);
            std::printf("  %-22s %-5s %8s %9s %9s %9s %9s %8s %9s %9s %s\n", "variant", "adm", "sec RMSE", "raw", "own Euro", "premium", "norm", "norm s.e.", "raw div", "norm div", "note");
            for (const auto& v : tv.variants) {
                if (v.group == Group::Floor) continue;
                std::printf("  %-22s %-5s %8.2f %9.2f %9.2f %9.2f %9.2f %8.2f %+9.2f %+9.2f %s%s\n", v.name.c_str(), v.admissible ? "yes" : "NO", v.secondary_rmse_bp, bp_of(v.raw, tv.notional),
                            bp_of(v.own_european, tv.notional), bp_of(v.switch_premium, tv.notional), bp_of(v.normalised, tv.notional), bp_of(v.normalised_se, tv.notional),
                            v.raw_div_bp, v.norm_div_bp, v.in_reserve ? "" : "(reference) ", v.reason.c_str());
                if (v.has_ab) std::printf("    AB gap %.2f bp (s.e. %.2f), %.3f%% of the price\n", bp_of(v.ab_gap, tv.notional), bp_of(v.ab_gap_se, tv.notional), 100.0 * v.ab_gap_rel);
            }
        }

        std::printf("\n== (c) spread of the in-reserve variants per trade (bp of notional): raw vs normalised (max - min over admissible variants incl. the desk) ==\n");
        std::printf("%-26s %12s %12s %10s %10s\n", "trade", "raw spread", "norm spread", "raw/vega", "norm/vega");
        for (const auto& tv : vals) {
            double rmin = 1e300, rmax = -1e300, nmin = 1e300, nmax = -1e300;
            for (const auto& v : tv.variants) {
                if (!v.in_reserve || !v.admissible || !v.priced) continue;
                rmin = std::min(rmin, v.raw); rmax = std::max(rmax, v.raw);
                nmin = std::min(nmin, v.normalised); nmax = std::max(nmax, v.normalised);
            }
            const double vg = tv.desk_vega_per_bp;
            std::printf("%-26s %12.2f %12.2f %9.2fbp %9.2fbp\n", tv.id.c_str(), bp_of(rmax - rmin, tv.notional), bp_of(nmax - nmin, tv.notional), (rmax - rmin) / std::abs(vg),
                        (nmax - nmin) / std::abs(vg));
        }

        std::printf("\n== (d) reserve per trade (currency, position level; k_se = %.0f) ==\n", ropt.k_se);
        std::printf("%-26s %4s %12s %12s %12s %10s %8s | %9s %9s %9s %9s | %-18s\n", "trade", "qty", "reserve", "half-range", "raw reserve", "score bp", "flag", "kappa", "factor",
                    "calib.", "MC", "binding variant");
        for (std::size_t i = 0; i < vals.size(); ++i) {
            const auto &n = res_n[i], &r = res_r[i];
            std::printf("%-26s %+4.0f %12.0f %12.0f %12.0f %10.3f %8s | %9.0f %9.0f %9.0f %9.0f | %-18s\n", vals[i].id.c_str(), vals[i].quantity, n.defined ? n.reserve : NAN,
                        n.defined ? n.half_range : NAN, r.defined ? r.reserve : NAN, tl[i].score_bp, tl[i].above_threshold ? "ABOVE" : (n.defined ? "ok" : "UNDEF"), n.attr_kappa,
                        n.attr_factor, n.attr_calibration, n.attr_mc, n.binding_variant.c_str());
        }
        for (const auto& tv : vals)
            if (!tv.kappa_flags.empty()) std::printf("  FLAG %-26s kappa fit: %s (the reserve of this trade rests on a kappa that is not bounded by the secondary set)\n", tv.id.c_str(), tv.kappa_flags.c_str());
        std::printf("BOOK  reserve (sum, no netting) %.0f  | netted (joint variants, '%s', %zu candidates) %.0f  | diversification %.1f%% | raw reserve sum %.0f (netted %.0f)\n", bk.reserve,
                    bk.netted_variant.c_str(), bk.n_joint_variants, bk.reserve_netted, 100.0 * bk.diversification(), bk_raw.reserve, bk_raw.reserve_netted);
        std::printf("      attribution of the sum: kappa band %.0f, factor / skew %.0f, calibration %.0f, MC buffer %.0f%s\n", bk.attr_kappa, bk.attr_factor, bk.attr_calibration, bk.attr_mc,
                    bk.complete ? "" : "  (INCOMPLETE: some trades have no admissible variant)");
        std::printf("      limits: reserve / |net PV| %.2f%% (gross PV %.2f%%), book vega %.0f per bp -> reserve = %.2f bp of parallel vol, top-%zu trades hold %.1f%% of the reserve, %zu trade(s) above %.1f bp\n",
                    100.0 * bl.reserve_over_pv_net, 100.0 * bl.reserve_over_pv_gross, bl.vega, bl.reserve_over_vega_bp, lopt.top_n, 100.0 * bl.top_share, bl.n_flagged, lopt.score_threshold_bp);

        std::printf("\n== (e) structure limits: reserve per unit notional of ATM Bermudans (bp of notional) and the notional a %.0f reserve budget buys ==\n", lopt.reserve_budget);
        std::printf("%-16s %-6s %7s %17s %9s %9s %9s %9s %14s %s\n", "structure", "pos", "kappa*", "band", "reserve", "half-rng", "raw res.", "score bp", "max notional", "binding");
        for (const auto& r : rows)
            std::printf("%-16s %-6s %7.4f [%6.3f,%6.3f] %9.2f %9.2f %9.2f %9.3f %14.0f %s%s\n", r.id.c_str(), r.long_position ? "long" : "short", r.kappa_star, r.band_lo, r.band_hi,
                        r.reserve_bp, r.half_range_bp, r.raw_reserve_bp, r.score_bp, r.max_notional, r.binding_variant.c_str(), r.defined ? "" : " UNDEFINED");

        std::printf("\n== (f) stress tests (reduced model set: LGM band / grid / Atm in full, Cheyette default variant only; reserve = desk reserve of the book) ==\n");
        std::printf("full-set base book reserve %.0f; reduced-set base %.0f\n", sr.base_full_reserve, sr.scenarios.front().book_reserve);
        std::printf("%-16s %-8s %14s %14s %14s %14s %9s\n", "scenario", "set", "book P&L", "book reserve", "d reserve", "netted", "order chg");
        for (const auto* sp : [&] { std::vector<const StressScenarioResult*> v = {&sr.base_full}; for (const auto& x : sr.scenarios) v.push_back(&x); return v; }()) {
            const auto& s = *sp;
            std::printf("%-16s %-8s %14.0f %14.0f %+14.0f %14.0f %9zu\n", s.scenario.name.c_str(), s.model_set.c_str(), s.book_pnl, s.book_reserve, s.delta_reserve, s.book_reserve_netted,
                        s.n_ordering_changes);
        }

        std::printf("\n== (g) sensitivity of the reserve to delta (the shared secondary-fit tolerance: kappa band and admissibility of every variant) ==\n");
        std::printf("%-26s", "trade");
        for (double d : sens_deltas) std::printf(" %12s%-4.1f", "delta ", d);
        std::printf("   admitted variants at delta = %.1f / %.1f / %.1f (alternatives)\n", sens_deltas[0], sens_deltas[1], sens_deltas[2]);
        for (std::size_t i = 0; i < book.size(); ++i) {
            std::printf("%-26s", book[i].id.c_str());
            for (std::size_t k = 0; k < sens_deltas.size(); ++k) std::printf(" %16.0f", ds.rows[k * book.size() + i].reserve);
            std::printf("   ");
            for (std::size_t k = 0; k < sens_deltas.size(); ++k) std::printf("%s%zu", k ? " / " : "", ds.rows[k * book.size() + i].n_alternatives);
            std::printf("\n");
        }
        std::printf("%-26s", "BOOK (sum)");
        for (const auto& b : ds.books) std::printf(" %16.0f", b.reserve);
        std::printf("\n");

        std::printf("\nwrote %s/{reserve_models,reserve_trades,reserve_book,reserve_limits,reserve_stress,reserve_delta_sensitivity,kappa_implied}.csv; total %.1f s\n", out_dir.c_str(), elapsed());
        return bk.complete ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_reserve_demo: %s\n", e.what());
        return 1;
    }
}
