// Phase 3 demo: 2-factor Cheyette calibrated to the SABR cube on a Bermudan's co-terminal strip, checked against its own Monte Carlo and LGM.
//
//   rvx_cheyette_demo [out_dir]
//
// 1. Bootstraps the discount curve from market/sample_par_curve.csv, calibrates the 24 fixture smiles and builds the SABR cube (as rvx_lgm_demo).
// 2. (a) For the co-terminal strips of 10nc1, 10nc2 and 20nc5 (annual): calibrates the Cheyette model with the default fixed inputs (kappa = 0.03 / 0.60,
//    rho = -0.6, c = 0.8, phi_min = 0.05; lambda on the strip expiries and the skew b fitted to the ATM and the -200 / -100 / +100 / +200 bp vols) and with
//    FixedSkew b = 0 (the Gaussian 2-factor model): results/cheyette_fit.csv.
// 3. (b) Smile check: for every strip expiry and strike offsets -200..+200 bp (steps of 50) the SABR cube vol, the Cheyette approximate-formula vol, the
//    Cheyette Monte Carlo vol of the same calibrated model (Sobol, 8 replicates of 2^14 paths, 24 steps per year, standard error from the replicates) and the 1-factor LGM
//    vol (kappa = 0.03, the co-terminal strip at its own ATM strikes): results/cheyette_smile_check.csv. This shows the size of the approximation error cell
//    by cell and where each model sits on the smile.
// 4. (c) Sensitivity of b and the fit RMSE to rho in {-0.9, -0.6, -0.3} and kappa2 in {0.3, 0.6, 1.0}: results/cheyette_param_scan.csv.
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;

namespace {

struct Structure {
    const char* name;
    double end, lockout;
};

constexpr std::size_t kReplicates = 8;
constexpr std::size_t kPathsPerReplicate = 1u << 14;
constexpr double kStepsPerYear = 24.0;
constexpr double kLgmKappa = 0.03;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct McVol {
    double vol{kNaN}, se{kNaN};
};

// MC vols of the calibrated model at the strikes of one strip expiry: the deflated swaption payoff (OTM side, as in the tests) on every path, replicate
// means -> price and its standard error, vol = Bachelier inversion, s.e. = price s.e. / vega.
std::vector<McVol> mc_vols(const mc::CheyettePaths& paths, std::size_t date_index, const trade::FixedLeg& leg, double forward, double annuity,
                           const std::vector<double>& strikes) {
    const auto pay_dates = leg.fixed_leg_dates();
    const auto tau = leg.fixed_leg_accruals();
    const std::size_t np = paths.n_paths();
    std::vector<double> p(pay_dates.size() * np);
    paths.zcb(date_index, pay_dates, p);
    const auto inv_n = paths.inv_numeraire(date_index);
    std::vector<double> ann(np), base(np);
    for (std::size_t i = 0; i < np; ++i) {
        double a = 0.0;
        for (std::size_t j = 0; j < pay_dates.size(); ++j) a += tau[j] * p[j * np + i];
        ann[i] = a;
        base[i] = 1.0 - p[(pay_dates.size() - 1) * np + i]; // P(t, T_0) = 1 at the expiry
    }
    const double T = paths.dates()[date_index];
    const std::size_t g = np / kReplicates;
    std::vector<McVol> out;
    for (const double K : strikes) {
        const bool payer = K >= forward;
        double gm[kReplicates];
        for (std::size_t r = 0; r < kReplicates; ++r) {
            double sum = 0.0;
            for (std::size_t i = r * g; i < (r + 1) * g; ++i) {
                const double v = base[i] - K * ann[i];
                sum += inv_n[i] * std::max(payer ? v : -v, 0.0);
            }
            gm[r] = sum / static_cast<double>(g);
        }
        double mean = 0.0;
        for (double x : gm) mean += x;
        mean /= static_cast<double>(kReplicates);
        double var = 0.0;
        for (double x : gm) var += (x - mean) * (x - mean);
        const double se = std::sqrt(var / static_cast<double>(kReplicates - 1) / static_cast<double>(kReplicates));
        McVol m;
        m.vol = model::bachelier_implied_vol(mean, forward, K, T, annuity, payer);
        if (std::isfinite(m.vol) && m.vol > 0.0) {
            const double h = 1e-6;
            const double vega = (model::bachelier_price(forward, K, T, m.vol + h, annuity, payer) - model::bachelier_price(forward, K, T, m.vol - h, annuity, payer)) / (2.0 * h);
            m.se = se / vega;
        }
        out.push_back(m);
    }
    return out;
}

std::string offset_tag(double off) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%s%g", off < 0.0 ? "m" : "p", std::abs(off));
    return buf;
}

double bp(double v) { return 1e4 * v; }

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string out_dir = argc > 1 ? argv[1] : RVX_RESULTS_DIR;
        std::filesystem::create_directories(out_dir);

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

        const Structure structures[] = {{"10nc1", 10.0, 1.0}, {"10nc2", 10.0, 2.0}, {"20nc5", 20.0, 5.0}};
        const calib::CheyetteCalibOptions defaults;
        const auto& offsets = defaults.offsets_bp;

        std::FILE* f_fit = std::fopen((out_dir + "/cheyette_fit.csv").c_str(), "w");
        std::FILE* f_smile = std::fopen((out_dir + "/cheyette_smile_check.csv").c_str(), "w");
        std::FILE* f_scan = std::fopen((out_dir + "/cheyette_param_scan.csv").c_str(), "w");
        if (!f_fit || !f_smile || !f_scan) throw std::runtime_error("cannot write into " + out_dir);

        std::fprintf(f_fit, "strip,mode,expiry,tenor,forward_pct,lambda_bp,b,atm_target_bp,atm_error_bp");
        for (double d : offsets) std::fprintf(f_fit, ",err_bp_%s", offset_tag(d).c_str());
        std::fprintf(f_fit, ",cell_status,strip_rmse_bp,strip_status,at_bound\n");
        std::fprintf(f_smile, "strip,expiry,tenor,offset_bp,strike_pct,sabr_vol_bp,cheyette_approx_vol_bp,cheyette_mc_vol_bp,cheyette_mc_se_bp,approx_minus_mc_bp,"
                              "approx_minus_sabr_bp,mc_minus_sabr_bp,lgm_vol_bp,lgm_minus_sabr_bp\n");
        std::fprintf(f_scan, "strip,rho,kappa2,b,rmse_bp,rmse_b0_bp,at_bound,status\n");

        // (a) fit -------------------------------------------------------------------------------------------------------------------------------------
        std::vector<calib::CheyetteCalibrationResult> fits;
        std::vector<trade::BermudanSwaption> bermudans;
        std::printf("== (a) calibration (kappa = %.2f / %.2f, rho = %.1f, c = %.1f; offsets -200 / -100 / +100 / +200 bp) ==\n", defaults.kappa1, defaults.kappa2,
                    defaults.rho, defaults.c);
        for (const Structure& st : structures) {
            const double atm = trade::leg_par_rate(curve, trade::FixedLeg{st.lockout, st.end, 1}).forward;
            bermudans.push_back(trade::make_bermudan_nc(st.end, st.lockout, 1, atm, true));
            const auto& bm = bermudans.back();
            calib::CheyetteCalibOptions gauss;
            gauss.mode = calib::CheyetteCalibMode::FixedSkew;
            gauss.fixed_b = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            const auto full = calib::calibrate_cheyette(curve, cube, bm, defaults);
            const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto g0 = calib::calibrate_cheyette(curve, cube, bm, gauss);
            fits.push_back(full);
            std::printf("\n%s: b = %+.3f, fit RMSE %.2f bp over %zu expiries x %zu offsets (b = 0: %.2f bp), status %s%s, %.1f ms, max ATM error %.1e bp\n", st.name,
                        full.b, full.rmse_bp, full.cells.size(), offsets.size(), g0.rmse_bp, calib::to_string(full.status), full.at_bound ? " (AT BOUND)" : "", ms,
                        full.max_atm_error_bp);
            std::printf("%8s %10s %10s", "expiry", "lambda_bp", "atm_bp");
            for (double d : offsets) std::printf(" %9s", ("err" + std::string(d < 0 ? "" : "+") + std::to_string(static_cast<int>(d))).c_str());
            std::printf(" %9s\n", "status");
            for (const auto* res : {&full, &g0}) {
                const char* mode = res == &full ? "calibrated" : "b0";
                for (const auto& c : res->cells) {
                    std::fprintf(f_fit, "%s,%s,%g,%g,%.6f,%.4f,%.6f,%.4f,%.3e", st.name, mode, c.expiry, c.tenor, 100.0 * c.forward, bp(c.lambda), res->b, bp(c.target_vol),
                                 c.atm_error_bp);
                    for (double e : c.errors_bp) std::fprintf(f_fit, ",%.4f", e);
                    std::fprintf(f_fit, ",%s,%.4f,%s,%d\n", calib::to_string(c.status), res->rmse_bp, calib::to_string(res->status), res->at_bound ? 1 : 0);
                    if (res == &full) {
                        std::printf("%8g %10.2f %10.2f", c.expiry, bp(c.lambda), bp(c.target_vol));
                        for (double e : c.errors_bp) std::printf(" %+9.2f", e);
                        std::printf(" %9s\n", calib::to_string(c.status));
                    }
                }
            }
        }
        std::fclose(f_fit);

        // (b) smile check -------------------------------------------------------------------------------------------------------------------------------
        const std::vector<double> grid_offsets = {-200.0, -150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0, 200.0};
        std::printf("\n== (b) smile check: Cheyette approximate formula vs Cheyette MC (Sobol, %zu x %zu paths, %.0f steps/yr) vs SABR cube vs LGM (kappa %.2f) ==\n",
                    kReplicates, kPathsPerReplicate, kStepsPerYear, kLgmKappa);
        struct Gap {
            double abs_max_100{0.0}, abs_max_200{0.0}, rms{0.0};
            std::size_t n{0};
        };
        for (std::size_t s = 0; s < std::size(structures); ++s) {
            const Structure& st = structures[s];
            const auto& bm = bermudans[s];
            const auto& fit = fits[s];
            std::vector<double> expiries;
            for (const auto& c : fit.cells) expiries.push_back(c.expiry);

            // LGM on the same strip at its own ATM strikes (the strip's strikes = the forwards of the co-terminal swaps)
            std::vector<trade::EuropeanSwaption> lgm_strip;
            for (std::size_t k = 0; k < bm.n_exercises(); ++k) {
                auto sw = bm.coterminal(k);
                sw.strike = trade::leg_par_rate(curve, sw.leg).forward;
                lgm_strip.push_back(sw);
            }
            const auto lgm = calib::calibrate_lgm_strip(curve, cube, lgm_strip, kLgmKappa, calib::LgmCalibMode::StrikeMatched);

            const auto t0 = std::chrono::steady_clock::now();
            mc::CheyetteSimOptions so;
            so.rng = mc::RngKind::Sobol;
            so.rqmc_replicates = kReplicates;
            so.steps_per_year = kStepsPerYear;
            const auto paths = mc::simulate_cheyette(fit.model, expiries, kReplicates * kPathsPerReplicate, 20240601 + s, so);
            const double sim_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            std::printf("\n%s (b = %+.3f, simulation %.1f s, phi floor active in %zu of %zu path-steps): approx - MC gap in bp (MC s.e.)\n", st.name, fit.b, sim_s,
                        paths.phi_floor_hits(), paths.n_paths() * paths.n_steps());
            std::printf("%8s", "expiry");
            for (double d : grid_offsets) std::printf(" %13s", (std::string(d < 0 ? "" : "+") + std::to_string(static_cast<int>(d))).c_str());
            std::printf("\n");

            Gap gap;
            // mean (over expiries) of model - SABR per offset, for the wing summary
            std::vector<double> sabr_minus_atm(grid_offsets.size(), 0.0), approx_m_sabr(grid_offsets.size(), 0.0), mc_m_sabr(grid_offsets.size(), 0.0),
                lgm_m_sabr(grid_offsets.size(), 0.0);
            for (std::size_t k = 0; k < fit.cells.size(); ++k) {
                const auto& c = fit.cells[k];
                const trade::FixedLeg leg = bm.leg(k);
                const model::CheyetteSwaptionApprox ap(fit.model, leg);
                std::vector<double> strikes;
                for (double d : grid_offsets) strikes.push_back(c.forward + 1e-4 * d);
                const auto mcv = mc_vols(paths, k, leg, c.forward, c.annuity, strikes);
                const double atm_cube = cube.normal_vol(c.expiry, c.tenor, c.forward);
                std::printf("%8g", c.expiry);
                for (std::size_t j = 0; j < grid_offsets.size(); ++j) {
                    const double K = strikes[j];
                    const double sabr = cube.normal_vol(c.expiry, c.tenor, K);
                    const double approx = ap.price(K, K >= c.forward).implied_vol;
                    const double lgm_vol = K >= 0.0 ? model::lgm_european_implied_vol(lgm.model, trade::EuropeanSwaption{c.expiry, leg, K, K >= c.forward, 1.0}) : kNaN;
                    const double gap_bp = bp(approx - mcv[j].vol), se_bp = bp(mcv[j].se);
                    std::fprintf(f_smile, "%s,%g,%g,%g,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", st.name, c.expiry, c.tenor, grid_offsets[j], 100.0 * K, bp(sabr),
                                 bp(approx), bp(mcv[j].vol), se_bp, gap_bp, bp(approx - sabr), bp(mcv[j].vol - sabr), bp(lgm_vol), bp(lgm_vol - sabr));
                    std::printf(" %+7.2f(%.2f)", gap_bp, se_bp);
                    const double off = std::abs(grid_offsets[j]);
                    if (off <= 100.0) gap.abs_max_100 = std::max(gap.abs_max_100, std::abs(gap_bp));
                    else gap.abs_max_200 = std::max(gap.abs_max_200, std::abs(gap_bp));
                    gap.rms += gap_bp * gap_bp;
                    ++gap.n;
                    const double nk = static_cast<double>(fit.cells.size());
                    sabr_minus_atm[j] += bp(sabr - atm_cube) / nk;
                    approx_m_sabr[j] += bp(approx - sabr) / nk;
                    mc_m_sabr[j] += bp(mcv[j].vol - sabr) / nk;
                    lgm_m_sabr[j] += bp(lgm_vol - sabr) / nk;
                }
                std::printf("\n");
            }
            std::printf("%s approx vs MC: worst |gap| %.2f bp for |offset| <= 100, %.2f bp for |offset| = 150 / 200, rms %.2f bp over %zu cells x offsets\n", st.name,
                        gap.abs_max_100, gap.abs_max_200, std::sqrt(gap.rms / static_cast<double>(gap.n)), fit.cells.size());
            std::printf("%s mean over expiries, bp (model - SABR cube):\n%10s", st.name, "offset");
            for (double d : grid_offsets) std::printf(" %8s", (std::string(d < 0 ? "" : "+") + std::to_string(static_cast<int>(d))).c_str());
            std::printf("\n%10s", "SABR-ATM");
            for (double v : sabr_minus_atm) std::printf(" %+8.2f", v);
            std::printf("\n%10s", "Chey MC");
            for (double v : mc_m_sabr) std::printf(" %+8.2f", v);
            std::printf("\n%10s", "Chey appr");
            for (double v : approx_m_sabr) std::printf(" %+8.2f", v);
            std::printf("\n%10s", "LGM");
            for (double v : lgm_m_sabr) std::printf(" %+8.2f", v);
            std::printf("\n");
        }
        std::fclose(f_smile);

        // (c) parameter scan ----------------------------------------------------------------------------------------------------------------------------
        std::printf("\n== (c) sensitivity of b and the fit RMSE to rho and kappa2 (kappa1 = %.2f, c = %.1f) ==\n", defaults.kappa1, defaults.c);
        std::printf("%-6s %6s %8s %10s %10s %12s %s\n", "strip", "rho", "kappa2", "b", "rmse_bp", "rmse_b0_bp", "status");
        for (std::size_t s = 0; s < std::size(structures); ++s)
            for (const double rho : {-0.9, -0.6, -0.3})
                for (const double kappa2 : {0.3, 0.6, 1.0}) {
                    calib::CheyetteCalibOptions o;
                    o.rho = rho;
                    o.kappa2 = kappa2;
                    const auto r = calib::calibrate_cheyette(curve, cube, bermudans[s], o);
                    o.mode = calib::CheyetteCalibMode::FixedSkew;
                    o.fixed_b = 0.0;
                    const auto r0 = calib::calibrate_cheyette(curve, cube, bermudans[s], o);
                    std::fprintf(f_scan, "%s,%g,%g,%.6f,%.4f,%.4f,%d,%s\n", structures[s].name, rho, kappa2, r.b, r.rmse_bp, r0.rmse_bp, r.at_bound ? 1 : 0,
                                 calib::to_string(r.status));
                    std::printf("%-6s %6.1f %8.1f %10.3f %10.3f %12.3f %s%s\n", structures[s].name, rho, kappa2, r.b, r.rmse_bp, r0.rmse_bp, calib::to_string(r.status),
                                r.at_bound ? " (at bound)" : "");
                }
        std::fclose(f_scan);

        std::printf("\nwrote %s/{cheyette_fit,cheyette_smile_check,cheyette_param_scan}.csv\n", out_dir.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_cheyette_demo: %s\n", e.what());
        return 1;
    }
}
