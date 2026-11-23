// Phase 2 demo: 1-factor LGM calibrated to the SABR cube on a Bermudan's co-terminal strip, priced on a deterministic grid.
//
//   rvx_lgm_demo [out_dir]
//
// 1. Bootstraps the discount curve from market/sample_par_curve.csv, calibrates the 24 fixture smiles (as rvx_sabr_demo) and builds the SABR cube.
// 2. For every Bermudan 10nc1, 10nc2, 10nc5, 20nc5 (annual, payer and receiver), strikes ATM (the forward of the swap that starts at the first
//    exercise date) and ATM +- 100 bp, and both calibration modes (StrikeMatched = the strip at the Bermudan's strike, Atm = the strip at its own
//    forwards), kappa = 0.03: calibrates the LGM, prices the Bermudan on the grid and compares with the most valuable co-terminal European.
// 3. Kappa scan (-0.02, 0, 0.01, 0.03, 0.05, 0.10) of the 10nc2 ATM payer (StrikeMatched).
// 4. Writes, into out_dir (default results/): lgm_bermudans.csv, lgm_kappa_scan.csv, lgm_boundary.csv and prints the headline numbers.
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;

namespace {

struct Structure {
    const char* name;
    double end, lockout;
};
struct Strike {
    const char* label;
    double offset;
};
struct Row {
    std::string structure, side, strike_label, mode;
    double strike{}, price{}, max_european{}, premium{}, zeta_last{};
    std::size_t argmax{};
    double argmax_time{};
    std::size_t n_floored{};
};

const char* mode_name(calib::LgmCalibMode m) { return m == calib::LgmCalibMode::Atm ? "atm" : "strike_matched"; }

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
        constexpr double kappa = 0.03;

        const Structure structures[] = {{"10nc1", 10.0, 1.0}, {"10nc2", 10.0, 2.0}, {"10nc5", 10.0, 5.0}, {"20nc5", 20.0, 5.0}};
        const Strike strikes[] = {{"atm-100", -0.01}, {"atm", 0.0}, {"atm+100", 0.01}};

        std::FILE* f_b = std::fopen((out_dir + "/lgm_bermudans.csv").c_str(), "w");
        std::FILE* f_k = std::fopen((out_dir + "/lgm_kappa_scan.csv").c_str(), "w");
        std::FILE* f_x = std::fopen((out_dir + "/lgm_boundary.csv").c_str(), "w");
        if (!f_b || !f_k || !f_x) throw std::runtime_error("cannot write into " + out_dir);
        std::fprintf(f_b, "structure,side,strike_label,strike,mode,kappa,price_bp,max_european_bp,argmax_european_time,switch_premium_bp,premium_pct_of_max_european,"
                          "zeta_last,n_floored\n");
        std::fprintf(f_x, "structure,side,strike_label,mode,exercise_time,status,x_star,swap_rate_pct\n");

        std::vector<Row> rows;
        std::printf("%-6s %-8s %-8s %-15s %9s %12s %12s %8s %12s %9s\n", "struct", "side", "strike", "mode", "strike_%", "bermudan_bp", "max_euro_bp",
                    "best_k", "premium_bp", "premium_%");
        for (const Structure& st : structures) {
            const double atm = trade::leg_par_rate(curve, trade::FixedLeg{st.lockout, st.end, 1}).forward;
            for (const bool payer : {true, false}) {
                for (const Strike& sk : strikes) {
                    for (const auto mode : {calib::LgmCalibMode::StrikeMatched, calib::LgmCalibMode::Atm}) {
                        const auto b = trade::make_bermudan_nc(st.end, st.lockout, 1, atm + sk.offset, payer, 1.0);
                        const auto cal = calib::calibrate_lgm(curve, cube, b, kappa, mode);
                        const auto res = model::lgm_bermudan_price(cal.model, b);
                        Row r;
                        r.structure = st.name;
                        r.side = payer ? "payer" : "receiver";
                        r.strike_label = sk.label;
                        r.mode = mode_name(mode);
                        r.strike = b.strike;
                        r.price = res.price;
                        r.max_european = res.max_european;
                        r.premium = res.switch_premium;
                        r.zeta_last = cal.cells.back().zeta;
                        r.argmax = res.argmax_european;
                        r.argmax_time = b.exercise_times[res.argmax_european];
                        r.n_floored = cal.violations.size();
                        rows.push_back(r);
                        std::fprintf(f_b, "%s,%s,%s,%.8f,%s,%g,%.4f,%.4f,%g,%.4f,%.4f,%.6e,%zu\n", r.structure.c_str(), r.side.c_str(), r.strike_label.c_str(),
                                     r.strike, r.mode.c_str(), kappa, 1e4 * r.price, 1e4 * r.max_european, r.argmax_time, 1e4 * r.premium,
                                     100.0 * r.premium / r.max_european, r.zeta_last, r.n_floored);
                        for (const auto& bd : res.boundary)
                            std::fprintf(f_x, "%s,%s,%s,%s,%g,%s,%.6f,%.6f\n", r.structure.c_str(), r.side.c_str(), r.strike_label.c_str(), r.mode.c_str(),
                                         bd.time, model::to_string(bd.status), bd.x_star, 100.0 * bd.swap_rate);
                        std::printf("%-6s %-8s %-8s %-15s %9.4f %12.2f %12.2f %8g %12.2f %8.2f%%%s\n", st.name, r.side.c_str(), sk.label, r.mode.c_str(),
                                    100.0 * b.strike, 1e4 * r.price, 1e4 * r.max_european, r.argmax_time, 1e4 * r.premium, 100.0 * r.premium / r.max_european,
                                    r.n_floored ? "  (floored)" : "");
                    }
                }
            }
        }
        std::fclose(f_b);
        std::fclose(f_x);

        // StrikeMatched vs Atm: how much the smile at the Bermudan's strike moves the LGM price.
        std::printf("\nStrikeMatched minus Atm calibration (Bermudan price, bp of notional):\n");
        std::printf("%-6s %-8s %10s %10s %10s\n", "struct", "side", "atm-100", "atm", "atm+100");
        double max_abs_diff = 0.0, atm_diff_max = 0.0;
        for (const Structure& st : structures)
            for (const char* side : {"payer", "receiver"}) {
                std::printf("%-6s %-8s", st.name, side);
                for (const Strike& sk : strikes) {
                    double sm = 0.0, at = 0.0;
                    for (const Row& r : rows)
                        if (r.structure == st.name && r.side == side && r.strike_label == sk.label) (r.mode == "atm" ? at : sm) = r.price;
                    std::printf(" %10.2f", 1e4 * (sm - at));
                    max_abs_diff = std::max(max_abs_diff, std::abs(1e4 * (sm - at)));
                    if (sk.offset == 0.0) atm_diff_max = std::max(atm_diff_max, std::abs(1e4 * (sm - at)));
                }
                std::printf("\n");
            }
        std::printf("largest |StrikeMatched - Atm| %.2f bp of notional (at the money %.2f bp)\n", max_abs_diff, atm_diff_max);

        // Kappa scan: 10nc2 ATM payer.
        const double atm2 = trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward;
        const auto b2 = trade::make_bermudan_nc(10.0, 2.0, 1, atm2, true, 1.0);
        std::fprintf(f_k, "kappa,price_bp,max_european_bp,switch_premium_bp,premium_pct_of_max_european,argmax_european_time,zeta_last\n");
        std::printf("\nkappa scan, 10nc2 ATM payer (strike %.4f%%), StrikeMatched:\n", 100.0 * b2.strike);
        std::printf("%8s %12s %12s %12s %10s %12s\n", "kappa", "bermudan_bp", "max_euro_bp", "premium_bp", "premium_%", "zeta(9y)");
        for (const double k : {-0.02, 0.0, 0.01, 0.03, 0.05, 0.10}) {
            const auto cal = calib::calibrate_lgm(curve, cube, b2, k);
            const auto res = model::lgm_bermudan_price(cal.model, b2);
            std::fprintf(f_k, "%g,%.4f,%.4f,%.4f,%.4f,%g,%.6e\n", k, 1e4 * res.price, 1e4 * res.max_european, 1e4 * res.switch_premium,
                         100.0 * res.switch_premium / res.max_european, b2.exercise_times[res.argmax_european], cal.cells.back().zeta);
            std::printf("%8.3f %12.2f %12.2f %12.2f %9.2f%% %12.4e\n", k, 1e4 * res.price, 1e4 * res.max_european, 1e4 * res.switch_premium,
                        100.0 * res.switch_premium / res.max_european, cal.cells.back().zeta);
        }
        std::fclose(f_k);

        std::printf("\nwrote %s/{lgm_bermudans,lgm_kappa_scan,lgm_boundary}.csv\n", out_dir.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_lgm_demo: %s\n", e.what());
        return 1;
    }
}
