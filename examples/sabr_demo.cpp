// Phase 1 demo: SABR calibration of the sample swaption smile grid and the SABR cube.
//
//   rvx_sabr_demo [out_dir]
//
// 1. Bootstraps the discount curve from market/sample_par_curve.csv and loads market/sample_swaption_smiles.csv
//    (6 expiries x 4 tenors x 9 strikes, normal vols in bp).
// 2. Calibrates every cell with beta = 0, AlphaMode::AtmExact (the ATM quote is matched exactly, LM fits rho and nu), the
//    forward of each cell coming from the curve (annual fixed leg).
// 3. Runs the butterfly-arbitrage density check on every calibrated smile (grid F +- 5 ATM standard deviations).
// 4. Builds the SABR cube from the calibrated cells and writes, into out_dir (default results/):
//      sabr_fit.csv           one row per cell: expiry, tenor, forward, alpha, rho, nu, rmse_bp, max_err_bp, status, at_bound,
//                             then atm_error_bp, min_density, n_negative_density (the density check of that smile);
//      sabr_smiles.csv        market vs model vol (bp) at every quoted strike;
//      sabr_smiles_dense.csv  the cube's model smile on a fine strike grid (-250 .. +250 bp), for python/plot_smiles.py.
// 5. Prints the fit summary and a few cube queries between the nodes.
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_cube.hpp"
#include "rvx/vol/sabr_density.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

using namespace rvx;

namespace {

std::string join(const std::vector<std::string>& v) {
    if (v.empty()) return "none";
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ";" : "") + v[i];
    return s;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string out_dir = argc > 1 ? argv[1] : RVX_RESULTS_DIR;
        std::filesystem::create_directories(out_dir);

        const auto pq = market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv");
        const auto curve = curve::bootstrap_par_curve(pq.tenors, pq.par_yields);
        const auto smiles =
            market::group_swaption_smiles(market::load_swaption_smiles_csv(RVX_MARKET_DIR "/sample_swaption_smiles.csv"));

        calib::SabrCalibrationOptions opt; // beta = 0, AtmExact, default bounds
        std::FILE* fit = std::fopen((out_dir + "/sabr_fit.csv").c_str(), "w");
        std::FILE* sm = std::fopen((out_dir + "/sabr_smiles.csv").c_str(), "w");
        if (!fit || !sm) throw std::runtime_error("cannot write into " + out_dir);
        std::fprintf(fit, "expiry,tenor,forward,alpha,rho,nu,rmse_bp,max_err_bp,status,at_bound,atm_error_bp,min_density,n_negative_density\n");
        std::fprintf(sm, "expiry,tenor,forward,strike_offset_bp,strike,market_vol_bp,model_vol_bp,error_bp\n");

        std::vector<vol::SabrCubeCell> cells;
        double rmse_min = 1e9, rmse_max = 0.0, err_max = 0.0, atm_err_max = 0.0;
        int n_conv = 0, n_bound = 0, n_neg = 0;
        double worst_density = 1e300;
        std::string worst_cell;
        std::printf("%6s %6s %9s %9s %7s %7s %9s %9s %-9s %-8s %12s %5s\n", "expiry", "tenor", "forward", "alpha_bp", "rho", "nu",
                    "rmse_bp", "max_err", "status", "at_bound", "min_density", "neg");
        for (const auto& s : smiles) {
            calib::SmileQuotes q;
            q.expiry = s.expiry;
            q.tenor = s.tenor;
            q.forward = vol::swap_forward_annuity(curve, s.expiry, s.tenor).forward;
            for (std::size_t i = 0; i < s.strike_offset_bp.size(); ++i) {
                q.strikes.push_back(q.forward + 1e-4 * s.strike_offset_bp[i]);
                q.normal_vols.push_back(1e-4 * s.normal_vol_bp[i]);
            }
            const auto r = calib::calibrate_sabr(q, opt);

            // density check on F +- 5 ATM standard deviations
            const double atm = vol::sabr_normal_vol(q.forward, q.forward, q.expiry, r.params);
            const double half = 5.0 * atm * std::sqrt(q.expiry);
            const auto d = vol::density_check(q.forward, q.expiry, r.params, q.forward - half, q.forward + half, 2001);

            std::fprintf(fit, "%g,%g,%.8f,%.8f,%.6f,%.6f,%.6f,%.6f,%s,%s,%.3e,%.6g,%d\n", s.expiry, s.tenor, q.forward, r.params.alpha,
                         r.params.rho, r.params.nu, r.rmse_bp, r.max_abs_err_bp, calib::to_string(r.status), join(r.at_bound).c_str(),
                         r.atm_error_bp, d.min_density, d.n_negative);
            for (std::size_t i = 0; i < q.strikes.size(); ++i)
                std::fprintf(sm, "%g,%g,%.8f,%g,%.8f,%.6f,%.6f,%.6f\n", s.expiry, s.tenor, q.forward, s.strike_offset_bp[i], q.strikes[i],
                             r.market_vols_bp[i], r.model_vols_bp[i], r.errors_bp[i]);
            std::printf("%6g %6g %8.4f%% %9.3f %7.3f %7.3f %9.4f %9.4f %-9s %-8s %12.4g %5d\n", s.expiry, s.tenor, 100.0 * q.forward,
                        1e4 * r.params.alpha, r.params.rho, r.params.nu, r.rmse_bp, r.max_abs_err_bp, calib::to_string(r.status),
                        join(r.at_bound).c_str(), d.min_density, d.n_negative);

            rmse_min = std::min(rmse_min, r.rmse_bp);
            rmse_max = std::max(rmse_max, r.rmse_bp);
            err_max = std::max(err_max, r.max_abs_err_bp);
            atm_err_max = std::max(atm_err_max, std::abs(r.atm_error_bp));
            n_conv += r.status == calib::CalibrationStatus::Converged;
            n_bound += !r.at_bound.empty();
            if (d.n_negative > 0) ++n_neg;
            if (d.min_density < worst_density) {
                worst_density = d.min_density;
                char label[48];
                std::snprintf(label, sizeof label, "%gy x %gy", s.expiry, s.tenor);
                worst_cell = label;
            }
            cells.push_back({s.expiry, s.tenor, r.params, q.forward, r.status});
        }
        std::fclose(fit);
        std::fclose(sm);

        std::printf("\nfit summary: %zu cells, %d Converged, %d with a parameter at a bound\n", smiles.size(), n_conv, n_bound);
        std::printf("  RMSE %.4f .. %.4f bp, worst single-strike error %.4f bp, worst ATM error %.2e bp\n", rmse_min, rmse_max, err_max,
                    atm_err_max);
        std::printf("  density check (F +- 5 ATM std devs, 2001 points): %d of %zu smiles have negative density; lowest min density %.4g (%s)\n",
                    n_neg, smiles.size(), worst_density, worst_cell.c_str());

        // The cube: dense smiles on the nodes, plus a few queries between them.
        const vol::SabrCube cube(curve, cells);
        std::FILE* dense = std::fopen((out_dir + "/sabr_smiles_dense.csv").c_str(), "w");
        if (!dense) throw std::runtime_error("cannot write into " + out_dir);
        std::fprintf(dense, "expiry,tenor,forward,strike_offset_bp,model_vol_bp\n");
        for (const auto& c : cells)
            for (int off = -250; off <= 250; off += 5)
                std::fprintf(dense, "%g,%g,%.8f,%d,%.6f\n", c.expiry, c.tenor, c.forward, off,
                             1e4 * cube.normal_vol(c.expiry, c.tenor, c.forward + 1e-4 * off));
        std::fclose(dense);

        std::printf("\ncube queries (normal vol, bp):\n");
        for (auto [T, ten] : {std::pair{0.75, 1.5}, std::pair{3.0, 7.0}, std::pair{7.5, 3.5}, std::pair{30.0, 15.0}}) {
            const double F = cube.forward(T, ten);
            std::printf("  %5.2fy x %5.2fy  F %.4f%%  ATM %.2f | -100bp %.2f  +100bp %.2f\n", T, ten, 100.0 * F, 1e4 * cube.atm_vol(T, ten),
                        1e4 * cube.normal_vol(T, ten, F - 0.01), 1e4 * cube.normal_vol(T, ten, F + 0.01));
        }
        std::printf("\nwrote %s/{sabr_fit,sabr_smiles,sabr_smiles_dense}.csv\n", out_dir.c_str());
        return n_conv == static_cast<int>(smiles.size()) && rmse_max < 0.5 ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_sabr_demo: %s\n", e.what());
        return 1;
    }
}
