#pragma once
#include "rvx/curve/discount_curve.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace rvx::calib {

// Calibration of the 2-factor Cheyette model (model/cheyette.hpp) to a co-terminal strip of European swaptions with the approximate
// swaption formula of model/cheyette_swaption.hpp. Fixed inputs (desk assumptions, varied in Phase 6): kappa1, kappa2, rho, c, phi_min.
// Calibrated: lambda piecewise constant on the strip expiries (knots = expiries, lambda_k on (t_{k-1}, t_k]) and the scalar skew b.
//
//   Inner (given b): sequential bootstrap, k = 1..m: lambda_k is the root of  price_approx(ATM_k; lambda_1..lambda_k) = Bachelier(ATM_k,
//     target vol_k), the earlier lambdas fixed. The approximate price increases with lambda_k except for large positive b * lambda^2 * T (the centring level 1 + b mu falls with lambda^2; first non-monotone lambda ~145 bp at b = 40, 20y expiry), so the root is unique in practice: a Newton-like first
//     step from the previous lambda (variance is affine in lambda_k^2), a secant bracketing step, then Brent's root finder to 1e-12 relative
//     price. If even lambda_k = lambda_min is above the target (the earlier segments already carry too much variance) or lambda_max is below
//     it, the expiry is flagged NoRoot and keeps that boundary lambda (the closest the approximation gets).
//   Outer: objective(b) = sum over the strip and the strike offsets (default -200, -100, +100, +200 bp from the ATM strike) of
//     (approx vol - target vol)^2 in bp^2, plus the squared ATM error in bp (zero when every expiry is Exact, it only matters for NoRoot
//     expiries so that the optimiser cannot hide a failed bootstrap). The objective is minimised over b in [b_min, b_max] by a coarse scan
//     (`scan_points` equally spaced values, the best one and its neighbours bracket the minimum) followed by Brent's minimiser on that
//     bracket. Mode FixedSkew skips the outer loop and bootstraps at `fixed_b`.
//   Out-of-the-money side: the approximate vol at a strike below the forward is taken from the receiver price (above: payer), so every
//     implied vol is inverted from the time value.
//
// Status (honest, as in the other calibrators): Converged = every expiry Exact and (Full mode) the outer Brent met b_tol; Stalled = at least
// one expiry NoRoot at the returned b; MaxIter = the outer Brent hit max_iter. at_bound = the returned b is within 1e-6 of b_min / b_max.
enum class CheyetteCalibMode { Full, FixedSkew };

enum class CheyetteCellStatus {
    Exact,  // the ATM target is repriced (relative price error < 1e-10, in practice <= 1e-12)
    NoRoot  // no lambda_k in [lambda_min, lambda_max] reaches the target; lambda_k is the boundary closest to it
};
[[nodiscard]] const char* to_string(CheyetteCellStatus s) noexcept;

enum class CheyetteCalibStatus { Converged, Stalled, MaxIter };
[[nodiscard]] const char* to_string(CheyetteCalibStatus s) noexcept;

struct CheyetteCalibOptions {
    // fixed inputs
    double kappa1{0.03};
    double kappa2{0.60};
    double rho{-0.6};
    double c{0.8};
    double phi_min{0.05};

    CheyetteCalibMode mode{CheyetteCalibMode::Full};
    double fixed_b{0.0};                                        // FixedSkew: the b used (0 = Gaussian 2-factor)
    double b_min{-20.0}, b_max{40.0};                           // Full: bounds of the outer search (b_min < b_max)
    std::vector<double> offsets_bp{-200.0, -100.0, 100.0, 200.0}; // strike offsets from the ATM strike (bp), not empty, finite
    int scan_points{11};                                        // coarse scan of the outer loop (>= 3 values, including both bounds)
    int max_iter{100};                                          // iterations of the outer Brent minimiser
    double b_tol{1e-9};                                         // Brent tolerance on b: 1e-9 |b| + b_tol
    double lambda_min{1e-8}, lambda_max{0.1};                   // bracket of every lambda_k (absolute rate units)
    double price_rel_tol{1e-12};                                // inner root tolerance on price_approx / price_target - 1
    model::CheyetteApproxOptions approx{};
};

// One calibration instrument (one expiry of the strip). Volatilities are normal vols in absolute units, errors in bp (model - target).
struct CheyetteCalibCell {
    double expiry{};
    double tenor{};
    double forward{};      // forward swap rate of the leg (curve, the leg's own frequency) = the ATM strike
    double annuity{};
    double lambda{};       // lambda_k of the calibrated model
    double target_vol{};   // ATM target
    double model_vol{};    // approximate-formula ATM implied vol
    double atm_error_bp{};
    double atm_price_error{}; // relative: price_model / price_target - 1
    std::vector<double> strikes;      // forward + offset, one per offset
    std::vector<double> target_vols;  // targets at the offsets
    std::vector<double> model_vols;   // approximate-formula implied vols at the offsets (NaN if the price is outside the no-arbitrage range)
    std::vector<double> errors_bp;    // model - target at the offsets
    CheyetteCellStatus status{CheyetteCellStatus::Exact};
};

struct CheyetteCalibrationResult {
    model::CheyetteModel model;            // the calibrated model (params(): kappa, rho, c, b, phi_min, knots = expiries, lambdas)
    std::vector<CheyetteCalibCell> cells;
    std::vector<double> offsets_bp;        // the strike offsets of the cells' per-offset vectors
    double b{};
    double objective{};                    // minimised objective: sum of squared offset errors + squared ATM errors (bp^2)
    double rmse_bp{};                      // sqrt(mean over cells x offsets of errors_bp^2), NaN if any model vol is NaN
    double max_atm_error_bp{};             // largest |atm_error_bp| (0 to rounding when every cell is Exact)
    bool at_bound{};                       // Full mode: b within 1e-6 of b_min or b_max
    CheyetteCalibStatus status{CheyetteCalibStatus::Converged};
    int outer_iterations{};                // Brent iterations of the outer loop (0 in FixedSkew mode)
    std::size_t n_objective_evaluations{}; // bootstraps of the whole strip (scan + Brent + the final one)
    std::size_t n_swaption_evaluations{};  // CheyetteSwaptionApprox constructions
    std::vector<std::size_t> violations;   // indices of the NoRoot cells
    [[nodiscard]] bool all_exact() const noexcept { return violations.empty(); }
};

// Strip of European swaptions with strictly increasing expiries > 0 (std::invalid_argument otherwise); knots = expiries, the strip's
// strikes / sides / notionals are ignored (the ATM strike of every instrument is its leg's curve forward). `atm_vols` (> 0) are the ATM
// targets, `offset_vols[k][j]` (n_cells x n_offsets, > 0) the targets at forward_k + offsets_bp[j] (absolute normal vol units).
[[nodiscard]] CheyetteCalibrationResult calibrate_cheyette_to_vols(const curve::DiscountCurve& curve,
                                                                   std::span<const trade::EuropeanSwaption> strip,
                                                                   std::span<const double> atm_vols,
                                                                   const std::vector<std::vector<double>>& offset_vols,
                                                                   const CheyetteCalibOptions& options = {});

// Same with the targets read from the SABR cube: cube.normal_vol(expiry_k, end_k - expiry_k, forward_k + offset). `curve` is the curve the
// model is fitted to (the cube's own curve only enters through the smile it returns, as in calibrate_lgm_strip).
[[nodiscard]] CheyetteCalibrationResult calibrate_cheyette_strip(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                                                 std::span<const trade::EuropeanSwaption> strip,
                                                                 const CheyetteCalibOptions& options = {});

// The co-terminal strip of a Bermudan (exercise k <-> European k), calibrated with calibrate_cheyette_strip.
[[nodiscard]] CheyetteCalibrationResult calibrate_cheyette(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                                           const trade::BermudanSwaption& bermudan,
                                                           const CheyetteCalibOptions& options = {});

} // namespace rvx::calib
