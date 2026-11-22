#pragma once
#include "rvx/vol/sabr.hpp"

#include <string>
#include <vector>

namespace rvx::calib {

enum class CalibrationStatus {
    Converged, // LM gradient test met: max_j |J_j' r| / (||J_j|| ||r||) <= gtol (or a zero-residual fit)
    Stalled,   // no further cost reduction although the gradient test fails
    MaxIter,   // iteration limit reached
};
[[nodiscard]] const char* to_string(CalibrationStatus s) noexcept;

enum class AlphaMode {
    Free,     // LM over (alpha, rho, nu)
    AtmExact, // LM over (rho, nu); alpha = sabr_atm_alpha from the ATM vol, so the ATM quote is matched exactly
};
[[nodiscard]] const char* to_string(AlphaMode m) noexcept;

// One smile: normal vols (absolute units, 0.01 = 100 bp) at increasing strikes for a given expiry / tenor.
struct SmileQuotes {
    double expiry{};   // years, > 0
    double tenor{};    // underlying swap tenor in years, >= 0 (carried to the result only)
    double forward{};  // forward swap rate F
    std::vector<double> strikes;      // strictly increasing, absolute rates
    std::vector<double> normal_vols;  // > 0, one per strike
    std::vector<double> weights;      // optional (empty -> 1): residual i is sqrt(w_i) (model - market) in bp
};

// Box for the calibrated parameters. Positive parameters v are mapped from an unconstrained theta by
//   ln v = ln lo + (ln hi - ln lo) * logistic(theta),   and   rho = rho_max * tanh(theta),
// so LM can never leave the box (nor reach alpha = 0, nu = 0 or |rho| = 1). alpha is mapped only in
// AlphaMode::Free (in AtmExact it is solved from the ATM vol and not bounded).
struct SabrBounds {
    double alpha_min{1e-8}, alpha_max{10.0};
    double nu_min{1e-4}, nu_max{5.0};
    double rho_max{0.999};
    void validate() const; // throws std::invalid_argument unless 0 < min < max (finite) and 0 < rho_max < 1
};

// A caller-supplied starting point (added to the built-in starts). Must lie strictly inside the bounds.
// alpha is only used in AlphaMode::Free; alpha <= 0 means "the ATM-matching alpha for this (rho, nu)".
struct SabrStart {
    double alpha{0.0};
    double rho{0.0};
    double nu{0.3};
};

struct SabrCalibrationOptions {
    double beta{0.0};   // fixed by the caller; 0 = normal SABR (desk convention); any value in [0, 1]
    double shift{0.0};  // fixed shift s >= 0
    AlphaMode alpha_mode{AlphaMode::AtmExact};
    SabrBounds bounds{};
    int max_iter{200};      // LM iterations per start
    double tol{1e-12};      // LM relative cost / step tolerance
    double gtol{1e-4};      // LM gradient (orthogonality) convergence test
    // Extra starts. The built-in set (always used, 4 starts) is
    //   (rho, nu) = (-0.3, nu_c), (0, 0.2), (0.3, 0.5), (rho_c, nu_c),
    // with (rho_c, nu_c) from a quadratic fit of the smile (sigma/sigma_atm = 1 + b u + c u^2 in
    // u = (K - F)/sigma_atm gives rho nu = 2 b, nu^2 = 6 (c + b^2)), clamped into the box; nu_c = 0.3 when
    // that estimate is not positive. The lowest final cost over all starts wins.
    std::vector<SabrStart> starts;
};

struct SabrStartOutcome {
    vol::SabrParams params;   // where this start ended
    double cost_bp2{};        // sum of squared weighted residuals in bp^2
    CalibrationStatus status{CalibrationStatus::MaxIter};
    int iterations{};
};

struct SabrCalibrationResult {
    vol::SabrParams params;           // best fit (beta and shift as supplied)
    double rmse_bp{};                 // sqrt(mean(err^2)) over the quotes, in bp (unweighted)
    double weighted_rmse_bp{};        // sqrt(sum w err^2 / sum w); equals rmse_bp without weights
    double max_abs_err_bp{};
    std::vector<double> model_vols_bp, market_vols_bp, errors_bp; // per strike, model - market in the last
    double atm_vol{};                 // the ATM normal vol used (quote at K = F, else interpolated); NaN in Free mode when F is outside the strikes
    double atm_error_bp{};            // model - atm_vol at K = F, in bp (NaN with atm_vol)
    int iterations{};                 // LM iterations of the best start
    int total_iterations{};           // summed over all starts
    CalibrationStatus status{CalibrationStatus::MaxIter}; // of the best start
    bool converged{};                 // status == Converged
    double gradient_measure{};        // LM gradient test value of the best start
    // Names ("alpha" (Free only), "rho", "nu") of parameters within 0.1% of the width of their (log-)box of a
    // bound. A fit with entries here is a boundary solution: the data want a value the box excludes.
    std::vector<std::string> at_bound;
    int best_start{};                 // index of the winning start (built-in starts first, then the caller's)
    int n_starts{};                   // starts tried
    std::vector<SabrStartOutcome> starts; // one entry per start tried
};

// Levenberg-Marquardt fit of (rho, nu) (AtmExact) or (alpha, rho, nu) (Free) to a smile of normal vols,
// residuals sqrt(w_i) (sigma_model(K_i) - sigma_mkt(K_i)) in bp, over the bounded parameter map of SabrBounds,
// using rvx::math::levenberg_marquardt. Multi-start, lowest cost kept; the result carries an honest status
// (Converged / Stalled / MaxIter) and the parameters sitting at a bound.
// ATM vol (AtmExact): the quote at K = F (within 1e-10), else the linear interpolation in strike between the
// neighbouring quotes.
// Throws std::invalid_argument naming the input for: non-finite or non-positive expiry, negative tenor,
// non-finite forward, size mismatches, fewer than 3 (AtmExact) / 4 (Free) strikes, non-increasing strikes,
// non-positive / non-finite vols, bad weights, beta outside [0, 1], negative shift, invalid bounds or starts,
// beta > 0 with F + shift <= 0 or K + shift <= 0, and (AtmExact) a forward outside the quoted strikes.
// Throws std::runtime_error if no start produces a finite fit.
[[nodiscard]] SabrCalibrationResult calibrate_sabr(const SmileQuotes& quotes, const SabrCalibrationOptions& options = {});

} // namespace rvx::calib
