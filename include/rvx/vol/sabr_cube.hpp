#pragma once
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/vol/sabr.hpp"

#include <cstddef>
#include <vector>

namespace rvx::vol {

// Forward swap rate and annuity of the swap that starts at `expiry` and runs for `tenor` years, from a single curve
// (PLAN conventions): fixed leg paying `fixed_freq` times a year on expiry + i / fixed_freq (the last period is
// shortened to end at expiry + tenor when the tenor is not a multiple of the period), accrual = period length,
//   A = sum tau_i P(0, t_i),  S = (P(0, expiry) - P(0, expiry + tenor)) / A.
// Throws std::invalid_argument for expiry < 0, tenor <= 0 or fixed_freq < 1.
struct SwapForwardAnnuity {
    double forward{};
    double annuity{};
};
[[nodiscard]] SwapForwardAnnuity swap_forward_annuity(const curve::DiscountCurve& curve, double expiry, double tenor,
                                                      int fixed_freq = 1);

// One calibrated expiry x tenor cell. `forward` is the forward swap rate the cell was calibrated at (it should
// come from the same curve the cube is built on).
struct SabrCubeCell {
    double expiry{};
    double tenor{};
    SabrParams params;
    double forward{};
    calib::CalibrationStatus status{calib::CalibrationStatus::Converged};
};

// SABR cube over a full rectangular expiry x tenor grid (every (expiry, tenor) pair present exactly once, all cells
// sharing beta and shift; a missing cell is an error, gap filling is a later phase).
//
// Interpolation choice (documented here, used by normal_vol / params / atm_vol): for a query (T, tenor)
//   1. the forward F(T, tenor) and annuity come from the curve with the annual (fixed_freq) fixed leg;
//   2. the ATM normal vol of each cell, sigma_atm = sigma_N(F_cell, F_cell, T_cell; cell params), the correlation rho and the
//      vol-of-vol nu are interpolated BILINEARLY in (expiry, tenor) with flat extrapolation outside the grid (weights
//      clamped to the edge cells); alpha is NOT interpolated: it is re-solved from the interpolated ATM vol with
//      sabr_atm_alpha(F, T, sigma_atm, beta, rho, nu, shift), so ATM vols interpolate exactly linearly and the ATM
//      quote is reproduced at every query;
//   3. the SABR normal-vol formula is evaluated with the query's own T (not the clamped one) and the query's forward.
// At a grid node the interpolation weights are 0 / 1, so the cube returns the cell's calibrated smile (alpha is
// recovered from the cell's ATM vol, a round trip good to ~1e-15 relative).
// Queries throw std::invalid_argument for T <= 0 or tenor <= 0; they propagate the std::invalid_argument of
// sabr_atm_alpha when no positive alpha exists for the interpolated ATM vol (extreme rho, nu, T).
class SabrCube {
public:
    SabrCube(curve::DiscountCurve curve, std::vector<SabrCubeCell> cells, int fixed_freq = 1);

    // Normal vol (absolute units) at (expiry, tenor, strike).
    [[nodiscard]] double normal_vol(double expiry, double tenor, double strike) const;
    // Interpolated SABR parameters at (expiry, tenor) (alpha re-solved at the curve forward).
    [[nodiscard]] SabrParams params(double expiry, double tenor) const;
    // Interpolated ATM normal vol at (expiry, tenor) (bilinear in the node ATM vols).
    [[nodiscard]] double atm_vol(double expiry, double tenor) const;
    [[nodiscard]] double forward(double expiry, double tenor) const;
    [[nodiscard]] double annuity(double expiry, double tenor) const;

    // Cell access: i indexes expiries(), j indexes tenors() (both ascending).
    [[nodiscard]] const SabrCubeCell& cell(std::size_t i, std::size_t j) const;
    [[nodiscard]] double cell_atm_vol(std::size_t i, std::size_t j) const;
    [[nodiscard]] const std::vector<double>& expiries() const noexcept { return expiries_; }
    [[nodiscard]] const std::vector<double>& tenors() const noexcept { return tenors_; }
    [[nodiscard]] const curve::DiscountCurve& curve() const noexcept { return curve_; }
    [[nodiscard]] int fixed_freq() const noexcept { return fixed_freq_; }
    [[nodiscard]] double beta() const noexcept { return beta_; }
    [[nodiscard]] double shift() const noexcept { return shift_; }

    // New cubes with one cell changed (the original is untouched; the cell's forward is kept):
    //   (a) ATM normal vol + h (absolute units), alpha re-solved, rho and nu kept;
    //   (b) rho + h, alpha re-solved so that the cell's ATM vol is kept;
    //   (c) nu + h, alpha re-solved so that the cell's ATM vol is kept.
    // Throw std::invalid_argument for an index out of range, a bump that leaves the parameter domain (|rho| < 1,
    // nu >= 0, ATM vol > 0) or when sabr_atm_alpha finds no root.
    [[nodiscard]] SabrCube bumped_atm_vol(std::size_t i, std::size_t j, double h) const;
    [[nodiscard]] SabrCube bumped_rho(std::size_t i, std::size_t j, double h) const;
    [[nodiscard]] SabrCube bumped_nu(std::size_t i, std::size_t j, double h) const;

private:
    curve::DiscountCurve curve_;
    int fixed_freq_{1};
    double beta_{}, shift_{};
    std::vector<double> expiries_, tenors_;
    std::vector<SabrCubeCell> cells_; // row-major: cells_[i * tenors_.size() + j]
    std::vector<double> atm_, rho_, nu_; // cell ATM normal vols, correlations and vol-of-vols, same layout

    struct Weights {
        std::size_t i0, i1, j0, j1;
        double wi, wj; // weight of i1 / j1
    };
    [[nodiscard]] Weights locate(double expiry, double tenor) const;
    [[nodiscard]] double blend(const Weights& w, const std::vector<double>& node_values) const;
    [[nodiscard]] SabrParams params_at(double expiry, double tenor, double forward) const;
    [[nodiscard]] SabrCube with_cell(std::size_t i, std::size_t j, const SabrParams& p) const;
};

} // namespace rvx::vol
