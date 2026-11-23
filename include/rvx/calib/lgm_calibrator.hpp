#pragma once
#include "rvx/curve/discount_curve.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace rvx::calib {

// Which co-terminal strip the LGM is bootstrapped to.
//   StrikeMatched (default): the strip's own strikes, vol = cube.normal_vol(expiry, end - expiry, strike): the model sees the
//                            smile at the strike of the Bermudan (this is what makes LGM prices respond to the skew);
//   Atm:                     strike_k = the forward swap rate of the co-terminal swap k (same expiries / swaps), vol = the
//                            cube's ATM vol of that cell.
enum class LgmCalibMode { StrikeMatched, Atm };

enum class LgmCalibStatus {
    Exact,   // the European target is repriced (relative price error < 1e-10, in practice ~1e-14)
    Floored  // the target needs zeta_k < zeta_{k-1} (negative forward variance): zeta_k = zeta_{k-1}, price_error != 0
};
[[nodiscard]] const char* to_string(LgmCalibStatus s) noexcept;

// One calibration instrument (one exercise / expiry of the strip). Prices are per unit notional.
struct LgmCalibCell {
    double expiry{};
    double tenor{};        // end - expiry
    double strike{};       // the strike actually matched (the forward in Atm mode)
    double forward{};      // forward swap rate of the leg (curve, the leg's own frequency)
    double annuity{};
    double target_vol{};   // normal vol (absolute units) of the target
    double model_vol{};    // Bachelier implied vol of the calibrated model's price (NaN if outside the no-arbitrage range)
    double target_price{};
    double model_price{};
    double price_error{};  // model_price - target_price
    double zeta{};         // zeta(expiry) of the calibrated model
    double alpha{};        // implied local vol sqrt((zeta_k - zeta_{k-1}) / (t_k - t_{k-1})), t_0 = 0
    LgmCalibStatus status{LgmCalibStatus::Exact};
};

struct LgmCalibrationResult {
    model::LgmModel model;
    std::vector<LgmCalibCell> cells;
    std::vector<std::size_t> violations; // indices of the Floored cells
    [[nodiscard]] bool all_exact() const noexcept { return violations.empty(); }
};

// Bootstrap of zeta to a strip of European swaptions with strictly increasing expiries (std::invalid_argument otherwise):
// knots = expiries; for k = 1..m solve model_price(zeta_k) = target_k (the European price depends on zeta only through
// zeta(t_k) and increases with it; bracket + Brent, 1e-14 relative in price). A target that needs zeta_k < zeta_{k-1}
// (price already above target) gives zeta_k = zeta_{k-1}, status Floored and the price error is reported. A target above the
// largest price the model can reach throws std::invalid_argument. Strikes must be >= 0. The strip's `notional` is ignored.
// `normal_vols` (absolute units, >= 0) are the targets; the target price is the Bachelier price with the leg's curve forward
// and annuity.
[[nodiscard]] LgmCalibrationResult calibrate_lgm_to_vols(const curve::DiscountCurve& curve,
                                                         std::span<const trade::EuropeanSwaption> strip,
                                                         std::span<const double> normal_vols, double kappa);

// Same with the targets read from the SABR cube: vol_k = cube.normal_vol(expiry_k, end_k - expiry_k, strike_k) (strike_k = the
// strip's strike in StrikeMatched mode, the leg's forward in Atm mode). The cube's own curve only enters through the SABR
// smile it returns (its forward / annuity are those of the annual-fixed-leg swap); `curve` is the curve the LGM is fitted to.
[[nodiscard]] LgmCalibrationResult calibrate_lgm_strip(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                                       std::span<const trade::EuropeanSwaption> strip, double kappa,
                                                       LgmCalibMode mode = LgmCalibMode::StrikeMatched);

// The co-terminal strip of a Bermudan (exercise k <-> European k), calibrated with calibrate_lgm_strip.
[[nodiscard]] LgmCalibrationResult calibrate_lgm(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                                 const trade::BermudanSwaption& bermudan, double kappa,
                                                 LgmCalibMode mode = LgmCalibMode::StrikeMatched);

} // namespace rvx::calib
