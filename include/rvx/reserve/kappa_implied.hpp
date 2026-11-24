#pragma once
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace rvx::reserve {

// Market-implied mean reversion of the 1-factor LGM for one Bermudan.
//
// The co-terminal strip does not identify kappa: for every kappa the strip is repriced exactly (zeta absorbs it, Phase 2). kappa shows in the swaptions OUTSIDE the
// strip. For a Bermudan this module calibrates the LGM to its co-terminal strip at every kappa of a fine grid, prices a SECONDARY SET of Europeans with the
// calibrated model, and minimises the root mean square difference of the model's Bachelier implied vol against the cube's vol (bp):
//     RMSE(kappa)^2 = mean over the secondary set of (model vol - cube vol)^2.
// The secondary set is inside the strip's expiry range: for every exercise time t_k of the Bermudan and every tenor in `secondary_tenors` (default the cube's 1y and 2y
// columns) the European (t_k, tenor) at the forward (plus `strike_offsets_bp`); an instrument whose swap ends where the Bermudan ends (the strip's own co-terminal swaption
// when the strike is at the forward) is left out, as its tenor is not an "other" one. Targets are cube.normal_vol at that expiry / tenor / strike (bilinear in the
// cube grid for expiries between the nodes).
//
// The fine grid (kappa_min .. kappa_max in steps of kappa_step) is scanned first; the best grid point is refined by golden-section search on the bracket of its two
// neighbours (a grid edge is a half bracket). kappa* is the best of grid and refinement. The admissible band is the connected set around kappa* where
//     RMSE(kappa) <= RMSE(kappa*) + delta,
// its ends found by bisection on the exact RMSE between the last grid point inside and the first one outside (or infeasible); a band that reaches the grid edge without
// leaving is `open` on that side (the secondary set does not bound kappa there). With delta = 0 the band shrinks to the point kappa*.
//
// Strip calibration of the fit. The default is the Atm calibration (every strip instrument at its own forward): the secondary set sits at the forward, so a fit that calibrates the strip
// at the trade's strike (StrikeMatched) lets kappa* absorb the smile of an off-ATM trade (10nc2 payer at -300 .. +500 bp: kappa* from -0.05, the grid edge, to +0.049, while the Atm
// mode gives the same 0.0357 at every strike). kappa* is therefore a property of the market, not of the strike; StrikeMatched stays selectable. The desk model itself is still the
// StrikeMatched LGM at the trade's strike with this kappa*. A fit whose kappa* sits on the grid edge or whose band is open on a side is flagged in the trade valuation and every
// output, never silently (see TradeValuation::kappa_flags).
//
// The same secondary RMSE is the admissibility metric of every model variant (reserve rule, see divergence.hpp): secondary_rmse_bp(model, secondary) below.
struct KappaImpliedOptions {
    double kappa_min{-0.05};
    double kappa_max{0.20};
    double kappa_step{0.005};
    double delta_bp{0.5};                         // band half-height above the minimum RMSE (bp of normal vol), >= 0
    std::vector<double> secondary_tenors{1.0, 2.0};
    std::vector<double> strike_offsets_bp{0.0};   // secondary strikes = forward + offset (bp)
    calib::LgmCalibMode mode{calib::LgmCalibMode::Atm}; // the strip calibration of the fit: Atm = market kappa independent of the trade strike; StrikeMatched = at the Bermudan's strike
    double refine_tol{1e-8};                      // golden-section tolerance on kappa
    // Throws std::invalid_argument naming the field.
    void validate() const;
};

// One member of the secondary set.
struct SecondaryInstrument {
    trade::EuropeanSwaption swaption;
    double target_vol{};  // cube normal vol (absolute units)
    double tenor{};
};

struct KappaPoint {
    double kappa{};
    double rmse_bp{};     // NaN when the point is infeasible (the strip calibration threw or a model vol is outside the no-arbitrage range)
    bool ok{false};
    std::string note;     // why a point is infeasible
};

struct KappaImplied {
    std::vector<KappaPoint> curve;      // the fine grid
    double kappa_star{};
    double rmse_star_bp{};
    double band_lo{}, band_hi{};        // admissible band at delta_bp
    bool open_low{false}, open_high{false}; // the band reaches kappa_min / kappa_max without leaving it
    bool at_grid_edge{false};           // kappa* is on the grid edge (the minimum is not inside the scanned range)
    double delta_bp{};
    double rmse_range_bp{};             // max - min of the feasible RMSE curve (small: kappa is not identified)
    std::size_t n_instruments{};        // size of the secondary set
    // False when the band reaches both grid ends: the secondary set does not bound kappa at the chosen delta.
    [[nodiscard]] bool identified() const noexcept { return !(open_low && open_high); }
};

// The secondary set of a Bermudan (std::invalid_argument naming the input when it is empty or an input is invalid).
[[nodiscard]] std::vector<SecondaryInstrument> make_secondary_set(const curve::DiscountCurve& curve, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan,
                                                                  const KappaImpliedOptions& options = {});

// RMSE (bp of normal vol) of the secondary set under a given, already calibrated model: sqrt(mean (model vol - cube vol)^2), the model's Bachelier implied vols (LGM: closed form
// swaption; Cheyette: the approximate swaption formula of model/cheyette_swaption.hpp, out-of-the-money side per instrument). NaN when a model vol is outside the no-arbitrage range.
// std::invalid_argument for an empty set.
[[nodiscard]] double secondary_rmse_bp(const model::LgmModel& model, const std::vector<SecondaryInstrument>& secondary);
[[nodiscard]] double secondary_rmse_bp(const model::CheyetteModel& model, const std::vector<SecondaryInstrument>& secondary);

// RMSE (bp) of the secondary set at one kappa: LGM calibrated to the Bermudan's strip (mode), secondary Europeans priced and inverted to normal vols. Throws
// (std::invalid_argument / std::runtime_error) when the calibration fails or a model vol is NaN; fit_kappa_implied catches these per point.
[[nodiscard]] double kappa_rmse_bp(const curve::DiscountCurve& curve, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan,
                                   const std::vector<SecondaryInstrument>& secondary, double kappa, calib::LgmCalibMode mode = calib::LgmCalibMode::Atm);

// The fit described above. Throws std::invalid_argument for a Bermudan with a single exercise (kappa does not enter its price: nothing to identify), for an empty secondary
// set or invalid options, std::runtime_error when no kappa of the grid is feasible.
[[nodiscard]] KappaImplied fit_kappa_implied(const curve::DiscountCurve& curve, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan,
                                             const KappaImpliedOptions& options = {});

} // namespace rvx::reserve
