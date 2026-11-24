#pragma once
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace rvx::risk {

// What happens to the smile when the curve moves (the forward swap rate of every cube cell moves with it).
//   StickyAtm (default): every cell keeps its ATM normal vol, rho and nu; alpha is re-solved at the new forward (sabr_atm_alpha), i.e. the smile
//                        moves with the forward and the ATM vol stays put. The existing SabrCube already evaluates itself this way on a new curve.
//   SabrBackbone:        every cell keeps (alpha, beta, rho, nu); the ATM vol moves along the SABR backbone, sigma_ATM(F) = sabr_normal_vol(F, F, T) at
//                        the old alpha (for beta = 0 the ATM vol does not depend on F, so this equals StickyAtm exactly).
//   StickyStrike:        the normal vol at each ABSOLUTE strike is kept: every cell is refitted (AtmExact SABR, beta and shift of the base cube) to the
//                        base cube's vols at the base absolute strikes F_old + offsets, evaluated around the new forward. The ATM anchor of the
//                        AtmExact fit is the base cube's vol at the NEW forward (an extra quote at K = F_new): interpolating the ATM vol linearly
//                        between the quoted strikes would put an error of ~ curvature x 25 bp x 1 bp in it, as large as the skew effect a 1 bp bump
//                        is meant to measure.
enum class SmileDynamics { StickyAtm, SabrBackbone, StickyStrike };
[[nodiscard]] const char* to_string(SmileDynamics d) noexcept;

struct RebaseOptions {
    // StickyStrike: strikes (offsets from the base forward, bp) at which the base cube's vols are kept (the Phase 1 fixture offsets).
    std::vector<double> strike_offsets_bp{-200.0, -100.0, -50.0, -25.0, 0.0, 25.0, 50.0, 100.0, 200.0};
    // StickyStrike: options of the refit; beta and shift are overwritten with the cube's, alpha_mode is forced to AtmExact.
    calib::SabrCalibrationOptions sabr{};
};

// Outcome of the StickyStrike refit of one cell (empty report for the other dynamics).
struct CellRebase {
    double expiry{}, tenor{};
    bool failed{false};     // the refit threw: the cell then keeps its StickyAtm values (message says why)
    calib::CalibrationStatus status{calib::CalibrationStatus::Converged};
    double rmse_bp{};       // RMSE of the refit against the kept vols (including the ATM anchor), bp
    double max_abs_err_bp{};
    std::string message;
};

struct RebaseReport {
    std::vector<CellRebase> cells;
    [[nodiscard]] std::size_t n_failed() const noexcept;
    [[nodiscard]] std::size_t n_not_converged() const noexcept; // refitted cells whose LM status is not Converged
    [[nodiscard]] double rmse_bp() const noexcept;               // root mean square of the cells' RMSEs (failed cells excluded), 0 when empty
    [[nodiscard]] double max_abs_err_bp() const noexcept;
    [[nodiscard]] bool ok() const noexcept { return n_failed() == 0 && n_not_converged() == 0; }
};

// Cube on `new_curve` under the given dynamics, from a base cube (the base cube is untouched; its cell forwards are those of ITS curve). Every
// returned cell carries the forward of the new curve (annual or the cube's fixed_freq leg), so the result can be bumped further. For StickyStrike
// `report` (optional) receives one entry per cell. Throws std::invalid_argument when a cell cannot be rebased (e.g. no positive alpha at the new forward).
[[nodiscard]] vol::SabrCube rebase_cube(const vol::SabrCube& base, const curve::DiscountCurve& new_curve, SmileDynamics dynamics,
                                        const RebaseOptions& options = {}, RebaseReport* report = nullptr);

// coupon_freq is the par-curve bootstrap coupon frequency (as bootstrap_par_curve). The frequency of a market normally travels with its quotes
// (market::ParCurveQuotes::coupon_freq, read from the par curve CSV); this field is the older way to set it. Both default to 2: a non-default one
// wins, and two different non-default ones are a contradiction (std::invalid_argument). After construction par().coupon_freq and
// options().coupon_freq both hold the frequency in use, which every (re-)bootstrap, bumped scenarios included, applies.
struct MarketStateOptions {
    int coupon_freq{2};
    RebaseOptions rebase{};
};

// One market scenario: par curve quotes, the discount curve bootstrapped from them (single curve), the SABR cube built on that curve and the smile
// dynamics used when the curve is bumped. Value type; every bump returns a new state and leaves this one untouched.
//
// Curve scenarios re-bootstrap the par curve and rebase the cube on the new curve according to dynamics(). Vol scenarios change the cube only (the
// curve stays): cell ATM vol (alpha re-solved, rho and nu kept), cell rho / nu (alpha re-solved so that the cell's ATM vol is kept), and the
// "all cells" versions (parallel bumps). Bump sizes may be any finite number (negative for the downside of a central difference); a bump that leaves
// the parameter domain throws std::invalid_argument naming it.
class MarketState {
public:
    // `cells` are the calibrated cube cells on the forwards of the curve bootstrapped from `par`. Throws std::invalid_argument naming the input.
    MarketState(market::ParCurveQuotes par, std::vector<vol::SabrCubeCell> cells, SmileDynamics dynamics = SmileDynamics::StickyAtm,
                int fixed_freq = 1, MarketStateOptions options = {});

    [[nodiscard]] const market::ParCurveQuotes& par() const noexcept { return par_; }
    [[nodiscard]] const vol::SabrCube& cube() const noexcept { return cube_; }
    [[nodiscard]] const curve::DiscountCurve& curve() const noexcept { return cube_.curve(); }
    [[nodiscard]] SmileDynamics dynamics() const noexcept { return dynamics_; }
    [[nodiscard]] const MarketStateOptions& options() const noexcept { return options_; }
    [[nodiscard]] std::size_t n_pillars() const noexcept { return par_.tenors.size(); }
    // The StickyStrike refit that produced this state's cube (empty unless this state came from a curve bump with that dynamics).
    [[nodiscard]] const RebaseReport& rebase_report() const noexcept { return report_; }

    // The same market with another dynamics for later curve bumps.
    [[nodiscard]] MarketState with_dynamics(SmileDynamics d) const;

    // Curve scenarios: one par quote + h (pillar i indexes par().tenors) / every par quote + h, re-bootstrapped; the cube is rebased.
    [[nodiscard]] MarketState bumped_pillar(std::size_t i, double h) const;
    [[nodiscard]] MarketState bumped_parallel(double h) const;

    // Vol scenarios (i indexes cube().expiries(), j cube().tenors()): absolute normal vol units for the ATM bump.
    [[nodiscard]] MarketState bumped_atm_vol(std::size_t i, std::size_t j, double h) const;
    [[nodiscard]] MarketState bumped_all_atm_vol(double h) const;
    [[nodiscard]] MarketState bumped_rho(std::size_t i, std::size_t j, double h) const;
    [[nodiscard]] MarketState bumped_nu(std::size_t i, std::size_t j, double h) const;
    [[nodiscard]] MarketState bumped_all_rho(double h) const;
    [[nodiscard]] MarketState bumped_all_nu(double h) const;

private:
    MarketState(market::ParCurveQuotes par, vol::SabrCube cube, SmileDynamics dynamics, MarketStateOptions options, RebaseReport report);
    [[nodiscard]] MarketState with_cube(vol::SabrCube cube) const; // same par / dynamics, no rebase report
    [[nodiscard]] MarketState from_par(market::ParCurveQuotes par) const;
    void check_cell(std::size_t i, std::size_t j, const char* who) const;

    market::ParCurveQuotes par_;
    vol::SabrCube cube_;
    SmileDynamics dynamics_{SmileDynamics::StickyAtm};
    MarketStateOptions options_;
    RebaseReport report_;
};

} // namespace rvx::risk
