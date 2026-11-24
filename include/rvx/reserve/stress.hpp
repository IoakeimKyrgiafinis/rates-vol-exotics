#pragma once
#include "rvx/reserve/divergence.hpp"
#include "rvx/reserve/reserve.hpp"
#include "rvx/risk/market_state.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace rvx::reserve {

// Stress tests of the book and of its model reserve. Every scenario revalues the book under the desk model and recomputes the reserve (kappa* and its band are re-estimated
// on the stressed cube unless held), and reports the book P&L under the desk model, the reserve and whether the model ordering changed (the variant that is min / max of
// the normalised values of a trade differs from the unstressed run with the same, reduced, model set).
//
//   ParallelVol : every cube cell's ATM normal vol + param (absolute units, 20e-4 = 20 bp), alpha re-solved, rho and nu kept (MarketState::bumped_all_atm_vol);
//   SmileNu     : every cell's nu x param with the cell's ATM vol kept (alpha re-solved);
//   SmileRho    : every cell's rho + param clipped into [-0.99, 0.99], ATM vol kept;
//   CurveTwist  : par quotes shifted by a profile linear in the pillar tenor between the short end (2y) and the long end (30y), flat beyond: +param at 30y and -param at 2y.
//                 param > 0 is a STEEPENER (the 2s30s spread widens by 2 param), param < 0 a flattener. The cube is rebased on the new curve under the state's dynamics
//                 (pillar by pillar through MarketState::bumped_pillar, which for StickyAtm is path independent);
//   KappaShift  : the market is unchanged, the desk kappa* and its band move by +param (the Cheyette variants do not depend on kappa and are reused);
//   Base        : no change (the reduced-set reference).
// Cost control: the Cheyette grid is not PRICED again, only the default variant (without the Andersen-Broadie check) and only for trades with >= 2 exercises (a single-exercise
// trade has an identically zero normalised reserve); the LGM side (band, grid, Atm) is always in full. The secondary-fit rule (divergence.hpp) is applied in every scenario with the
// reference taken over the FULL Cheyette grid (calibration and secondary RMSE are cheap; ModelSet::mc_default_only), so the default variant is admitted or rejected as in the base
// run; the KappaShift scenario moves the LGM kappa away from its fit on purpose and therefore does not apply the rule to the shifted LGM variants (the Cheyette default keeps its
// base admissibility).
enum class StressKind { Base, ParallelVol, SmileNu, SmileRho, CurveTwist, KappaShift };
[[nodiscard]] const char* to_string(StressKind k) noexcept;

struct StressScenario {
    std::string name;     // no commas (CSV)
    StressKind kind{StressKind::Base};
    double param{0.0};
};

// Base, vol +-20 bp, nu x0.5 / x1.5, rho +-0.2, steepener / flattener (25 bp at 30y, -25 bp at 2y, and the reverse), kappa +-0.02.
[[nodiscard]] std::vector<StressScenario> default_stress_scenarios();

// Par-quote shifts per pillar of the twist profile: short_shift at t_short and below, long_shift at t_long and above, linear in between (t_short < t_long).
[[nodiscard]] std::vector<double> twist_shifts(const std::vector<double>& tenors, double short_shift, double long_shift, double t_short = 2.0, double t_long = 30.0);

// Cube with every cell's nu x nu_multiplier and rho + rho_shift (clipped to [-0.99, 0.99]), each cell's ATM vol and forward kept (alpha re-solved), on the same curve.
[[nodiscard]] risk::MarketState smile_stressed(const risk::MarketState& state, double nu_multiplier, double rho_shift);

// The market side of a scenario (Base and KappaShift return a copy).
[[nodiscard]] risk::MarketState apply_market_stress(const risk::MarketState& state, const StressScenario& scenario);

struct StressOptions {
    bool refit_kappa{true};   // re-estimate kappa* and its band on the stressed cube; false holds the base fit (KappaShift always holds it and shifts it)
    ValuationOptions valuation{};
    ReserveOptions reserve{};
};

struct StressTradeRow {
    std::string trade_id;
    double quantity{};
    double desk_value{};         // desk model value per unit quantity
    double pnl{};                // position level: quantity x (desk value - base desk value)
    bool defined{false};
    double reserve{}, half_range{};          // position level
    std::string min_variant, max_variant, binding_variant;
    bool ordering_changed{false};
    double kappa_star{}, band_lo{}, band_hi{};
    std::string kappa_flags;      // the kappa fit of this scenario at the scan edge / band open (empty: clean)
};

struct StressScenarioResult {
    StressScenario scenario;
    std::string model_set{"reduced"};   // "reduced" (Cheyette default variant priced only) or "full" (the full-set base row)
    std::vector<StressTradeRow> trades;
    double book_pnl{};
    double book_reserve{};        // sum of the defined trade reserves
    double book_reserve_netted{};
    double delta_reserve{};       // book_reserve - base (reduced set) book reserve
    std::size_t n_ordering_changes{};
    std::size_t n_undefined{};
};

struct StressResult {
    std::vector<StressScenarioResult> scenarios; // [0] is the Base row of the reduced set
    StressScenarioResult base_full;              // the Base row with the FULL model set (model_set "full", scenario name "base (full set)"); delta_reserve 0 = relative to itself
    double base_full_reserve{};                  // the base book reserve with the full model set (= base_full.book_reserve)
};

// `base_valuations` are the full-model-set valuations of the book on `base` (desk vega attached; they supply the base desk values, the kappa fits and the Cheyette default
// variant reused by KappaShift). Throws std::invalid_argument when the scenario list is empty or `base_valuations` is.
[[nodiscard]] StressResult run_stress(const risk::MarketState& base, const std::vector<TradeValuation>& base_valuations, const ModelSet& models,
                                      const std::vector<StressScenario>& scenarios, const StressOptions& options = {}, const Progress& progress = nullptr);

// scenario x trade table (and BOOK rows), the full-set base rows first, then the scenarios (model_set column: "full" / "reduced"). Throws std::runtime_error when the file cannot be
// written.
void write_stress_csv(const StressResult& result, const std::string& path);

} // namespace rvx::reserve
