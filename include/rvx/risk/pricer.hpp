#pragma once
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/trade/swaption.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace rvx::risk {

using Trade = std::variant<trade::EuropeanSwaption, trade::BermudanSwaption>;

// Notional of a trade (always > 0; the sign of a position is the Book quantity, not the notional).
[[nodiscard]] double trade_notional(const Trade& t);
// Short description ("5y10y payer swaption K = 4.61%", "10nc2 payer Bermudan ...") for reports.
[[nodiscard]] std::string describe(const Trade& t);

// A price with its Monte Carlo error. `replicates` holds the group means of an RQMC pricing set (empty for deterministic pricers); price is their mean,
// se their sample s.d. / sqrt(R). Replicate r of two scenarios priced with common random numbers is the same random-shift group, so linear combinations
// of scenario prices (a DV01) are formed replicate by replicate (see RiskEngine) and their s.e. reflects the cancellation of the noise.
struct PriceEstimate {
    double price{};
    double se{};
    std::vector<double> replicates;
};

enum class Recalibrate { Yes, No };

// Prices one trade in one market state. Implementations must be const-thread-safe (the risk engine prices scenarios in parallel) unless they return
// false from scenarios_parallel_safe().
class BookPricer {
public:
    virtual ~BookPricer() = default;
    [[nodiscard]] virtual double price(const Trade& trade, const MarketState& state) const = 0;
    // price() with a standard error; the default has none (deterministic pricer).
    [[nodiscard]] virtual PriceEstimate estimate(const Trade& trade, const MarketState& state) const { return {price(trade, state), 0.0, {}}; }
    [[nodiscard]] virtual std::string name() const = 0;
    // False for pricers that parallelise internally (Monte Carlo): the engine then runs their scenarios one after the other.
    [[nodiscard]] virtual bool scenarios_parallel_safe() const { return true; }
    // A pricer that holds the model calibration of `base` fixed (curve and trade as in the scenario) to separate model from market sensitivity;
    // nullptr when the pricer has no calibration to hold.
    [[nodiscard]] virtual std::shared_ptr<const BookPricer> held_variant(const MarketState& base) const {
        (void)base;
        return nullptr;
    }
};

// European swaption from the SABR cube: notional x A x Bachelier(F, K, cube vol at (expiry, tenor, K), T) with the leg's own forward and annuity
// from the state's curve. Throws std::invalid_argument for a Bermudan.
class SabrEuropeanPricer final : public BookPricer {
public:
    [[nodiscard]] double price(const Trade& trade, const MarketState& state) const override;
    [[nodiscard]] std::string name() const override { return "sabr"; }
};

struct LgmPricerOptions {
    double kappa{0.03};
    calib::LgmCalibMode mode{calib::LgmCalibMode::StrikeMatched};
    model::LgmGridOptions grid{};
};

// 1-factor LGM on the deterministic grid. A Bermudan is calibrated to its co-terminal strip read from the state's cube (kappa fixed), a European is
// calibrated to itself (a strip of one: the model then reproduces the cube price by construction). Recalibrate::No keeps zeta of a calibration on
// `base` (per trade, recomputed on each call: a calibration costs about as much as a vol evaluation) and moves only the curve: the model sensitivity
// without the calibration chain, in particular zero vega. Throws std::invalid_argument for Recalibrate::No without a base.
class LgmBermudanPricer final : public BookPricer {
public:
    explicit LgmBermudanPricer(LgmPricerOptions options = {}, Recalibrate recalibrate = Recalibrate::Yes,
                               std::shared_ptr<const MarketState> base = nullptr);
    [[nodiscard]] double price(const Trade& trade, const MarketState& state) const override;
    [[nodiscard]] std::string name() const override { return recalibrate_ == Recalibrate::Yes ? "lgm" : "lgm_held_zeta"; }
    [[nodiscard]] std::shared_ptr<const BookPricer> held_variant(const MarketState& base) const override;
    // The calibration the price uses (state's own for Recalibrate::Yes, the base's re-expressed on the state's curve for No): diagnostics (Floored cells).
    [[nodiscard]] calib::LgmCalibrationResult calibration(const Trade& trade, const MarketState& state) const;
    [[nodiscard]] const LgmPricerOptions& options() const noexcept { return options_; }
    [[nodiscard]] Recalibrate recalibrate() const noexcept { return recalibrate_; }

private:
    [[nodiscard]] model::LgmModel model_for(const Trade& trade, const MarketState& state) const;
    LgmPricerOptions options_;
    Recalibrate recalibrate_;
    std::shared_ptr<const MarketState> base_;
};

struct CheyettePricerOptions {
    calib::CheyetteCalibOptions calib{};   // Phase 3 defaults (kappa 0.03 / 0.60, rho -0.6, c 0.8, phi_min 0.05, fitted lambda(t) and skew b)
    Recalibrate recalibrate{Recalibrate::Yes};
    // Recalibrate::Yes: false (default) refits lambda(t) per scenario with the skew b held at its base-scenario value (a Brent search over b adds jitter
    // to a bump-and-revalue); true refits b as well (FixedSkew / Full of the calibrator).
    bool refit_skew{false};
    // Parameters used verbatim in every scenario (no calibration at all; the knots must be the exercise times of every trade priced). Test / model-risk use.
    std::optional<model::CheyetteParams> fixed_params;
    mc::LsmBasis basis{mc::LsmBasis::two_factor()};
    std::size_t n_regression{1u << 17};    // regression paths of the frozen rule (>= 2^17: Phase 4 rule-noise finding)
    std::size_t n_pricing{1u << 15};       // pricing paths per scenario (Sobol, pricing_replicates shifted groups)
    std::size_t pricing_replicates{8};
    std::size_t n_rule_pricing{1u << 10};  // pricing set that lsm_price needs next to the regression set when it builds the rule (its price is discarded)
    double steps_per_year{24.0};
    std::uint64_t regression_seed{11};     // the base scenario's rule is built from these paths
    std::uint64_t pricing_seed{22};        // common random numbers: the SAME seed (digital shifts, Brownian bridge dimensions) in every scenario
    int n_threads{0};                      // simulator threads (0 = OpenMP default); the result does not depend on it
};

// 2-factor Cheyette priced by Longstaff-Schwartz with common random numbers and a FROZEN exercise rule:
//   * the first time a trade is priced, the regression of the rule is run once on the BASE state (the state given at construction) with n_regression
//     paths (and the base calibration, for the held parameters), and kept;
//   * every scenario calibrates (or holds) the model, simulates the pricing paths with the same seeds and applies the frozen rule to them.
// The frozen-rule derivative is the pathwise-consistent estimator of the risk of the Bermudan: the rule is optimal at the base scenario, so the first-order
// effect of the rule changing under a bump is zero (envelope theorem) and the bumped payoff along fixed paths with a fixed rule differentiates the price;
// the discretisation (Euler) and rule-fit biases are the same in every scenario and cancel to first order in the difference. The prices are low-biased
// (a fixed rule is suboptimal away from the base) by a second-order amount. Thread safety: the rule cache is mutex-protected; scenarios are not run in
// parallel by the engine (the simulator is parallel inside).
class CheyetteBermudanPricer final : public BookPricer {
public:
    CheyetteBermudanPricer(const MarketState& base, CheyettePricerOptions options = {});
    [[nodiscard]] double price(const Trade& trade, const MarketState& state) const override { return estimate(trade, state).price; }
    [[nodiscard]] PriceEstimate estimate(const Trade& trade, const MarketState& state) const override;
    [[nodiscard]] std::string name() const override { return options_.recalibrate == Recalibrate::Yes ? "cheyette" : "cheyette_held"; }
    [[nodiscard]] bool scenarios_parallel_safe() const override { return false; }
    [[nodiscard]] const CheyettePricerOptions& options() const noexcept { return options_; }

    // The frozen ingredients of a Bermudan (built on first use).
    struct Frozen {
        model::CheyetteParams params;   // the base calibration (or the fixed parameters)
        mc::LsmRule rule;
        double base_b{};
    };
    [[nodiscard]] std::shared_ptr<const Frozen> frozen(const trade::BermudanSwaption& bermudan) const;

private:
    [[nodiscard]] model::CheyetteModel model_for(const trade::BermudanSwaption& b, const Frozen& fz, const MarketState& state) const;
    std::shared_ptr<const MarketState> base_;
    CheyettePricerOptions options_;
    mutable std::mutex mutex_;
    mutable std::map<std::string, std::shared_ptr<const Frozen>> cache_;
};

} // namespace rvx::risk
