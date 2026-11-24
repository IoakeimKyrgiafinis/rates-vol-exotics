#pragma once
#include "rvx/reserve/kappa_implied.hpp"
#include "rvx/reserve/model_set.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/risk/pricer.hpp"

#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rvx::reserve {

using Progress = std::function<void(const std::string&)>;

// A position of the book to value: id, trade, signed quantity (long > 0, short < 0). Prices are per UNIT quantity, notional included, in currency units.
struct Position {
    std::string id;
    risk::Trade trade;
    double quantity{1.0};
};

// Value of one trade under one model variant.
//
// Normalisation. Every model reprices the co-terminal Europeans of a Bermudan only up to its own smile-calibration error (Atm-calibrated LGM and Cheyette miss the cube's
// vol at the Bermudan's strike). What a Bermudan desk cannot observe is the SWITCH option on top of the Europeans, so the comparable quantity is
//     V_norm = SABR European floor + (variant's switch premium),     switch premium = Bermudan price - the variant's OWN max co-terminal European,
// which swaps each model's European error for the market's (the cube's) while keeping the model's view of the switch. For a European trade (valued as a Bermudan with one
// exercise) the premium is 0 and V_norm is the cube price for every variant. The raw value is the variant's own price.
struct VariantValue {
    std::string name;
    Family family{Family::Lgm};
    Group group{Group::KappaBand};
    bool in_reserve{true};
    double kappa{std::numeric_limits<double>::quiet_NaN()};  // Lgm variants

    bool admissible{false};   // clean calibration, the secondary-fit rule and the AB gap rule where the gap is computed; inadmissible variants are excluded from the reserve
    bool priced{false};       // false: not priced (Cheyette calibration not clean or secondary fit rejected: the Monte Carlo is skipped), the values below are NaN
    std::string reason;       // why the variant is not admissible (empty when it is)
    bool secondary_excluded{false};                                      // excluded by the secondary-fit rule (reason starts with "secondary fit")
    // RMSE (bp of normal vol) against the cube on the trade's secondary set (kappa_implied.hpp, at the forward) of the variant's model, the metric of the admissibility rule: the LGM
    // variants calibrated to the strip like the kappa fit (KappaImpliedOptions::mode, default Atm) at their kappa, so the desk / band variants (StrikeMatched at the trade's strike)
    // are scored by the metric that produced their kappa and the band stays inside the rule; the Cheyette variants after their own calibration (ATM strip + fitted skew, approximate
    // swaption formula). NaN: not applicable (SABR floor row, no secondary set) or not computable.
    double secondary_rmse_bp{std::numeric_limits<double>::quiet_NaN()};
    // The same RMSE for the variant's OWN priced model (an LGM variant calibrated StrikeMatched at an off-ATM strike absorbs that strike's smile into its level: reported, not used).
    double secondary_rmse_own_bp{std::numeric_limits<double>::quiet_NaN()};

    double raw{std::numeric_limits<double>::quiet_NaN()};
    double raw_se{0.0};
    double own_european{std::numeric_limits<double>::quiet_NaN()};       // the variant's max co-terminal European
    double switch_premium{std::numeric_limits<double>::quiet_NaN()};     // raw - own_european (pathwise for the Monte Carlo variants)
    double switch_premium_se{0.0};
    double normalised{std::numeric_limits<double>::quiet_NaN()};         // floor + switch_premium
    double normalised_se{0.0};                                           // = switch_premium_se (the floor is deterministic)

    std::string calib_status;                                            // LGM: exact / floored; Cheyette: Converged / Stalled / MaxIter (or "error")
    double calib_rmse_bp{std::numeric_limits<double>::quiet_NaN()};      // Cheyette smile-fit RMSE of the strip
    double cheyette_b{std::numeric_limits<double>::quiet_NaN()};
    bool has_ab{false};
    double ab_gap{std::numeric_limits<double>::quiet_NaN()};             // Andersen-Broadie gap (upper - low) on the first rule
    double ab_gap_se{std::numeric_limits<double>::quiet_NaN()};
    double ab_gap_rel{std::numeric_limits<double>::quiet_NaN()};         // gap / price of that rule

    // Divergence vs the desk variant, per unit quantity (set by attach_divergence). bp = bp of notional; rel = relative to the desk's value; vega = divided by the desk's
    // parallel vega per 1 bp of ATM vol, i.e. "the equivalent parallel vol move in bp".
    double raw_div{std::numeric_limits<double>::quiet_NaN()}, norm_div{std::numeric_limits<double>::quiet_NaN()};
    double raw_div_bp{std::numeric_limits<double>::quiet_NaN()}, norm_div_bp{std::numeric_limits<double>::quiet_NaN()};
    double raw_div_rel{std::numeric_limits<double>::quiet_NaN()}, norm_div_rel{std::numeric_limits<double>::quiet_NaN()};
    double raw_div_vega_bp{std::numeric_limits<double>::quiet_NaN()}, norm_div_vega_bp{std::numeric_limits<double>::quiet_NaN()};
};

// Monte Carlo (priced) Cheyette variants of a trade, keyed by (trade id, variant name), so that several valuations of the same book on the SAME market state, model set and
// run_ab setting (the delta sensitivity: the admitted set changes with delta, the variants' prices do not) price each variant once. Only valid for that fixed setting; a cache
// shared across market states returns stale values.
class McCache {
public:
    [[nodiscard]] const VariantValue* find(const std::string& trade_id, const std::string& variant) const {
        const auto it = entries_.find({trade_id, variant});
        return it == entries_.end() ? nullptr : &it->second;
    }
    void store(const std::string& trade_id, const VariantValue& value) { entries_[{trade_id, value.name}] = value; }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

private:
    std::map<std::pair<std::string, std::string>, VariantValue> entries_;
};

// The secondary-fit admissibility rule on bare numbers. A variant is EXCLUDED when its calibration is clean, it is not exempt, and its secondary RMSE is not <= reference + delta,
// where reference = the minimum secondary RMSE over the clean variants (finite RMSE). A clean variant whose RMSE is not finite is excluded (nothing shows that it fits). A variant
// that is not clean is never "excluded" here (it is inadmissible already, and does not enter the reference). No clean finite RMSE: no reference, nothing excluded, applied = false.
// std::invalid_argument for a negative or non-finite delta.
struct SecondaryCheck {
    double rmse_bp{std::numeric_limits<double>::quiet_NaN()};
    bool clean{false};
    bool exempt{false};   // never excluded (the desk model), but it still enters the reference when clean
};
struct SecondaryVerdict {
    double reference_bp{std::numeric_limits<double>::quiet_NaN()};
    bool applied{false};
    std::vector<bool> excluded;   // parallel to the checks
};
[[nodiscard]] SecondaryVerdict secondary_fit_rule(const std::vector<SecondaryCheck>& checks, double delta_bp);

struct TradeValuation {
    std::string id, description;
    risk::Trade trade;
    double quantity{1.0};
    double notional{};
    std::size_t n_exercises{};          // 1 for a European
    bool bermudan{false};
    double sabr_floor{};                // max over exercises of the co-terminal European at the trade's strike, priced on the cube (notional included)
    std::vector<double> sabr_european;  // each co-terminal European on the cube
    bool has_kappa_fit{false};          // false: a single-exercise trade (the price does not depend on kappa)
    KappaImplied kappa;                 // the fit (before kappa_shift)
    std::string kappa_flags;            // "" for a clean fit; else "kappa* at the scan edge; band open low; band open high; kappa not identified" as they apply (propagated to every output)
    double kappa_shift{0.0};            // applied to kappa*, band_lo, band_hi
    double desk_kappa{};                // kappa* + shift (or the model set's default kappa without a fit)
    double band_lo{}, band_hi{};        // the band actually used (after the shift); == desk_kappa for a trade without a fit
    // Secondary-fit rule (admissibility of every variant of a multi-exercise trade; see ValuationOptions): the secondary set, the reference RMSE (minimum over the clean variants)
    // and delta. secondary_rule is false for a single-exercise trade (its normalised value is the cube price for every model, nothing to identify; the RMSEs are still reported).
    std::size_t n_secondary{};          // size of the secondary set (0: none could be built)
    double secondary_reference_bp{std::numeric_limits<double>::quiet_NaN()};
    double secondary_delta_bp{0.0};
    bool secondary_rule{false};         // the rule was applied
    std::vector<VariantValue> variants; // variants[0] is the desk; the "sabr_floor" reference row is last
    double desk_vega_per_bp{std::numeric_limits<double>::quiet_NaN()}; // parallel vega of the desk model per 1 bp of ATM vol, per unit quantity (NaN until attached)

    [[nodiscard]] const VariantValue& desk() const { return variants.front(); }
    [[nodiscard]] const VariantValue* find(const std::string& name) const;
};

// Admissibility (all families, per trade). A variant is admissible when (1) its calibration is clean (LGM all Exact; Cheyette Converged, no NoRoot expiry, b not at a bound),
// (2) its secondary-fit RMSE (VariantValue::secondary_rmse_bp, on the secondary set of kappa_implied.hpp) satisfies
//         secondary_rmse <= reference + delta,   reference = the minimum secondary RMSE over the variants with a clean calibration for that trade,
//     delta = kappa.delta_bp (default 0.5 bp: ONE option shared with the kappa band, which is the LGM application of the same rule: the LGM variants are scored with the
//     metric of the kappa fit, so the band variants pass unless a variant of another family fits the secondary set better than the LGM minimum), and (3) for MC variants with an
//     Andersen-Broadie bound, the gap is < 1% of the price. The desk model is exempt from (2) (it is the reference model; its RMSE is reported and the excess over the reference
//     is visible), and so are single-exercise trades (no kappa to identify, the normalised value is model independent). A variant rejected by (2) has the reason "secondary fit",
//     an LGM variant stays priced (grid pricing is cheap), a Cheyette variant is NOT priced (the Monte Carlo is skipped). The SABR European floor row is not a model variant and has
//     no secondary RMSE.
struct ValuationOptions {
    KappaImpliedOptions kappa{};
    std::optional<KappaImplied> kappa_fixed; // use this fit instead of fitting on the state (stress tests holding kappa); only for trades with >= 2 exercises
    double kappa_shift{0.0};                  // added to kappa*, band_lo and band_hi (the desk kappa, the Atm variant's kappa and the band variants move together)
    bool run_ab{true};                        // Andersen-Broadie bound and gap rule for the Cheyette variants flagged ab_bound
    bool secondary_rule{true};                // apply the secondary-fit rule (false: stress runs that move the LGM kappa away from its fit on purpose)
    McCache* cache{nullptr};                  // optional: reuse / store the priced Cheyette variants (see McCache)
};

// Values one trade under every variant of the model set (see model_set.hpp, kappa_implied.hpp). A European trade is valued as the Bermudan with its single exercise (the
// co-terminal European is the trade itself). Calibration failures of a variant are caught and reported as inadmissible with the message; a failure of the kappa fit is
// rethrown naming the trade. A kappa fit with kappa* on the scan edge or a band open on a side is flagged in TradeValuation::kappa_flags. Throws std::invalid_argument for an invalid trade or quantity (not finite).
[[nodiscard]] TradeValuation value_trade(const Position& position, const risk::MarketState& state, const ModelSet& models, const ValuationOptions& options = {},
                                         const Progress& progress = nullptr);

[[nodiscard]] std::vector<TradeValuation> value_book(const std::vector<Position>& book, const risk::MarketState& state, const ModelSet& models,
                                                     const ValuationOptions& options = {}, const Progress& progress = nullptr);

// Parallel vega of the desk model per 1 bp of ATM normal vol (central difference, Phase 5 risk engine; kappa held at the desk kappa, LGM recalibrated to the bumped cube) per
// unit quantity, notional included.
[[nodiscard]] double desk_parallel_vega(const risk::MarketState& state, const TradeValuation& valuation, const ModelSet& models);

// Fills the divergence fields of every variant vs the desk (and stores the vega; NaN or 0 leaves the vega-normalised columns NaN).
void attach_divergence(TradeValuation& valuation, double desk_vega_per_bp);

// trade x variant table: prices in bp of notional (raw, own European, switch premium, normalised, s.e., divergences), admissibility and reason, calibration diagnostics, the
// secondary RMSE of every variant (with the trade's reference) and the trade's kappa-fit flags.
// Throws std::runtime_error when the file cannot be written.
void write_models_csv(const std::vector<TradeValuation>& valuations, const std::string& path);

// kappa_implied.csv: for every trade with a kappa fit the RMSE curve (row_type "curve": kappa, RMSE bp, feasible, inside the band) and a "summary" row (kappa*, RMSE*, band, flags,
// size of the secondary set). Throws std::runtime_error when the file cannot be written.
void write_kappa_csv(const std::vector<TradeValuation>& valuations, const std::string& path);

} // namespace rvx::reserve
