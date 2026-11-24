#pragma once
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/model/lgm_bermudan.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rvx::reserve {

// Model uncertainty study (Phase 6): the set of model variants a trade is valued under. A variant is (name, family, parameters, calibration choice).
//
//   SabrEuropean: Europeans priced on the SABR cube (the market mark). For a Bermudan it provides only the EUROPEAN FLOOR, the largest co-terminal European at the
//                 Bermudan strike priced on the cube; it is the anchor of the normalised value, not a competing valuation (reported as the row "sabr_floor").
//   Lgm:          1-factor LGM, grid Bermudan pricer (deterministic). StrikeMatched calibration (default) or Atm.
//   Cheyette:     2-factor Cheyette, calibrated with calib::calibrate_cheyette (skew b fitted, or FixedSkew b = 0), priced by Longstaff-Schwartz with
//                 lsm_price_rule_replicated (independent rules, Sobol pricing replicates, rule-replicated s.e.).
enum class Family { SabrEuropean, Lgm, Cheyette };
[[nodiscard]] const char* to_string(Family f) noexcept;

// Which part of the model uncertainty a variant belongs to (attribution of the reserve, and whether it enters the reserve at all).
//   Desk:        the reference model itself (LGM StrikeMatched at the market-implied kappa*);
//   KappaBand:   LGM StrikeMatched at kappa across the admissible band of kappa_implied.hpp (drives the LGM part of the reserve);
//   KappaGrid:   LGM StrikeMatched on a fixed kappa grid, REFERENCE ONLY (reported, never in the reserve);
//   Calibration: LGM Atm calibration at the desk kappa (calibration choice);
//   Factor:      Cheyette variants (factor structure / skew);
//   Floor:       the SABR European floor row (reference only).
enum class Group { Desk, KappaBand, KappaGrid, Calibration, Factor, Floor };
[[nodiscard]] const char* to_string(Group g) noexcept;

// Monte Carlo settings of the Cheyette variants (and the Andersen-Broadie check). The defaults follow the Phase 4 / 5 rules: >= 2^17 regression paths, several
// independent rules, Sobol pricing replicates, 24 Euler steps / year.
struct McSettings {
    std::size_t n_rules{4};              // independent rules of lsm_price_rule_replicated (>= 2)
    std::size_t n_regression{1u << 17};  // regression paths per rule
    std::size_t n_pricing{1u << 15};     // pricing paths per rule (Sobol, pricing_replicates shifted groups)
    std::size_t pricing_replicates{8};   // must divide n_pricing
    double steps_per_year{24.0};
    std::uint64_t seed{11};              // rule r draws its sets from seeds derived from (seed, r)
    int n_threads{0};                    // 0 = all (the results do not depend on it)
    std::size_t ab_outer{500};           // Andersen-Broadie outer paths (default variant only)
    std::size_t ab_inner{200};
    std::uint64_t ab_seed{33};
    double max_ab_gap{0.01};             // a variant whose AB gap exceeds this fraction of its price is inadmissible (when the gap is computed)
    // Throws std::invalid_argument naming the field.
    void validate() const;
};

struct Variant {
    std::string name;                  // stable across trades ("desk", "lgm_band_2", "lgm_atm", "cheyette_r-0.6_k0.6", ...): netting matches variants by name
    Family family{Family::Lgm};
    Group group{Group::KappaBand};
    bool in_reserve{true};             // false: reported only
    bool run_mc{true};                 // Cheyette: false = calibrated and scored on the secondary set (it enters the admissibility reference) but never priced (cost control)
    double kappa{0.03};                // Lgm: mean reversion
    calib::LgmCalibMode lgm_mode{calib::LgmCalibMode::StrikeMatched};
    calib::CheyetteCalibOptions cheyette{}; // Cheyette: kappa1, kappa2, rho, c, mode (Full: b fitted / FixedSkew)
    bool ab_bound{false};              // compute the Andersen-Broadie upper bound (and apply the gap rule)
};

struct ModelSetOptions {
    double default_kappa{0.03};        // the desk kappa when none is fitted (single-exercise trades: the price does not depend on it)
    std::vector<double> lgm_kappa_grid{-0.02, 0.0, 0.01, 0.03, 0.05, 0.10}; // reference rows (StrikeMatched), never in the reserve
    // LGM StrikeMatched variants spread evenly over the admissible kappa band [lo, hi] of kappa_implied.hpp (both ends included): 0 = none, otherwise >= 2.
    std::size_t n_band_points{5};
    bool lgm_atm{true};                // one Atm-calibrated LGM variant at the desk kappa
    double cheyette_kappa1{0.03};
    double cheyette_c{0.8};
    std::vector<double> cheyette_rho{-0.9, -0.6, -0.3};
    std::vector<double> cheyette_kappa2{0.3, 0.6, 1.0};
    // Extra Cheyette (rho, kappa2) variants beyond the product grid (skew fitted, no AB bound): a cost-controlled set that prices a hand-picked subset instead of the whole grid
    // (the default structure table no longer does: it evaluates the full grid on the secondary set and prices the admitted variants only, see divergence.hpp).
    std::vector<std::pair<double, double>> cheyette_extra{};
    double default_rho{-0.6};          // the default Cheyette variant (AB bound; the only one re-run in stress tests)
    double default_kappa2{0.6};
    bool cheyette_fixed_skew{true};    // + FixedSkew b = 0 at the defaults
    // Price only the default Cheyette variant (the stress runs, cost control): the other variants are still calibrated and scored on the secondary set, so they enter the
    // admissibility reference of the secondary-fit rule, but they are not priced and not in the reserve (Variant::run_mc = false, in_reserve = false).
    bool cheyette_mc_default_only{false};
    McSettings mc{};
    model::LgmGridOptions lgm_grid{};
};

class ModelSet {
public:
    // Throws std::invalid_argument naming the input: an empty model set (no alternative variant at all), the default Cheyette (rho, kappa2) missing from a
    // non-empty grid, n_band_points == 1, non-finite parameters, |rho| >= 1, kappa2 <= 0, a cheyette_extra entry that duplicates the grid or another extra, bad McSettings.
    explicit ModelSet(ModelSetOptions options = {});

    [[nodiscard]] const ModelSetOptions& options() const noexcept { return options_; }

    // The variants of one trade, the desk first. `desk_kappa` is the kappa of the desk model (and of the Atm variant); `band` the admissible kappa band
    // [lo, hi] (none: no band variants, e.g. a single-exercise trade).
    [[nodiscard]] std::vector<Variant> variants(double desk_kappa, const std::optional<std::pair<double, double>>& band) const;

    // The Cheyette variants alone (grid, extras, then FixedSkew), and the name of the default one.
    [[nodiscard]] std::vector<Variant> cheyette_variants() const;
    [[nodiscard]] std::string default_cheyette_name() const;

    // The same model set with the Cheyette side reduced to the default variant (no extras, no FixedSkew), or removed. Stress tests reuse the Cheyette grid only for the
    // default variant; the LGM side stays in full.
    [[nodiscard]] ModelSet cheyette_default_only() const;
    [[nodiscard]] ModelSet without_cheyette() const;
    // The same model set with Monte Carlo pricing restricted to the default Cheyette variant (all variants kept for the secondary-fit rule): what the stress runs use.
    [[nodiscard]] ModelSet mc_default_only() const;

    // Name of the Cheyette grid variant for (rho, kappa2) and of the FixedSkew one.
    [[nodiscard]] static std::string cheyette_name(double rho, double kappa2);
    [[nodiscard]] static std::string fixed_skew_name() { return "cheyette_b0"; }

private:
    ModelSetOptions options_;
};

} // namespace rvx::reserve
