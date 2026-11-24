#pragma once
#include "rvx/reserve/divergence.hpp"

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace rvx::reserve {

// Reserve sizing from the values of a trade under the admissible model variants (a DESK reserve: the cost of marking at the desk model instead of the conservative model of
// the set; it is not the regulatory prudent-valuation (AVA) calculation, which adds further uncertainty classes and prescribes 90% confidence ranges).
//
// For a position of signed quantity q with per-unit desk value V_desk and variant values V_v (admissible, in_reserve variants only):
//   adverse(v) = sign(q) * (V_desk - V_v)           (long: the variant marks lower than the desk, short: higher)
//   shortfall  = max_v adverse(v),   extreme variant = its argmax
//   reserve    = |q| * ( max(0, shortfall) + [shortfall > 0] * k_se * se(extreme) )
// i.e. the MC buffer is k_se standard errors of the extreme variant's value, added only when there is a shortfall to protect. half_range = |q| (max_v V_v - min_v V_v) / 2.
// q = 0 gives a defined zero reserve. A trade with no admissible alternative variant (every in_reserve variant outside the Desk group inadmissible), or an inadmissible desk,
// is UNDEFINED: reserve NaN and `flag` says why, never 0.
// Attribution (position level, sums to `reserve`), incremental in the order kappa band -> factor structure / skew -> calibration choice, then the MC buffer:
//   attr_kappa = max(0, shortfall over {Desk, KappaBand}),  attr_factor = max(0, shortfall over {+ Factor}) - attr_kappa,
//   attr_calibration = max(0, shortfall over all) - (the two above),  attr_mc = buffer.
// The incremental order matters because the reserve is a max over variants: the standalone reserves of each group alone (Desk + that group) are reported as well.
struct ReserveOptions {
    double k_se{2.0};
    void validate() const; // throws std::invalid_argument naming the field (k_se must be finite and >= 0)
};

struct VariantInput {
    std::string name;
    Group group{Group::Factor};
    bool admissible{true};
    bool in_reserve{true};
    double value{};        // per unit quantity, price units
    double se{0.0};
    std::string reason;    // why inadmissible (reporting only)
};

struct ReserveInput {
    std::string id;
    double quantity{1.0};
    double desk_value{};
    bool desk_admissible{true};
    std::vector<VariantInput> variants;
};

struct TradeReserve {
    std::string id;
    double quantity{};
    bool defined{false};
    std::string flag;                       // why the reserve is undefined / a note ("zero quantity")
    std::size_t n_alternatives{};           // admissible in_reserve variants outside the Desk group
    std::size_t n_excluded{};               // in_reserve variants excluded as inadmissible
    double desk_value{};
    double min_value{std::numeric_limits<double>::quiet_NaN()}, max_value{std::numeric_limits<double>::quiet_NaN()};
    std::string min_variant, max_variant;
    double shortfall{std::numeric_limits<double>::quiet_NaN()}; // per unit, before the floor at 0 and the buffer
    std::string binding_variant;            // the extreme variant on the adverse side
    double reserve{std::numeric_limits<double>::quiet_NaN()};   // position level (|q| x per unit)
    double buffer{std::numeric_limits<double>::quiet_NaN()};    // the MC part of `reserve`
    double half_range{std::numeric_limits<double>::quiet_NaN()};
    double attr_kappa{std::numeric_limits<double>::quiet_NaN()}, attr_factor{std::numeric_limits<double>::quiet_NaN()};
    double attr_calibration{std::numeric_limits<double>::quiet_NaN()}, attr_mc{std::numeric_limits<double>::quiet_NaN()};
    double standalone_kappa{std::numeric_limits<double>::quiet_NaN()}, standalone_factor{std::numeric_limits<double>::quiet_NaN()};
    double standalone_calibration{std::numeric_limits<double>::quiet_NaN()};
};

[[nodiscard]] TradeReserve compute_reserve(const ReserveInput& input, const ReserveOptions& options = {});

struct BookReserve {
    std::size_t n_trades{}, n_undefined{};
    bool complete{true};                    // false: some trades are undefined and left out of the sums
    std::vector<std::string> undefined_ids;
    double reserve{};                       // sum of the defined trade reserves (no netting across trades)
    double half_range{};
    double attr_kappa{}, attr_factor{}, attr_calibration{}, attr_mc{};
    // Netted alternative: every variant applied to ALL trades jointly (by variant name), book shortfall(v) = sum_i q_i (V_desk,i - V_i,v), reserve = max(0, max_v) plus
    // k_se x sum_i |q_i| se_i,v of the extreme joint variant. A variant is a joint candidate when no defined, non-zero position that carries it has it inadmissible; a trade
    // without a variant of that name (e.g. the kappa band of a European) is variant-independent there and contributes 0. With k_se = 0 it never exceeds the sum.
    double reserve_netted{};
    std::string netted_variant;
    std::size_t n_joint_variants{};
    [[nodiscard]] double diversification() const noexcept; // 1 - netted / sum (NaN when the sum is 0)
};

// `inputs` and `reserves` are parallel (reserves[i] = compute_reserve(inputs[i], options)).
[[nodiscard]] BookReserve book_reserve(const std::vector<ReserveInput>& inputs, const std::vector<TradeReserve>& reserves, const ReserveOptions& options = {});

// Which value of the variants enters: the normalised value (the reserve) or the raw one (for comparison).
enum class ReserveBasis { Normalised, Raw };
[[nodiscard]] ReserveInput make_reserve_input(const TradeValuation& valuation, ReserveBasis basis);

} // namespace rvx::reserve
