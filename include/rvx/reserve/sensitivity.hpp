#pragma once
#include "rvx/reserve/divergence.hpp"
#include "rvx/reserve/reserve.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace rvx::reserve {

// Sensitivity of the model reserve to the secondary-fit tolerance delta (the one option shared by the kappa band and the admissibility rule of every variant, see
// ValuationOptions in divergence.hpp). For every delta the book is re-valued with `valuation.kappa.delta_bp = delta` (the kappa fit is repeated, so the band moves with delta, and the
// secondary-fit rule re-admits or rejects the Cheyette variants) and the normalised reserve is recomputed. The Monte Carlo prices of the Cheyette variants do not depend on delta,
// so a McCache (the caller's `valuation.cache`, or a local one) prices each variant once however many deltas admit it.
struct DeltaSensitivityRow {
    double delta_bp{};
    std::string trade_id;
    double quantity{};
    double notional{};
    bool defined{false};
    std::string flag;                       // why the reserve is undefined / note
    double reserve{};                       // position level (0 when undefined)
    double reserve_bp_of_notional{};
    std::string binding_variant;
    double kappa_star{}, band_lo{}, band_hi{};
    std::string kappa_flags;
    std::size_t n_alternatives{};           // admitted in-reserve variants outside the Desk group
    std::size_t n_excluded{};               // in-reserve variants inadmissible
    std::size_t n_secondary_excluded{};     // ... of which by the secondary-fit rule
    std::vector<std::string> admitted;      // names of the admitted alternatives
};

struct DeltaSensitivityBook {
    double delta_bp{};
    double reserve{};                       // sum of the defined trade reserves
    double reserve_netted{};
    std::size_t n_undefined{};
};

struct DeltaSensitivity {
    std::vector<double> deltas;
    std::vector<DeltaSensitivityRow> rows;  // delta-major, trades in book order
    std::vector<DeltaSensitivityBook> books;
};

// Throws std::invalid_argument for an empty delta list or a negative / non-finite delta. Deltas are valued in the order given (put the base delta first when the cache is shared
// with the main valuation).
[[nodiscard]] DeltaSensitivity delta_sensitivity(const std::vector<Position>& book, const risk::MarketState& state, const ModelSet& models, const std::vector<double>& deltas,
                                                 const ValuationOptions& valuation = {}, const ReserveOptions& reserve = {}, const Progress& progress = nullptr);

// trade x delta table plus BOOK rows. Throws std::runtime_error when the file cannot be written.
void write_delta_sensitivity_csv(const DeltaSensitivity& sensitivity, const std::string& path);

} // namespace rvx::reserve
