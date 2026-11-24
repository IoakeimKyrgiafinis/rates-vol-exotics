#pragma once
#include "rvx/reserve/divergence.hpp"
#include "rvx/reserve/reserve.hpp"

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace rvx::reserve {

// Desk limits that follow from the model reserve.
struct LimitOptions {
    double score_threshold_bp{2.0};   // per-trade model-risk score above this (bp of normal vol) is flagged
    double reserve_budget{1.0e6};     // reserve budget per structure of the structure table (currency units)
    std::size_t top_n{3};             // concentration: share of the book reserve in the largest top_n trades
    void validate() const;            // throws std::invalid_argument naming the field
};

// Model-risk score = normalised reserve / |desk parallel vega| in bp of normal vol: the parallel ATM-vol move that would be worth the reserve. Position level:
// reserve = |q| x per-unit reserve, vega = q x per-unit vega, so q cancels. A zero reserve scores 0, a non-zero reserve with zero vega +infinity, NaN for an undefined reserve.
[[nodiscard]] double model_risk_score_bp(double reserve_position, double quantity, double vega_per_bp_per_unit);

struct TradeLimit {
    std::string id;
    bool defined{false};
    double reserve{std::numeric_limits<double>::quiet_NaN()};       // normalised reserve, position level
    double vega_per_bp{std::numeric_limits<double>::quiet_NaN()};   // desk parallel vega per unit quantity
    double score_bp{std::numeric_limits<double>::quiet_NaN()};
    bool above_threshold{false};
};

[[nodiscard]] std::vector<TradeLimit> trade_limits(const std::vector<TradeValuation>& valuations, const std::vector<TradeReserve>& normalised, const LimitOptions& options = {});

// Book-level monitors: reserve / book PV, reserve / book parallel vega (bp of vol), concentration. PV = sum q x desk price (net) and the gross sum |q x price| (the net PV of a
// hedged book can be near zero). Undefined trades are left out of the reserve and counted in n_undefined.
struct BookLimits {
    double reserve{};
    double pv_net{}, pv_gross{};
    double vega{};                       // sum q x desk parallel vega per 1 bp (NaN when some vega is not attached)
    double reserve_over_pv_net{std::numeric_limits<double>::quiet_NaN()};
    double reserve_over_pv_gross{std::numeric_limits<double>::quiet_NaN()};
    double reserve_over_vega_bp{std::numeric_limits<double>::quiet_NaN()};  // reserve / |book vega|: parallel vol move in bp worth the reserve
    double top_share{std::numeric_limits<double>::quiet_NaN()};              // share of the reserve in the top_n largest trades
    std::vector<std::string> top_ids;
    std::size_t n_flagged{}, n_undefined{};
};

[[nodiscard]] BookLimits book_limits(const std::vector<TradeValuation>& valuations, const std::vector<TradeReserve>& normalised, const std::vector<TradeLimit>& limits,
                                     const LimitOptions& options = {});

// Structure limits: reserve per unit notional of ATM Bermudans on a grid of final maturities x lockouts (valid pairs: lockout < maturity), payer and receiver, for a long and a
// short position, and the maximum notional a reserve budget buys.
struct StructureGridOptions {
    std::vector<double> maturities{5.0, 10.0, 15.0, 20.0};
    std::vector<double> lockouts{1.0, 2.0, 5.0};
    int freq{1};
    void validate() const;           // throws std::invalid_argument naming the field
};

struct StructureRow {
    double maturity{}, lockout{};
    bool payer{true};
    bool long_position{true};
    std::string id;                  // e.g. "10nc2 payer"
    double strike{};
    double kappa_star{}, band_lo{}, band_hi{};
    std::string kappa_flags;         // kappa* at the scan edge / band open (see TradeValuation::kappa_flags); empty for a clean fit
    bool defined{false};
    std::string flag;
    std::size_t n_alternatives{}, n_excluded{};   // admissible / excluded in-reserve variants (the secondary-fit rule excludes Cheyette variants that do not fit the cube)
    double desk_price_bp{};          // bp of notional
    double reserve_bp{std::numeric_limits<double>::quiet_NaN()};       // per unit notional, bp
    double half_range_bp{std::numeric_limits<double>::quiet_NaN()};
    double raw_reserve_bp{std::numeric_limits<double>::quiet_NaN()};   // un-normalised, for comparison
    double vega_per_bp{std::numeric_limits<double>::quiet_NaN()};      // desk parallel vega per 1 bp of vol, per unit notional
    double score_bp{std::numeric_limits<double>::quiet_NaN()};
    double max_notional{std::numeric_limits<double>::quiet_NaN()};     // reserve_budget / reserve per unit notional (inf for a zero reserve)
    std::string binding_variant;
    double attr_kappa_bp{std::numeric_limits<double>::quiet_NaN()}, attr_factor_bp{std::numeric_limits<double>::quiet_NaN()};
    double attr_calibration_bp{std::numeric_limits<double>::quiet_NaN()}, attr_mc_bp{std::numeric_limits<double>::quiet_NaN()};
};

// Values every structure (unit notional) under `models` (pass the full model set: the Cheyette grid is scored on the secondary set and only the admitted variants are priced, so
// the table does not depend on a hand-picked subset) and fills the table (two rows, long and short, per structure and side). `valuations` (optional) receives the
// per-structure valuations (payer first), e.g. for the kappa CSV.
[[nodiscard]] std::vector<StructureRow> structure_limits(const risk::MarketState& state, const ModelSet& models, const ValuationOptions& valuation, const ReserveOptions& reserve,
                                                         const LimitOptions& limits, const StructureGridOptions& grid = {}, const Progress& progress = nullptr,
                                                         std::vector<TradeValuation>* valuations = nullptr);

// CSV writers (Throw std::runtime_error when a file cannot be written). trades: per-trade reserve (position level, currency units and bp of the position notional),
// half-range, raw reserve, attribution, score, the kappa-fit flags and the secondary-fit reference; book: the book reserve, the netted alternative, attribution and limits; structures: the table above.
void write_trades_csv(const std::string& path, const std::vector<TradeValuation>& valuations, const std::vector<TradeReserve>& normalised, const std::vector<TradeReserve>& raw,
                      const std::vector<TradeLimit>& limits);
void write_book_csv(const std::string& path, const BookReserve& book, const BookReserve& raw_book, const BookLimits& limits);
void write_structures_csv(const std::string& path, const std::vector<StructureRow>& rows);

} // namespace rvx::reserve
