#pragma once
#include "rvx/risk/market_state.hpp"
#include "rvx/risk/pricer.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace rvx::risk {

// A position: trade, signed quantity (long > 0, short < 0, 0 allowed; the trade's own notional stays > 0) and the pricer used for it.
struct BookEntry {
    std::string id;
    Trade trade;
    double quantity{1.0};
    std::shared_ptr<const BookPricer> pricer;
};
using Book = std::vector<BookEntry>;

// Bump sizes (absolute units: 1e-4 = 1 bp of rate or of normal vol). All strictly positive; the curve and vol risks are central differences (rho and nu too, one-sided where a central bump leaves the SABR domain: see SabrBumpKind),
// gamma a second difference of a parallel curve bump.
struct BumpSizes {
    double curve{1e-4};   // par-quote bump of the bucketed / parallel DV01 and of the dynamics deltas (+-)
    double gamma{1e-3};   // parallel bump of the second difference
    double vol{1e-4};     // ATM normal vol bump of the vega (+-)
    double rho{0.01};
    double nu{0.01};
    void validate() const; // throws std::invalid_argument naming the field
};

struct RiskOptions {
    BumpSizes bumps{};
    // The parallel DV01 (state dynamics, +-bumps.curve) is always computed; the rest can be switched off to keep a Monte Carlo run affordable.
    bool gamma{true};
    bool bucketed_dv01{true};      // one +-h pair per par pillar
    bool parallel_vega{true};      // all cells' ATM vol +-h
    bool bucketed_vega{true};      // one +-h pair per cube cell
    bool sabr_params{true};        // rho and nu risk per cell
    bool dynamics_deltas{true};    // parallel +-h under each dynamics in `dynamics`
    bool held_zeta{true};          // for pricers that offer a held_variant(): DV01 (bucketed, parallel) and gamma with the calibration held
    std::vector<SmileDynamics> dynamics{SmileDynamics::StickyAtm, SmileDynamics::SabrBackbone, SmileDynamics::StickyStrike};
    bool parallel{true};           // OpenMP over scenarios; false = one thread (the results are bit-identical either way)
    int n_threads{0};              // 0 = the OpenMP default
    void validate() const;
};

struct DynamicsDelta {
    SmileDynamics dynamics{SmileDynamics::StickyAtm};
    double delta{};   // per 1 bp parallel move, central
};

// How the rho / nu risk of one cube cell was differenced. Central = (V(+h) - V(-h)) / 2h. When the central bump would leave the SABR domain (|rho +- h| >= 1,
// nu - h < 0) the engine uses the one-sided difference on the feasible side with the same h: Forward = (V(+h) - V(0)) / h, Backward = (V(0) - V(-h)) / h.
// Skipped: neither side is feasible (the domain is narrower than h), the cell's risk is NaN. The cube's own bump helpers still throw outside the domain.
enum class SabrBumpKind { Central, Forward, Backward, Skipped };
[[nodiscard]] const char* to_string(SabrBumpKind k) noexcept;

// Risk of one position (or, in RiskReport::book, of the whole book: sum of quantity x trade risk). Prices and risks are in the units of the trade's price
// (notional included) per UNIT quantity for a trade, times quantity for the book. DV01 is (V(+1 bp) - V(-1 bp)) / 2 for a 1 bp bump of the par rates (par-quote
// bump, curve re-bootstrapped; the bump size is BumpSizes::curve, the result is scaled to 1 bp), so a payer swaption has a positive DV01 and a receiver a
// negative one. Vega is per 1 bp of ATM normal vol, rho and nu risk per 0.01, gamma is the change of the DV01 per 1 bp (second difference / bump^2 x (1 bp)^2).
// Fields of switched-off blocks are empty / zero.
struct TradeRisk {
    std::string id, description, pricer;
    double quantity{1.0};
    double notional{};
    double price{}, price_se{};

    std::vector<double> pillar_tenors; // par pillars (years)
    std::vector<double> dv01;          // per pillar
    // Standard errors (here and below): 0 for deterministic pricers (no replicates), NaN when the pricer has a single replicate (pricing_replicates = 1: no
    // spread between replicates to measure), otherwise formed replicate by replicate (common random numbers).
    double dv01_parallel{}, dv01_parallel_se{};
    double dv01_bucket_sum{};
    double dv01_sum_minus_parallel{};  // sum of buckets - parallel: second order + interpolation
    double gamma{}, gamma_se{};

    std::vector<double> expiries, tenors; // the cube grid
    std::vector<double> vega;             // expiry x tenor, row-major (index i * tenors.size() + j)
    std::vector<double> rho_risk, nu_risk;      // per cell like vega; NaN for a Skipped cell
    std::vector<SabrBumpKind> rho_bump, nu_bump; // per cell: how rho_risk / nu_risk was differenced (empty when sabr_params is off)
    double vega_parallel{}, vega_parallel_se{};
    double vega_bucket_sum{};
    double vega_sum_minus_parallel{};
    double rho_sum{}, nu_sum{};           // sums over the cells (Skipped cells, which are NaN, are left out of the sums)

    std::vector<DynamicsDelta> dynamics_delta; // parallel delta under each dynamics of RiskOptions::dynamics

    // Held calibration (pricers with a held_variant, e.g. LGM): the DV01 and gamma when the model calibration does not move, i.e. the model sensitivity
    // without the market's effect through the calibration chain. Vega with the calibration held is zero by construction (not computed). For a trade without a
    // calibration to hold (has_held = false, e.g. a SABR European) these fields carry the ordinary DV01 / gamma, so dv01_held_calibration equals the DV01 there.
    bool has_held{false};
    std::vector<double> dv01_held;
    double dv01_parallel_held{}, dv01_bucket_sum_held{}, gamma_held{};
};

struct RefitSummary {
    std::size_t n_states{};        // StickyStrike scenario states built
    std::size_t n_cells{};         // cells refitted
    std::size_t n_failed{};
    std::size_t n_not_converged{};
    double max_rmse_bp{}, max_abs_err_bp{};
};

struct RiskReport {
    RiskOptions options;
    SmileDynamics base_dynamics{SmileDynamics::StickyAtm};
    std::vector<TradeRisk> trades;
    TradeRisk book;                // id "BOOK"; s.e. fields are sums of |quantity| x s.e. (the trades share common random numbers: no independence assumed)
    RefitSummary strike_refit;
    std::size_t n_scenarios{};     // market states built
    std::size_t n_pricings{};      // trade x state revaluations
    double seconds{};              // wall time of the whole risk run
};

class RiskEngine {
public:
    explicit RiskEngine(RiskOptions options = {});
    // Throws std::invalid_argument naming the input (bad bump sizes, a null pricer, a trade a pricer cannot price, unknown pillar / cell) and std::runtime_error
    // for any other failure of a scenario; the message names the trade and the scenario.
    [[nodiscard]] RiskReport risk(const Book& book, const MarketState& base) const;
    [[nodiscard]] TradeRisk risk(const BookEntry& entry, const MarketState& base) const;
    [[nodiscard]] const RiskOptions& options() const noexcept { return options_; }

private:
    RiskOptions options_;
};

// Writes risk_dv01.csv (trade x pillar), risk_vega.csv (trade x expiry x tenor), risk_sabr.csv (trade x cell: rho and nu risk and how each was differenced) and
// risk_summary.csv (per trade and the book, with has_held) into `dir` (created if missing). Amounts are in price units per unit quantity (the column `quantity`
// sits next to them); the BOOK rows are quantity-weighted. DV01 = (V(+1 bp) - V(-1 bp)) / 2 per 1 bp par-rate bump, payers positive, receivers negative.
// Throws std::runtime_error when a file cannot be written.
void write_risk_csvs(const RiskReport& report, const std::string& dir);

} // namespace rvx::risk
