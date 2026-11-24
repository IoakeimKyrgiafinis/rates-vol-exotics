#pragma once
#include <iosfwd>
#include <limits>
#include <string>
#include <vector>

namespace rvx::market {

enum class SwaptionTradeType { Payer, Receiver, Straddle };
[[nodiscard]] const char* to_string(SwaptionTradeType t) noexcept; // "payer" / "receiver" / "straddle"
// Case-insensitive "payer" / "receiver" / "straddle". Throws std::invalid_argument for anything else.
[[nodiscard]] SwaptionTradeType parse_swaption_trade_type(const std::string& s);

// One disseminated swaption trade (the cleaned output of the Phase 7 data pipeline), quoted as a normal vol.
// Units follow the PLAN conventions: rates (strike, forward) and the normal vol are absolute decimals (0.0403 = 4.03%,
// 0.0085 = 85 bp of vol), times in years. A straddle is ONE quote at its strike with the straddle's normal vol.
struct SwaptionTrade {
    double expiry{};      // years > 0
    double tenor{};       // underlying swap tenor in years > 0
    double strike{};      // absolute rate
    double forward{};     // forward swap rate of the execution day's curve
    double normal_vol{};  // absolute normal vol > 0
    double notional{};    // > 0
    SwaptionTradeType type{SwaptionTradeType::Payer};
    std::string execution_date; // carried through, unused by the fits
    double annuity{std::numeric_limits<double>::quiet_NaN()}; // optional CSV column; NaN when absent
    bool capped{false};                                        // optional CSV column `capped` (notional at the dissemination cap)
};

// Reads the cleaned trade CSV written by the Phase 7 pipeline. Lines starting with '#' and blank lines are skipped, the
// first remaining line is the header; columns are found by (case-insensitive) name, in any order:
//   required  expiry_years, tenor_years, strike, forward, normal_vol_bp, notional, option_type
//   optional  execution_date, annuity, moneyness_bp (ignored), capped (1/0, true/false, yes/no)
// normal_vol_bp is converted to absolute units (x 1e-4); strike and forward are decimals. Throws std::invalid_argument
// naming `source` and the line for a missing required column, a malformed or non-finite number, a non-positive
// expiry / tenor / vol / notional, an unknown option_type or a short row, and for a file without trades.
[[nodiscard]] std::vector<SwaptionTrade> parse_swaption_trades_csv(std::istream& in, const std::string& source);
// The same from a file; throws std::invalid_argument when it cannot be opened.
[[nodiscard]] std::vector<SwaptionTrade> load_swaption_trades_csv(const std::string& path);

} // namespace rvx::market
