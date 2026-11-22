#pragma once
#include <string>
#include <vector>

namespace rvx::market {

// Par yield quotes: tenor in years, yield as a decimal.
struct ParCurveQuotes {
    std::vector<double> tenors;
    std::vector<double> par_yields;
};

// One ATM swaption quote: expiry and underlying swap tenor in years, normal vol in bp. `count` is
// the number of trades behind the quote when the CSV carries an optional 4th `count` column
// (DTCC-derived grids); 0 otherwise.
struct SwaptionVolQuote {
    double expiry{};
    double tenor{};
    double normal_vol_bp{};
    int count{0};
};

// Small CSV readers for the market/ fixtures. Lines starting with '#' and blank lines are
// skipped; the first remaining line is a header. Throw std::invalid_argument on a missing
// file or a malformed row (message names the file and line).
[[nodiscard]] ParCurveQuotes load_par_curve_csv(const std::string& path);
// Swaption vol grid: the header must start with expiry_years,tenor_years,normal_vol_bp; an optional
// 4th column named `count` is read into SwaptionVolQuote::count, any further columns are ignored.
// Rows whose normal_vol_bp cell is empty or "NA" (a missing grid cell) are skipped; any other
// malformed number throws, as does a file without a quote.
[[nodiscard]] std::vector<SwaptionVolQuote> load_swaption_vols_csv(const std::string& path);

} // namespace rvx::market
