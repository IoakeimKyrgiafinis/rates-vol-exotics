#pragma once
#include <string>
#include <vector>

namespace rvx::market {

// Par yield quotes: tenor in years, yield as a decimal. `coupon_freq` is the coupon frequency of the par
// instruments (tenors >= 1y) as in curve::bootstrap_par_curve: 2 for the US-Treasury-style fixtures (the
// default), 1 for the annual-fixed SOFR swap curve of the real data. load_par_curve_csv reads it from an
// optional `# coupon_freq: N` comment line.
struct ParCurveQuotes {
    std::vector<double> tenors;
    std::vector<double> par_yields;
    int coupon_freq = 2;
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

// One quote of a swaption smile: expiry and tenor in years, strike as an offset from the at-the-money
// forward in bp (the forward comes from the curve, not the CSV), normal vol in bp.
struct SwaptionSmileQuote {
    double expiry{};
    double tenor{};
    double strike_offset_bp{};
    double normal_vol_bp{};
};

// The quotes of one (expiry, tenor) cell, strikes ascending.
struct SwaptionSmile {
    double expiry{};
    double tenor{};
    std::vector<double> strike_offset_bp;
    std::vector<double> normal_vol_bp;
};

// Small CSV readers for the market/ fixtures. Lines starting with '#' and blank lines are
// skipped; the first remaining line is a header. Throw std::invalid_argument on a missing
// file or a malformed row (message names the file and line).
// load_par_curve_csv additionally reads one optional directive comment line `# coupon_freq: N`
// (also `# coupon_freq = N`; N an integer in [1, 12]) into ParCurveQuotes::coupon_freq; without it
// the default 2 stays. A malformed value or a repeated directive throws; any other comment, also one
// that merely starts with the word coupon_freq, is skipped.
[[nodiscard]] ParCurveQuotes load_par_curve_csv(const std::string& path);
// Swaption vol grid: the header must start with expiry_years,tenor_years,normal_vol_bp; an optional
// 4th column named `count` is read into SwaptionVolQuote::count, any further columns are ignored.
// Rows whose normal_vol_bp cell is empty or "NA" (a missing grid cell) are skipped; any other
// malformed number throws, as does a file without a quote.
[[nodiscard]] std::vector<SwaptionVolQuote> load_swaption_vols_csv(const std::string& path);
// Swaption smile grid (market/sample_swaption_smiles.csv): the header must start with
// expiry_years,tenor_years,strike_offset_bp,normal_vol_bp; further columns are ignored. Rows whose
// normal_vol_bp cell is empty or "NA" are skipped; any other malformed number throws, as does a file
// without a quote. Rows come back in file order.
[[nodiscard]] std::vector<SwaptionSmileQuote> load_swaption_smiles_csv(const std::string& path);
// Groups smile quotes by (expiry, tenor); cells sorted by expiry then tenor, strikes ascending. Throws
// std::invalid_argument on a repeated strike offset within a cell.
[[nodiscard]] std::vector<SwaptionSmile> group_swaption_smiles(const std::vector<SwaptionSmileQuote>& quotes);

} // namespace rvx::market
