#include "rvx/market/market_data.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rvx::market {

namespace {

std::vector<std::vector<double>> read_numeric_csv(const std::string& path, std::size_t n_cols) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open market data file: " + path);
    std::vector<std::vector<double>> rows;
    std::string line;
    bool header_seen = false;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        if (!header_seen) {
            header_seen = true;
            continue;
        }
        std::vector<double> row;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) {
            try {
                std::size_t pos = 0;
                row.push_back(std::stod(cell, &pos));
                if (cell.find_first_not_of(" \t", pos) != std::string::npos) throw std::invalid_argument("trailing");
            } catch (const std::exception&) {
                throw std::invalid_argument(path + ":" + std::to_string(line_no) + ": not a number: '" + cell + "'");
            }
        }
        if (row.size() != n_cols)
            throw std::invalid_argument(path + ":" + std::to_string(line_no) + ": expected " +
                                        std::to_string(n_cols) + " columns.");
        rows.push_back(std::move(row));
    }
    if (rows.empty()) throw std::invalid_argument("No data rows in market data file: " + path);
    return rows;
}

} // namespace

namespace {

// The `# coupon_freq: N` (or `= N`) directive of a par curve CSV, or `fallback` when the file has none.
int scan_coupon_freq(const std::string& path, int fallback) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open market data file: " + path);
    const auto strip = [](const std::string& s) {
        const auto a = s.find_first_not_of(" \t");
        if (a == std::string::npos) return std::string();
        return s.substr(a, s.find_last_not_of(" \t") - a + 1);
    };
    const std::string key = "coupon_freq";
    int found = fallback;
    int found_line = 0;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] != '#') continue;
        const std::string body = strip(line.substr(first + 1));
        if (body.compare(0, key.size(), key) != 0) continue;
        std::string rest = strip(body.substr(key.size()));
        if (rest.empty() || (rest[0] != ':' && rest[0] != '=')) continue; // free text that merely starts with the word
        rest = strip(rest.substr(1));
        const auto where = path + ":" + std::to_string(line_no) + ": ";
        int value = 0;
        try {
            std::size_t pos = 0;
            value = std::stoi(rest, &pos);
            if (pos != rest.size()) throw std::invalid_argument("trailing");
        } catch (const std::exception&) {
            throw std::invalid_argument(where + "coupon_freq must be an integer in [1, 12]: '" + rest + "'");
        }
        if (value < 1 || value > 12)
            throw std::invalid_argument(where + "coupon_freq must be an integer in [1, 12]: '" + rest + "'");
        if (found_line != 0)
            throw std::invalid_argument(where + "coupon_freq is given twice (first on line " + std::to_string(found_line) + ")");
        found = value;
        found_line = line_no;
    }
    return found;
}

} // namespace

ParCurveQuotes load_par_curve_csv(const std::string& path) {
    ParCurveQuotes q;
    for (const auto& r : read_numeric_csv(path, 2)) {
        q.tenors.push_back(r[0]);
        q.par_yields.push_back(r[1]);
    }
    q.coupon_freq = scan_coupon_freq(path, q.coupon_freq);
    return q;
}

namespace {

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cells;
    std::size_t start = 0;
    while (true) {
        const auto comma = line.find(',', start);
        cells.push_back(line.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return cells;
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t") - a + 1);
}

double parse_number(const std::string& cell, const std::string& path, int line_no) {
    try {
        std::size_t pos = 0;
        const double v = std::stod(cell, &pos);
        if (cell.find_first_not_of(" \t", pos) != std::string::npos) throw std::invalid_argument("trailing");
        return v;
    } catch (const std::exception&) {
        throw std::invalid_argument(path + ":" + std::to_string(line_no) + ": not a number: '" + cell + "'");
    }
}

} // namespace

std::vector<SwaptionVolQuote> load_swaption_vols_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open market data file: " + path);
    std::vector<SwaptionVolQuote> out;
    std::string line;
    bool header_seen = false;
    bool has_count = false;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        auto cells = split_csv_line(line);
        for (auto& c : cells) c = trim(c);
        if (!header_seen) {
            header_seen = true;
            if (cells.size() < 3 || cells[0] != "expiry_years" || cells[1] != "tenor_years" ||
                cells[2] != "normal_vol_bp")
                throw std::invalid_argument(path + ":" + std::to_string(line_no) +
                                            ": header must start with expiry_years,tenor_years,normal_vol_bp");
            has_count = cells.size() >= 4 && cells[3] == "count";
            continue;
        }
        if (cells.size() < 3)
            throw std::invalid_argument(path + ":" + std::to_string(line_no) + ": expected at least 3 columns.");
        SwaptionVolQuote q;
        q.expiry = parse_number(cells[0], path, line_no);
        q.tenor = parse_number(cells[1], path, line_no);
        if (cells[2].empty() || cells[2] == "NA") continue; // missing grid cell
        q.normal_vol_bp = parse_number(cells[2], path, line_no);
        if (has_count && cells.size() >= 4 && !cells[3].empty()) {
            const double c = parse_number(cells[3], path, line_no);
            if (c < 0.0 || c != std::floor(c))
                throw std::invalid_argument(path + ":" + std::to_string(line_no) + ": count must be a non-negative integer: '" +
                                            cells[3] + "'");
            q.count = static_cast<int>(c);
        }
        out.push_back(q);
    }
    if (!header_seen || out.empty()) throw std::invalid_argument("No data rows in market data file: " + path);
    return out;
}

std::vector<SwaptionSmileQuote> load_swaption_smiles_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open market data file: " + path);
    std::vector<SwaptionSmileQuote> out;
    std::string line;
    bool header_seen = false;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        auto cells = split_csv_line(line);
        for (auto& c : cells) c = trim(c);
        if (!header_seen) {
            header_seen = true;
            if (cells.size() < 4 || cells[0] != "expiry_years" || cells[1] != "tenor_years" ||
                cells[2] != "strike_offset_bp" || cells[3] != "normal_vol_bp")
                throw std::invalid_argument(path + ":" + std::to_string(line_no) +
                                            ": header must start with expiry_years,tenor_years,strike_offset_bp,normal_vol_bp");
            continue;
        }
        if (cells.size() < 4)
            throw std::invalid_argument(path + ":" + std::to_string(line_no) + ": expected at least 4 columns.");
        SwaptionSmileQuote q;
        q.expiry = parse_number(cells[0], path, line_no);
        q.tenor = parse_number(cells[1], path, line_no);
        q.strike_offset_bp = parse_number(cells[2], path, line_no);
        if (cells[3].empty() || cells[3] == "NA") continue; // missing quote
        q.normal_vol_bp = parse_number(cells[3], path, line_no);
        out.push_back(q);
    }
    if (!header_seen || out.empty()) throw std::invalid_argument("No data rows in market data file: " + path);
    return out;
}

std::vector<SwaptionSmile> group_swaption_smiles(const std::vector<SwaptionSmileQuote>& quotes) {
    std::vector<SwaptionSmileQuote> sorted = quotes;
    std::stable_sort(sorted.begin(), sorted.end(), [](const SwaptionSmileQuote& a, const SwaptionSmileQuote& b) {
        if (a.expiry != b.expiry) return a.expiry < b.expiry;
        if (a.tenor != b.tenor) return a.tenor < b.tenor;
        return a.strike_offset_bp < b.strike_offset_bp;
    });
    std::vector<SwaptionSmile> cells;
    for (const auto& q : sorted) {
        if (cells.empty() || cells.back().expiry != q.expiry || cells.back().tenor != q.tenor) {
            cells.push_back({q.expiry, q.tenor, {}, {}});
        } else if (cells.back().strike_offset_bp.back() == q.strike_offset_bp) {
            throw std::invalid_argument("group_swaption_smiles: repeated strike offset " + std::to_string(q.strike_offset_bp) +
                                        " bp in the " + std::to_string(q.expiry) + "y x " + std::to_string(q.tenor) + "y cell.");
        }
        cells.back().strike_offset_bp.push_back(q.strike_offset_bp);
        cells.back().normal_vol_bp.push_back(q.normal_vol_bp);
    }
    return cells;
}

} // namespace rvx::market
