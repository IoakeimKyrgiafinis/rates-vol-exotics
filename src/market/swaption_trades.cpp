#include "rvx/market/swaption_trades.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <istream>
#include <stdexcept>
#include <utility>

namespace rvx::market {

const char* to_string(SwaptionTradeType t) noexcept {
    switch (t) {
    case SwaptionTradeType::Payer: return "payer";
    case SwaptionTradeType::Receiver: return "receiver";
    case SwaptionTradeType::Straddle: return "straddle";
    }
    return "unknown";
}

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t") - a + 1);
}

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> cells;
    std::size_t start = 0;
    while (true) {
        const auto comma = line.find(',', start);
        cells.push_back(trim(line.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return cells;
}

} // namespace

SwaptionTradeType parse_swaption_trade_type(const std::string& s) {
    const std::string v = lower(trim(s));
    if (v == "payer") return SwaptionTradeType::Payer;
    if (v == "receiver") return SwaptionTradeType::Receiver;
    if (v == "straddle") return SwaptionTradeType::Straddle;
    throw std::invalid_argument("unknown option type '" + s + "' (expected payer, receiver or straddle).");
}

std::vector<SwaptionTrade> parse_swaption_trades_csv(std::istream& in, const std::string& source) {
    constexpr std::size_t npos = static_cast<std::size_t>(-1);
    std::size_t c_expiry = npos, c_tenor = npos, c_strike = npos, c_forward = npos, c_vol = npos, c_notional = npos,
                c_type = npos, c_date = npos, c_annuity = npos, c_capped = npos;
    std::vector<SwaptionTrade> out;
    std::string line;
    bool header_seen = false;
    int line_no = 0;
    std::size_t n_cols = 0;
    auto where = [&](int ln) { return source + ":" + std::to_string(ln) + ": "; };
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        auto cells = split(line);
        if (!header_seen) {
            header_seen = true;
            n_cols = cells.size();
            for (std::size_t k = 0; k < cells.size(); ++k) {
                const std::string name = lower(cells[k]);
                if (name == "expiry_years") c_expiry = k;
                else if (name == "tenor_years") c_tenor = k;
                else if (name == "strike") c_strike = k;
                else if (name == "forward") c_forward = k;
                else if (name == "normal_vol_bp") c_vol = k;
                else if (name == "notional") c_notional = k;
                else if (name == "option_type") c_type = k;
                else if (name == "execution_date") c_date = k;
                else if (name == "annuity") c_annuity = k;
                else if (name == "capped") c_capped = k;
            }
            const std::pair<std::size_t, const char*> required[] = {
                {c_expiry, "expiry_years"}, {c_tenor, "tenor_years"}, {c_strike, "strike"},   {c_forward, "forward"},
                {c_vol, "normal_vol_bp"},   {c_notional, "notional"}, {c_type, "option_type"}};
            for (const auto& [col, name] : required)
                if (col == npos) throw std::invalid_argument(where(line_no) + "header lacks the required column " + name + ".");
            continue;
        }
        if (cells.size() != n_cols)
            throw std::invalid_argument(where(line_no) + "expected " + std::to_string(n_cols) + " columns, got " +
                                        std::to_string(cells.size()) + ".");
        auto number = [&](std::size_t col, const char* name) {
            try {
                std::size_t pos = 0;
                const double v = std::stod(cells[col], &pos);
                if (pos != cells[col].size() || !std::isfinite(v)) throw std::invalid_argument("bad");
                return v;
            } catch (const std::exception&) {
                throw std::invalid_argument(where(line_no) + name + " is not a finite number: '" + cells[col] + "'.");
            }
        };
        SwaptionTrade t;
        t.expiry = number(c_expiry, "expiry_years");
        t.tenor = number(c_tenor, "tenor_years");
        t.strike = number(c_strike, "strike");
        t.forward = number(c_forward, "forward");
        t.normal_vol = 1e-4 * number(c_vol, "normal_vol_bp");
        t.notional = number(c_notional, "notional");
        if (!(t.expiry > 0.0)) throw std::invalid_argument(where(line_no) + "expiry_years must be > 0.");
        if (!(t.tenor > 0.0)) throw std::invalid_argument(where(line_no) + "tenor_years must be > 0.");
        if (!(t.normal_vol > 0.0)) throw std::invalid_argument(where(line_no) + "normal_vol_bp must be > 0.");
        if (!(t.notional > 0.0)) throw std::invalid_argument(where(line_no) + "notional must be > 0.");
        try {
            t.type = parse_swaption_trade_type(cells[c_type]);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(where(line_no) + "option_type: " + e.what());
        }
        if (c_date != npos) t.execution_date = cells[c_date];
        if (c_annuity != npos && !cells[c_annuity].empty()) t.annuity = number(c_annuity, "annuity");
        if (c_capped != npos && !cells[c_capped].empty()) {
            const std::string v = lower(cells[c_capped]);
            if (v == "1" || v == "true" || v == "yes") t.capped = true;
            else if (v == "0" || v == "false" || v == "no") t.capped = false;
            else throw std::invalid_argument(where(line_no) + "capped must be 1/0, true/false or yes/no: '" + cells[c_capped] + "'.");
        }
        out.push_back(std::move(t));
    }
    if (!header_seen || out.empty()) throw std::invalid_argument(source + ": no trades in the file.");
    return out;
}

std::vector<SwaptionTrade> load_swaption_trades_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open swaption trades file: " + path);
    return parse_swaption_trades_csv(in, path);
}

} // namespace rvx::market
