#include "rvx/reserve/limits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

std::string csv_text(std::string s) {
    for (char& c : s)
        if (c == ',' || c == '"' || c == '\n') c = ';';
    return s;
}

std::string num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

std::string label(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", v);
    return buf;
}

} // namespace

void LimitOptions::validate() const {
    if (!(score_threshold_bp > 0.0) || !std::isfinite(score_threshold_bp)) bad("LimitOptions: score_threshold_bp must be finite and > 0.");
    if (!(reserve_budget > 0.0) || !std::isfinite(reserve_budget)) bad("LimitOptions: reserve_budget must be finite and > 0.");
    if (top_n == 0) bad("LimitOptions: top_n must be > 0.");
}

void StructureGridOptions::validate() const {
    if (maturities.empty()) bad("StructureGridOptions: maturities must not be empty.");
    if (lockouts.empty()) bad("StructureGridOptions: lockouts must not be empty.");
    for (double m : maturities)
        if (!(m > 0.0) || !std::isfinite(m)) bad("StructureGridOptions: maturities must be finite and > 0.");
    for (double l : lockouts)
        if (!(l > 0.0) || !std::isfinite(l)) bad("StructureGridOptions: lockouts must be finite and > 0.");
    if (freq < 1) bad("StructureGridOptions: freq must be >= 1.");
}

double model_risk_score_bp(double reserve_position, double quantity, double vega_per_bp_per_unit) {
    if (!std::isfinite(reserve_position)) return kNaN;
    if (reserve_position == 0.0) return 0.0;
    const double vega = std::abs(quantity * vega_per_bp_per_unit);
    if (!std::isfinite(vega)) return kNaN;
    return vega > 0.0 ? reserve_position / vega : kInf;
}

std::vector<TradeLimit> trade_limits(const std::vector<TradeValuation>& valuations, const std::vector<TradeReserve>& normalised, const LimitOptions& options) {
    options.validate();
    if (valuations.size() != normalised.size()) bad("trade_limits: valuations and reserves must have the same size.");
    std::vector<TradeLimit> out;
    for (std::size_t i = 0; i < valuations.size(); ++i) {
        TradeLimit t;
        t.id = valuations[i].id;
        t.defined = normalised[i].defined;
        t.reserve = normalised[i].reserve;
        t.vega_per_bp = valuations[i].desk_vega_per_bp;
        if (t.defined) {
            t.score_bp = model_risk_score_bp(t.reserve, valuations[i].quantity, t.vega_per_bp);
            t.above_threshold = t.score_bp > options.score_threshold_bp;
        }
        out.push_back(std::move(t));
    }
    return out;
}

BookLimits book_limits(const std::vector<TradeValuation>& valuations, const std::vector<TradeReserve>& normalised, const std::vector<TradeLimit>& limits,
                       const LimitOptions& options) {
    options.validate();
    if (valuations.size() != normalised.size() || valuations.size() != limits.size()) bad("book_limits: valuations, reserves and limits must have the same size.");
    BookLimits b;
    std::vector<std::pair<double, std::string>> sizes;
    for (std::size_t i = 0; i < valuations.size(); ++i) {
        const TradeValuation& tv = valuations[i];
        const double pv = tv.quantity * tv.desk().raw;
        b.pv_net += pv;
        b.pv_gross += std::abs(pv);
        b.vega += tv.quantity * tv.desk_vega_per_bp;
        if (limits[i].above_threshold) ++b.n_flagged;
        if (!normalised[i].defined) {
            ++b.n_undefined;
            continue;
        }
        b.reserve += normalised[i].reserve;
        sizes.push_back({normalised[i].reserve, tv.id});
    }
    if (b.pv_net != 0.0) b.reserve_over_pv_net = b.reserve / std::abs(b.pv_net);
    if (b.pv_gross != 0.0) b.reserve_over_pv_gross = b.reserve / b.pv_gross;
    if (std::isfinite(b.vega)) b.reserve_over_vega_bp = b.vega != 0.0 ? b.reserve / std::abs(b.vega) : (b.reserve > 0.0 ? kInf : 0.0);
    std::stable_sort(sizes.begin(), sizes.end(), [](const auto& a, const auto& c) { return a.first > c.first; });
    double top = 0.0;
    for (std::size_t k = 0; k < std::min(options.top_n, sizes.size()); ++k) {
        top += sizes[k].first;
        b.top_ids.push_back(sizes[k].second);
    }
    if (b.reserve > 0.0) b.top_share = top / b.reserve;
    return b;
}

std::vector<StructureRow> structure_limits(const risk::MarketState& state, const ModelSet& models, const ValuationOptions& valuation, const ReserveOptions& reserve,
                                           const LimitOptions& limits, const StructureGridOptions& grid, const Progress& progress, std::vector<TradeValuation>* valuations) {
    grid.validate();
    limits.validate();
    reserve.validate();
    std::vector<StructureRow> rows;
    for (double maturity : grid.maturities)
        for (double lockout : grid.lockouts) {
            if (!(lockout < maturity)) continue;
            const double atm = trade::leg_par_rate(state.curve(), trade::FixedLeg{lockout, maturity, grid.freq}).forward;
            for (const bool payer : {true, false}) {
                const trade::BermudanSwaption b = trade::make_bermudan_nc(maturity, lockout, grid.freq, atm, payer, 1.0);
                const std::string id = label(maturity) + "nc" + label(lockout) + (payer ? " payer" : " receiver");
                if (progress) progress("structure " + id);
                TradeValuation tv = value_trade(Position{id, risk::Trade(b), 1.0}, state, models, valuation, progress);
                attach_divergence(tv, desk_parallel_vega(state, tv, models));
                for (const bool is_long : {true, false}) {
                    ReserveInput in_n = make_reserve_input(tv, ReserveBasis::Normalised), in_r = make_reserve_input(tv, ReserveBasis::Raw);
                    in_n.quantity = in_r.quantity = is_long ? 1.0 : -1.0;
                    const TradeReserve rn = compute_reserve(in_n, reserve), rr = compute_reserve(in_r, reserve);
                    StructureRow row;
                    row.maturity = maturity;
                    row.lockout = lockout;
                    row.payer = payer;
                    row.long_position = is_long;
                    row.id = id;
                    row.strike = b.strike;
                    row.kappa_star = tv.desk_kappa;
                    row.band_lo = tv.band_lo;
                    row.band_hi = tv.band_hi;
                    row.kappa_flags = tv.kappa_flags;
                    row.n_alternatives = rn.n_alternatives;
                    row.n_excluded = rn.n_excluded;
                    row.defined = rn.defined;
                    row.flag = rn.flag;
                    row.desk_price_bp = 1e4 * tv.desk().raw;
                    row.vega_per_bp = tv.desk_vega_per_bp;
                    row.binding_variant = rn.binding_variant;
                    if (rn.defined) {
                        row.reserve_bp = 1e4 * rn.reserve;
                        row.half_range_bp = 1e4 * rn.half_range;
                        row.score_bp = model_risk_score_bp(rn.reserve, 1.0, tv.desk_vega_per_bp);
                        row.max_notional = rn.reserve > 0.0 ? limits.reserve_budget / rn.reserve : kInf;
                        row.attr_kappa_bp = 1e4 * rn.attr_kappa;
                        row.attr_factor_bp = 1e4 * rn.attr_factor;
                        row.attr_calibration_bp = 1e4 * rn.attr_calibration;
                        row.attr_mc_bp = 1e4 * rn.attr_mc;
                    }
                    if (rr.defined) row.raw_reserve_bp = 1e4 * rr.reserve;
                    rows.push_back(std::move(row));
                }
                if (valuations) valuations->push_back(std::move(tv));
            }
        }
    return rows;
}

void write_trades_csv(const std::string& path, const std::vector<TradeValuation>& valuations, const std::vector<TradeReserve>& normalised, const std::vector<TradeReserve>& raw,
                      const std::vector<TradeLimit>& limits) {
    if (valuations.size() != normalised.size() || valuations.size() != raw.size() || valuations.size() != limits.size())
        bad("write_trades_csv: valuations, reserves and limits must have the same size.");
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_trades_csv: cannot write " + path);
    std::fprintf(f, "trade_id,description,quantity,notional,desk_kappa,band_lo,band_hi,desk_price,desk_vega_per_bp,defined,flag,reserve,reserve_bp_of_notional,half_range,raw_reserve,"
                    "raw_half_range,binding_variant,min_variant,max_variant,n_alternatives,n_excluded,attr_kappa,attr_factor,attr_calibration,attr_mc,standalone_kappa,"
                    "standalone_factor,standalone_calibration,score_bp,above_threshold,kappa_star,kappa_rmse_star_bp,kappa_flags,secondary_reference_bp,n_secondary_excluded\n");
    for (std::size_t i = 0; i < valuations.size(); ++i) {
        const TradeValuation& tv = valuations[i];
        const TradeReserve &n = normalised[i], &r = raw[i];
        const double bp = 1e4 / (std::abs(tv.quantity) * tv.notional);
        std::size_t n_sec_excluded = 0;
        for (const auto& v : tv.variants)
            if (v.in_reserve && v.secondary_excluded) ++n_sec_excluded;
        std::fprintf(f, "%s,%s,%g,%.0f,%.8g,%.8g,%.8g,%.4f,%.4f,%d,%s,%.4f,%.6f,%.4f,%.4f,%.4f,%s,%s,%s,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%d,%.8g,%.6f,%s,%.6f,%zu\n", csv_text(tv.id).c_str(),
                     csv_text(tv.description).c_str(), tv.quantity, tv.notional, tv.desk_kappa, tv.band_lo, tv.band_hi, tv.desk().raw, tv.desk_vega_per_bp, n.defined ? 1 : 0,
                     csv_text(n.flag).c_str(), n.reserve, bp * n.reserve, n.half_range, r.reserve, r.half_range, n.binding_variant.c_str(), n.min_variant.c_str(),
                     n.max_variant.c_str(), n.n_alternatives, n.n_excluded, n.attr_kappa, n.attr_factor, n.attr_calibration, n.attr_mc, n.standalone_kappa, n.standalone_factor,
                     n.standalone_calibration, num(limits[i].score_bp).c_str(), limits[i].above_threshold ? 1 : 0, tv.has_kappa_fit ? tv.kappa.kappa_star : kNaN,
                     tv.has_kappa_fit ? tv.kappa.rmse_star_bp : kNaN, csv_text(tv.kappa_flags).c_str(), tv.secondary_reference_bp, n_sec_excluded);
    }
    std::fclose(f);
}

void write_book_csv(const std::string& path, const BookReserve& book, const BookReserve& raw_book, const BookLimits& limits) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_book_csv: cannot write " + path);
    std::fprintf(f, "metric,value\n");
    auto row = [&](const char* k, double v) { std::fprintf(f, "%s,%s\n", k, num(v).c_str()); };
    row("n_trades", static_cast<double>(book.n_trades));
    row("n_undefined", static_cast<double>(book.n_undefined));
    row("reserve_sum", book.reserve);
    row("reserve_netted", book.reserve_netted);
    row("diversification", book.diversification());
    row("n_joint_variants", static_cast<double>(book.n_joint_variants));
    row("half_range_sum", book.half_range);
    row("raw_reserve_sum", raw_book.reserve);
    row("raw_reserve_netted", raw_book.reserve_netted);
    row("attr_kappa", book.attr_kappa);
    row("attr_factor", book.attr_factor);
    row("attr_calibration", book.attr_calibration);
    row("attr_mc", book.attr_mc);
    row("pv_net", limits.pv_net);
    row("pv_gross", limits.pv_gross);
    row("vega_per_bp", limits.vega);
    row("reserve_over_pv_net", limits.reserve_over_pv_net);
    row("reserve_over_pv_gross", limits.reserve_over_pv_gross);
    row("reserve_over_vega_bp", limits.reserve_over_vega_bp);
    row("top_share", limits.top_share);
    row("n_flagged", static_cast<double>(limits.n_flagged));
    std::fprintf(f, "netted_variant,%s\n", book.netted_variant.c_str());
    std::string ids;
    for (const auto& id : limits.top_ids) ids += (ids.empty() ? "" : "; ") + csv_text(id);
    std::fprintf(f, "top_ids,%s\n", ids.c_str());
    std::fclose(f);
}

void write_structures_csv(const std::string& path, const std::vector<StructureRow>& rows) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_structures_csv: cannot write " + path);
    std::fprintf(f, "structure,maturity,lockout,side,position,strike_pct,kappa_star,band_lo,band_hi,defined,flag,desk_price_bp,reserve_bp,half_range_bp,raw_reserve_bp,vega_per_bp,score_bp,"
                    "max_notional,binding_variant,attr_kappa_bp,attr_factor_bp,attr_calibration_bp,attr_mc_bp,kappa_flags,n_alternatives,n_excluded\n");
    for (const auto& r : rows)
        std::fprintf(f, "%s,%g,%g,%s,%s,%.6f,%.6f,%.6f,%.6f,%d,%s,%.4f,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%zu,%zu\n", r.id.c_str(), r.maturity, r.lockout, r.payer ? "payer" : "receiver",
                     r.long_position ? "long" : "short", 100.0 * r.strike, r.kappa_star, r.band_lo, r.band_hi, r.defined ? 1 : 0, csv_text(r.flag).c_str(), r.desk_price_bp,
                     num(r.reserve_bp).c_str(), num(r.half_range_bp).c_str(), num(r.raw_reserve_bp).c_str(), num(r.vega_per_bp).c_str(), num(r.score_bp).c_str(),
                     num(r.max_notional).c_str(), r.binding_variant.c_str(), num(r.attr_kappa_bp).c_str(), num(r.attr_factor_bp).c_str(), num(r.attr_calibration_bp).c_str(),
                     num(r.attr_mc_bp).c_str(), csv_text(r.kappa_flags).c_str(), r.n_alternatives, r.n_excluded);
    std::fclose(f);
}

} // namespace rvx::reserve
