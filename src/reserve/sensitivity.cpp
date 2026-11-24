#include "rvx/reserve/sensitivity.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

std::string csv_text(std::string s) {
    for (char& c : s)
        if (c == ',' || c == '"' || c == '\n') c = ';';
    return s;
}

} // namespace

DeltaSensitivity delta_sensitivity(const std::vector<Position>& book, const risk::MarketState& state, const ModelSet& models, const std::vector<double>& deltas,
                                   const ValuationOptions& valuation, const ReserveOptions& reserve, const Progress& progress) {
    if (deltas.empty()) bad("delta_sensitivity: the delta list is empty.");
    for (double d : deltas)
        if (!(d >= 0.0) || !std::isfinite(d)) bad("delta_sensitivity: every delta must be finite and >= 0.");
    reserve.validate();
    McCache local;
    DeltaSensitivity out;
    out.deltas = deltas;
    for (const double delta : deltas) {
        if (progress) progress("delta sensitivity: delta = " + std::to_string(delta) + " bp");
        ValuationOptions vo = valuation;
        vo.kappa.delta_bp = delta;
        vo.secondary_rule = true;
        vo.kappa_fixed.reset();
        vo.kappa_shift = 0.0;
        if (!vo.cache) vo.cache = &local;
        const std::vector<TradeValuation> vals = value_book(book, state, models, vo, progress);
        std::vector<ReserveInput> inputs;
        std::vector<TradeReserve> reserves;
        for (const auto& tv : vals) {
            inputs.push_back(make_reserve_input(tv, ReserveBasis::Normalised));
            reserves.push_back(compute_reserve(inputs.back(), reserve));
            const TradeReserve& r = reserves.back();
            DeltaSensitivityRow row;
            row.delta_bp = delta;
            row.trade_id = tv.id;
            row.quantity = tv.quantity;
            row.notional = tv.notional;
            row.defined = r.defined;
            row.flag = r.flag;
            row.reserve = r.defined ? r.reserve : 0.0;
            row.reserve_bp_of_notional = r.defined && tv.quantity != 0.0 ? 1e4 * r.reserve / (std::abs(tv.quantity) * tv.notional) : 0.0;
            row.binding_variant = r.binding_variant;
            row.kappa_star = tv.desk_kappa;
            row.band_lo = tv.band_lo;
            row.band_hi = tv.band_hi;
            row.kappa_flags = tv.kappa_flags;
            row.n_alternatives = r.n_alternatives;
            row.n_excluded = r.n_excluded;
            for (const auto& v : tv.variants) {
                if (!v.in_reserve) continue;
                if (v.secondary_excluded) ++row.n_secondary_excluded;
                if (v.admissible && v.priced && v.group != Group::Desk) row.admitted.push_back(v.name);
            }
            out.rows.push_back(std::move(row));
        }
        const BookReserve bk = book_reserve(inputs, reserves, reserve);
        out.books.push_back({delta, bk.reserve, bk.reserve_netted, bk.n_undefined});
    }
    return out;
}

void write_delta_sensitivity_csv(const DeltaSensitivity& s, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("write_delta_sensitivity_csv: cannot write " + path);
    std::fprintf(f, "delta_bp,trade_id,quantity,defined,flag,reserve,reserve_bp_of_notional,binding_variant,kappa_star,band_lo,band_hi,kappa_flags,n_alternatives,n_excluded,"
                    "n_secondary_excluded,admitted_variants,reserve_netted\n");
    for (const auto& r : s.rows) {
        std::string names;
        for (const auto& n : r.admitted) names += (names.empty() ? "" : ";") + n;
        std::fprintf(f, "%g,%s,%g,%d,%s,%.4f,%.6f,%s,%.8g,%.8g,%.8g,%s,%zu,%zu,%zu,%s,\n", r.delta_bp, csv_text(r.trade_id).c_str(), r.quantity, r.defined ? 1 : 0, csv_text(r.flag).c_str(),
                     r.reserve, r.reserve_bp_of_notional, r.binding_variant.c_str(), r.kappa_star, r.band_lo, r.band_hi, csv_text(r.kappa_flags).c_str(), r.n_alternatives, r.n_excluded,
                     r.n_secondary_excluded, names.c_str());
    }
    for (const auto& b : s.books)
        std::fprintf(f, "%g,BOOK,,%d,,%.4f,,,,,,,,,,,%.4f\n", b.delta_bp, b.n_undefined == 0 ? 1 : 0, b.reserve, b.reserve_netted);
    std::fclose(f);
}

} // namespace rvx::reserve
