#include "rvx/reserve/reserve.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kNegInf = -std::numeric_limits<double>::infinity();

double pos(double x) { return x > 0.0 ? x : 0.0; }

} // namespace

void ReserveOptions::validate() const {
    if (!(k_se >= 0.0) || !std::isfinite(k_se)) bad("ReserveOptions: k_se must be finite and >= 0.");
}

TradeReserve compute_reserve(const ReserveInput& in, const ReserveOptions& options) {
    options.validate();
    if (!std::isfinite(in.quantity)) bad("compute_reserve (" + in.id + "): quantity must be finite.");
    TradeReserve r;
    r.id = in.id;
    r.quantity = in.quantity;
    r.desk_value = in.desk_value;
    for (const auto& v : in.variants) {
        if (!v.in_reserve) continue;
        if (v.admissible) {
            if (v.group != Group::Desk) ++r.n_alternatives;
        } else {
            ++r.n_excluded;
        }
    }
    auto set_zero = [&] {
        r.reserve = r.buffer = r.half_range = 0.0;
        r.attr_kappa = r.attr_factor = r.attr_calibration = r.attr_mc = 0.0;
        r.standalone_kappa = r.standalone_factor = r.standalone_calibration = 0.0;
    };
    if (in.quantity == 0.0) {
        r.defined = true;
        r.flag = "zero quantity";
        set_zero();
        return r;
    }
    if (!in.desk_admissible) {
        r.flag = "the desk model is not admissible";
        return r;
    }
    if (!std::isfinite(in.desk_value)) bad("compute_reserve (" + in.id + "): desk_value must be finite.");
    if (r.n_alternatives == 0) {
        r.flag = "no admissible alternative variant (" + std::to_string(r.n_excluded) + " in-reserve variant(s) inadmissible)";
        return r;
    }

    const double side = in.quantity > 0.0 ? 1.0 : -1.0, aq = std::abs(in.quantity);
    double S = kNegInf, S_a = kNegInf, S_ab = kNegInf, S_fac = kNegInf, S_cal = kNegInf;
    double se_ext = 0.0, vmin = std::numeric_limits<double>::infinity(), vmax = -vmin;
    for (const auto& v : in.variants) {
        if (!v.in_reserve || !v.admissible) continue;
        if (!std::isfinite(v.value) || !(v.se >= 0.0) || !std::isfinite(v.se)) bad("compute_reserve (" + in.id + "): variant " + v.name + " has a non-finite value or s.e.");
        const double adv = side * (in.desk_value - v.value);
        if (adv > S) {
            S = adv;
            se_ext = v.se;
            r.binding_variant = v.name;
        }
        if (v.value < vmin) {
            vmin = v.value;
            r.min_variant = v.name;
        }
        if (v.value > vmax) {
            vmax = v.value;
            r.max_variant = v.name;
        }
        const bool is_desk = v.group == Group::Desk;
        if (is_desk || v.group == Group::KappaBand) S_a = std::max(S_a, adv);
        if (is_desk || v.group == Group::KappaBand || v.group == Group::Factor) S_ab = std::max(S_ab, adv);
        if (is_desk || v.group == Group::Factor) S_fac = std::max(S_fac, adv);
        if (is_desk || v.group == Group::Calibration) S_cal = std::max(S_cal, adv);
    }
    r.defined = true;
    r.min_value = vmin;
    r.max_value = vmax;
    r.shortfall = S;
    const double buffer_unit = S > 0.0 ? options.k_se * se_ext : 0.0;
    r.buffer = aq * buffer_unit;
    r.reserve = aq * (pos(S) + buffer_unit);
    r.half_range = aq * 0.5 * (vmax - vmin);
    r.attr_kappa = aq * pos(S_a);
    r.attr_factor = aq * (pos(S_ab) - pos(S_a));
    r.attr_calibration = aq * (pos(S) - pos(S_ab));
    r.attr_mc = r.buffer;
    r.standalone_kappa = aq * pos(S_a);
    r.standalone_factor = aq * pos(S_fac);
    r.standalone_calibration = aq * pos(S_cal);
    return r;
}

double BookReserve::diversification() const noexcept { return reserve > 0.0 ? 1.0 - reserve_netted / reserve : kNaN; }

BookReserve book_reserve(const std::vector<ReserveInput>& inputs, const std::vector<TradeReserve>& reserves, const ReserveOptions& options) {
    options.validate();
    if (inputs.size() != reserves.size()) bad("book_reserve: inputs and reserves must have the same size.");
    BookReserve b;
    b.n_trades = inputs.size();
    for (std::size_t i = 0; i < reserves.size(); ++i) {
        const TradeReserve& r = reserves[i];
        if (!r.defined) {
            ++b.n_undefined;
            b.undefined_ids.push_back(r.id);
            continue;
        }
        b.reserve += r.reserve;
        b.half_range += r.half_range;
        b.attr_kappa += r.attr_kappa;
        b.attr_factor += r.attr_factor;
        b.attr_calibration += r.attr_calibration;
        b.attr_mc += r.attr_mc;
    }
    b.complete = b.n_undefined == 0;

    // netted alternative: joint variants by name
    struct Acc {
        bool valid{true};
        double shortfall{0.0}, se{0.0};
    };
    std::map<std::string, Acc> joint;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const ReserveInput& in = inputs[i];
        if (!reserves[i].defined || in.quantity == 0.0) continue;
        for (const auto& v : in.variants) {
            if (!v.in_reserve) continue;
            Acc& a = joint[v.name];
            if (!v.admissible || !std::isfinite(v.value)) {
                a.valid = false;
                continue;
            }
            a.shortfall += in.quantity * (in.desk_value - v.value);
            a.se += std::abs(in.quantity) * v.se;
        }
    }
    double best = kNegInf, se_best = 0.0;
    for (const auto& [name, a] : joint) {
        if (!a.valid) continue;
        ++b.n_joint_variants;
        if (a.shortfall > best) {
            best = a.shortfall;
            se_best = a.se;
            b.netted_variant = name;
        }
    }
    b.reserve_netted = b.n_joint_variants == 0 ? 0.0 : pos(best) + (best > 0.0 ? options.k_se * se_best : 0.0);
    return b;
}

ReserveInput make_reserve_input(const TradeValuation& tv, ReserveBasis basis) {
    ReserveInput in;
    in.id = tv.id;
    in.quantity = tv.quantity;
    const VariantValue& d = tv.desk();
    const bool norm = basis == ReserveBasis::Normalised;
    in.desk_admissible = d.admissible && d.priced;
    in.desk_value = norm ? d.normalised : d.raw;
    for (const auto& v : tv.variants) {
        VariantInput vi;
        vi.name = v.name;
        vi.group = v.group;
        vi.admissible = v.admissible && v.priced;
        vi.in_reserve = v.in_reserve;
        vi.value = norm ? v.normalised : v.raw;
        vi.se = norm ? v.normalised_se : v.raw_se;
        vi.reason = v.reason;
        in.variants.push_back(std::move(vi));
    }
    return in;
}

} // namespace rvx::reserve
