#include "rvx/trade/swaption.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvx::trade {

namespace {
[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

// Schedule tolerance shared with vol::swap_forward_annuity: a period ending within 1e-9 of `end` ends there.
constexpr double kScheduleTol = 1e-9;
} // namespace

void FixedLeg::validate() const {
    if (!std::isfinite(start) || !(start >= 0.0)) bad("FixedLeg: start must be finite and >= 0.");
    if (!std::isfinite(end) || !(end > start)) bad("FixedLeg: end must be finite and > start.");
    if (freq < 1) bad("FixedLeg: freq must be >= 1.");
}

std::vector<double> FixedLeg::fixed_leg_dates() const {
    validate();
    const double period = 1.0 / freq;
    std::vector<double> out;
    for (int k = 1;; ++k) {
        double t = start + k * period;
        if (t >= end - kScheduleTol) t = end;
        out.push_back(t);
        if (t == end) break;
    }
    return out;
}

std::vector<double> FixedLeg::fixed_leg_accruals() const {
    const auto d = fixed_leg_dates();
    std::vector<double> tau(d.size());
    double prev = start;
    for (std::size_t i = 0; i < d.size(); ++i) {
        tau[i] = d[i] - prev;
        prev = d[i];
    }
    return tau;
}

LegParRate leg_par_rate(const curve::DiscountCurve& curve, const FixedLeg& leg) {
    const auto d = leg.fixed_leg_dates();
    double annuity = 0.0, prev = leg.start;
    for (double t : d) {
        annuity += (t - prev) * curve.df(t);
        prev = t;
    }
    return {(curve.df(leg.start) - curve.df(leg.end)) / annuity, annuity};
}

double swap_value(const FixedLeg& leg, double strike, bool payer, double p_start, std::span<const double> p_pay) {
    const auto tau = leg.fixed_leg_accruals();
    if (p_pay.size() != tau.size()) bad("swap_value: p_pay needs one discount factor per payment date of the leg.");
    double fixed = 0.0;
    for (std::size_t i = 0; i < tau.size(); ++i) fixed += tau[i] * p_pay[i];
    const double v = p_start - p_pay.back() - strike * fixed;
    return payer ? v : -v;
}

double forward_swap_value(const curve::DiscountCurve& curve, const FixedLeg& leg, double strike, bool payer) {
    const auto d = leg.fixed_leg_dates();
    std::vector<double> p(d.size());
    for (std::size_t i = 0; i < d.size(); ++i) p[i] = curve.df(d[i]);
    return swap_value(leg, strike, payer, curve.df(leg.start), p);
}

void EuropeanSwaption::validate() const {
    leg.validate();
    if (!std::isfinite(expiry) || std::abs(expiry - leg.start) > 1e-12)
        bad("EuropeanSwaption: expiry must equal leg.start (physical settlement into the swap starting at expiry).");
    if (!std::isfinite(strike)) bad("EuropeanSwaption: strike must be finite.");
    if (!std::isfinite(notional) || !(notional > 0.0)) bad("EuropeanSwaption: notional must be finite and > 0.");
}

void BermudanSwaption::validate() const {
    if (exercise_times.empty()) bad("BermudanSwaption: exercise_times must not be empty.");
    for (std::size_t k = 0; k < exercise_times.size(); ++k) {
        const double t = exercise_times[k];
        if (!std::isfinite(t) || !(t > 0.0)) bad("BermudanSwaption: exercise_times[" + std::to_string(k) + "] must be finite and > 0.");
        if (k > 0 && !(t > exercise_times[k - 1]))
            bad("BermudanSwaption: exercise_times must be strictly increasing (index " + std::to_string(k) + ").");
    }
    if (freq < 1) bad("BermudanSwaption: freq must be >= 1.");
    if (!std::isfinite(end) || !(end > exercise_times.back()))
        bad("BermudanSwaption: end must be finite and > the last exercise time.");
    if (!std::isfinite(strike)) bad("BermudanSwaption: strike must be finite.");
    if (!std::isfinite(notional) || !(notional > 0.0)) bad("BermudanSwaption: notional must be finite and > 0.");
    // Every exercise time is T_0 or a fixed-leg date T_j (j < n) of the final swap (exercise_times[0], end, freq).
    const auto dates = FixedLeg{exercise_times.front(), end, freq}.fixed_leg_dates();
    for (std::size_t k = 1; k < exercise_times.size(); ++k) {
        bool on_schedule = false;
        for (std::size_t j = 0; j + 1 < dates.size() && !on_schedule; ++j)
            on_schedule = std::abs(exercise_times[k] - dates[j]) <= kScheduleTol;
        if (!on_schedule)
            bad("BermudanSwaption: exercise_times[" + std::to_string(k) + "] is not a fixed-leg date of the swap that starts at the first exercise time (freq " +
                std::to_string(freq) + ").");
    }
}

FixedLeg BermudanSwaption::leg(std::size_t k) const {
    if (k >= exercise_times.size()) bad("BermudanSwaption::leg: exercise index out of range.");
    return {exercise_times[k], end, freq};
}

EuropeanSwaption BermudanSwaption::coterminal(std::size_t k) const {
    const FixedLeg l = leg(k);
    return {l.start, l, strike, payer, notional};
}

BermudanSwaption make_bermudan_nc(double end, double lockout, int freq, double strike, bool payer, double notional) {
    if (freq < 1) bad("make_bermudan_nc: freq must be >= 1.");
    if (!std::isfinite(lockout) || !(lockout > 0.0)) bad("make_bermudan_nc: lockout must be finite and > 0.");
    if (!std::isfinite(end) || !(end > lockout)) bad("make_bermudan_nc: end must be finite and > lockout.");
    BermudanSwaption b;
    b.end = end;
    b.freq = freq;
    b.strike = strike;
    b.payer = payer;
    b.notional = notional;
    const double period = 1.0 / freq;
    for (int i = 0;; ++i) {
        const double t = lockout + i * period;
        if (t >= end - kScheduleTol) break;
        b.exercise_times.push_back(t);
    }
    b.validate();
    return b;
}

} // namespace rvx::trade
