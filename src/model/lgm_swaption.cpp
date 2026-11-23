#include "rvx/model/lgm_swaption.hpp"

#include "rvx/math/normal.hpp"
#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rvx::model {

LgmSwaptionPricer::LgmSwaptionPricer(const curve::DiscountCurve& curve, double kappa, const trade::EuropeanSwaption& swaption)
    : swaption_(swaption) {
    swaption_.validate();
    if (!std::isfinite(kappa)) throw std::invalid_argument("LgmSwaptionPricer: kappa must be finite.");
    if (curve.empty()) throw std::invalid_argument("LgmSwaptionPricer: discount curve is empty.");
    if (!(swaption_.strike >= 0.0)) throw std::invalid_argument("LgmSwaptionPricer: strike must be >= 0.");
    const auto dates = swaption_.leg.fixed_leg_dates();
    const auto tau = swaption_.leg.fixed_leg_accruals();
    const std::size_t n = dates.size();
    s_.resize(n + 1);
    h_.resize(n + 1);
    const double d0 = curve.df(swaption_.leg.start);
    s_[0] = d0;
    h_[0] = lgm_H(kappa, swaption_.leg.start);
    double annuity = 0.0;
    for (std::size_t i = 1; i <= n; ++i) {
        const double di = curve.df(dates[i - 1]);
        s_[i] = -swaption_.strike * tau[i - 1] * di;
        h_[i] = lgm_H(kappa, dates[i - 1]);
        annuity += tau[i - 1] * di;
    }
    const double dn = curve.df(dates[n - 1]);
    s_[n] -= dn;
    annuity_ = annuity;
    forward_ = (d0 - dn) / annuity;
    forward_value_ = 0.0;
    for (double s : s_) forward_value_ += s;
    q_.resize(n);
    dh_.resize(n);
    e_.resize(n);
    for (std::size_t i = 1; i <= n; ++i) {
        q_[i - 1] = s_[i] / s_[0];
        dh_[i - 1] = h_[i] - h_[0];
        e_[i - 1] = 0.5 * (h_[i] * h_[i] - h_[0] * h_[0]);
    }
}

double LgmSwaptionPricer::boundary(double zeta_e) const {
    if (!std::isfinite(zeta_e) || zeta_e < 0.0) throw std::invalid_argument("LgmSwaptionPricer: zeta_e must be finite and >= 0.");
    if (zeta_e == 0.0) return 0.0;
    const double sd = std::sqrt(zeta_e);
    const std::size_t n = q_.size();
    // h(x) = 1 + sum q_i exp(-dh_i x - e_i zeta), concave increasing with q_i <= 0; an overflowing term gives -inf (left of the root).
    auto eval = [&](double x, double& h, double& dh) {
        h = 1.0;
        dh = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double t = q_[i] * std::exp(-dh_[i] * x - e_[i] * zeta_e);
            h += t;
            dh -= t * dh_[i];
        }
    };
    double lo = -40.0 * sd, hi = 40.0 * sd, h = 0.0, dh = 0.0;
    eval(lo, h, dh);
    if (!(h < 0.0) && !std::isnan(h)) return lo; // h(lo) >= 0: the root is below the window
    eval(hi, h, dh);
    if (!(h > 0.0)) return hi; // h(hi) <= 0: the root is above the window
    // Safeguarded Newton (rtsafe rule): take the Newton step only when it lands inside the bracket AND shrinks the
    // step by at least half compared with the step before last; otherwise bisect. Without the second test, Newton from
    // the flat side of a very steep h (large H_n sqrt(zeta), negative kappa) crawls by ~1/dh_max per iteration and the
    // iteration cap was hit with an unconverged root (review finding Phase 2 M1). Bisection alone needs ~50 halvings
    // of the 80-sd window to reach 1e-13 sd, so 200 iterations always suffice.
    double x = std::clamp(0.0, lo, hi);
    double dx_old = hi - lo, dx = dx_old;
    for (int it = 0; it < 200; ++it) {
        eval(x, h, dh);
        if (std::isnan(h) || h < 0.0) lo = x;
        else if (h > 0.0) hi = x;
        else return x;
        const bool newton_ok = dh > 0.0 && std::isfinite(dh) && std::isfinite(h) && std::abs(2.0 * h) < std::abs(dx_old * dh);
        double xn = newton_ok ? x - h / dh : 0.5 * (lo + hi);
        if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
        dx_old = dx;
        dx = xn - x;
        if (std::abs(dx) <= 1e-13 * sd || hi - lo <= 1e-13 * sd) return xn; // price is second order in the root error
        x = xn;
    }
    throw std::runtime_error("LgmSwaptionPricer::boundary: root not converged in 200 iterations.");
}

double LgmSwaptionPricer::value(double zeta_e, bool payer) const {
    if (!std::isfinite(zeta_e) || zeta_e < 0.0) throw std::invalid_argument("LgmSwaptionPricer: zeta_e must be finite and >= 0.");
    if (zeta_e == 0.0) return payer ? std::max(forward_value_, 0.0) : std::max(-forward_value_, 0.0);
    const double sd = std::sqrt(zeta_e);
    const double xs = boundary(zeta_e);
    double sum = 0.0;
    for (std::size_t i = 0; i < s_.size(); ++i) {
        const double d = (xs + h_[i] * zeta_e) / sd;
        sum += s_[i] * math::norm_cdf(payer ? -d : d);
    }
    return payer ? sum : -sum;
}

double lgm_european_price(const LgmModel& model, const trade::EuropeanSwaption& swaption) {
    const LgmSwaptionPricer p(model.curve(), model.kappa(), swaption);
    return p.price(model.zeta(swaption.expiry));
}

double lgm_european_implied_vol(const LgmModel& model, const trade::EuropeanSwaption& swaption) {
    const LgmSwaptionPricer p(model.curve(), model.kappa(), swaption);
    const double unit = p.value(model.zeta(swaption.expiry), swaption.payer);
    return bachelier_implied_vol(unit, p.forward(), swaption.strike, swaption.expiry, p.annuity(), swaption.payer);
}

} // namespace rvx::model
