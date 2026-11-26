#include "rvx/model/bachelier.hpp"

#include "rvx/math/normal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace rvx::model {

namespace {
constexpr double kLogSqrt2Pi = 0.91893853320467274178; // ln sqrt(2 pi)

// psi(d) = 1 - d Phi(-d) / phi(d), so that the OTM time value is s phi(d) psi(d), d = m / s >= 0.
// For d <= 2 directly (cancellation costs ~ 10 eps). For d > 2 from Laplace's continued fraction
// of the Mills ratio, Phi(-d)/phi(d) = 1/(d + 1/(d + 2/(d + 3/(d + ...)))): with
// Q1 = 1/(d + 2/(d + 3/(d + ...))) one gets psi = Q1 / (d + Q1) without cancellation.
// 120 levels give full double precision for d >= 2 (checked against long-double erfc).
double psi(double d) {
    if (d <= 2.0) return 1.0 - d * math::norm_cdf(-d) / math::norm_pdf(d);
    double q = 0.0;
    for (int k = 120; k >= 1; --k) q = 1.0 / (d + (k + 1) * q);
    return q / (d + q);
}

// log of the OTM time value f(s) = s phi(m/s) psi(m/s).
double log_time_value(double s, double m) {
    const double d = m / s;
    return std::log(s) - 0.5 * d * d - kLogSqrt2Pi + std::log(psi(d));
}
} // namespace

double bachelier_price(double F, double K, double T, double sigma, double annuity, bool is_call) {
    if (!std::isfinite(F) || !std::isfinite(K)) throw std::invalid_argument("bachelier_price: F and K must be finite.");
    if (!(T >= 0.0)) throw std::invalid_argument("bachelier_price: T must be >= 0.");
    if (!(sigma >= 0.0)) throw std::invalid_argument("bachelier_price: sigma must be >= 0.");
    if (!(annuity > 0.0)) throw std::invalid_argument("bachelier_price: annuity must be > 0.");
    const double omega = is_call ? 1.0 : -1.0;
    const double s = sigma * std::sqrt(T);
    const double intrinsic = std::max(omega * (F - K), 0.0);
    if (s == 0.0) return annuity * intrinsic;
    const double m = std::abs(F - K);
    // Price = A (intrinsic + OTM time value); the time value is symmetric in F - K.
    const double tv = s * math::norm_pdf(m / s) * psi(m / s);
    return annuity * (intrinsic + tv);
}

double bachelier_implied_vol(double price, double F, double K, double T, double annuity, bool is_call) noexcept {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(price) || !std::isfinite(F) || !std::isfinite(K) || !(T > 0.0) || !(annuity > 0.0) ||
        !std::isfinite(annuity))
        return nan;
    const double omega = is_call ? 1.0 : -1.0;
    const double v = price / annuity;
    const double intrinsic = std::max(omega * (F - K), 0.0);
    const double tv = v - intrinsic;
    const double scale = std::max(std::abs(v), std::abs(F - K)) + 1e-300;
    if (tv < -4.0 * std::numeric_limits<double>::epsilon() * scale) return nan; // below intrinsic
    if (tv <= 0.0) return 0.0;
    const double m = std::abs(F - K);
    const double sqrt2pi = std::sqrt(2.0 * std::numbers::pi);
    if (m == 0.0) return tv * sqrt2pi / std::sqrt(T);

    // f(s) <= s / sqrt(2 pi) and f(s) >= s / sqrt(2 pi) - m / 2 bracket the root.
    double lo = tv * sqrt2pi, hi = sqrt2pi * (tv + 0.5 * m);
    const double target = std::log(tv);
    double s = hi;
    for (int it = 0; it < 200; ++it) {
        const double g = log_time_value(s, m) - target;
        if (g > 0.0) hi = s; else lo = s;
        if (g == 0.0) break;
        // d(ln f)/ds = phi(d) / f = 1 / (s psi(d))
        double sn = s - g * s * psi(m / s);
        if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);
        const bool done = std::abs(sn - s) <= 1e-15 * s || (hi - lo) <= 1e-15 * hi;
        s = sn;
        if (done) break;
    }
    return s / std::sqrt(T);
}

} // namespace rvx::model
