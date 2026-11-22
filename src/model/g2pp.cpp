#include "rvx/model/g2pp.hpp"

#include "rvx/math/normal.hpp"
#include "rvx/math/quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvx::model {

void G2ppParams::validate() const {
    auto pos = [](double v, const char* name) {
        if (!std::isfinite(v) || !(v > 0.0))
            throw std::invalid_argument(std::string("G2ppParams: ") + name + " must be finite and > 0.");
    };
    pos(a, "a");
    pos(b, "b");
    pos(sigma, "sigma");
    pos(eta, "eta");
    if (!std::isfinite(rho) || !(std::abs(rho) < 1.0))
        throw std::invalid_argument("G2ppParams: rho must satisfy |rho| < 1.");
    if (std::abs(a - b) < 1e-8)
        throw std::invalid_argument("G2ppParams: a and b must differ by at least 1e-8 (a == b degenerates to one factor).");
}

// ---------------------------------------------------------------------------------------------
// Integrals of B:  C(p,q,tau) = int_0^tau B(p,u) B(q,u) du,  E(p,q,tau) = int_0^tau e^{-pu} B(q,u) du.
//
// Closed forms  C = (tau - B_p - B_q + B_{p+q}) / (p q)  and  E = (B_p - B_{p+q}) / q  cancel
// catastrophically whenever a rate times tau is small (B_q -> tau, B_p - B_{p+q} -> 0), and for
// rates near underflow they return garbage. Three regimes, each accurate to ~1e-14 relative:
//  1. (p + q) tau <= 1: Taylor series in u of the integrand with coefficients built by positive
//     recursions (see g2_C / g2_E), truncated at 1e-17 relative.
//  2. the relevant small rate s has s tau < 2 (the other may be anything): expand only the small
//     rate's factor, using
//        B_l - B_{l+s} = s I(l, s, tau),  I(l, s, tau) = int_0^tau e^{-lu} u phi1(s u) du,
//        tau - B_s     = s tau^2 phi2(s tau),
//     so  E(p, q) = I(p, q)  (q small)  and  C = [tau^2 phi2(s tau) - I(l, s, tau)] / l
//     with s = min(p,q), l = max(p,q). The factor s cancels analytically, so s may be 1e-300.
//     I = sum_k (-s)^k / (k+1)! J_{k+1}(l, tau) with J_m = int_0^tau u^m e^{-lu} du (adaptive
//     number of terms, at most 30: 2^30/31! ~ 1e-25). In C the subtraction is mild: s <= l and (l + s) tau > 1 give
//     l tau > 1/2, so the bracket l C stays a sizeable fraction of tau^2 phi2(s tau) (verified
//     against long-double quadrature to ~1e-14 relative over the whole regime).
//  3. otherwise (both rates times tau >= 2) the closed forms, with all differences of
//     phi1(u) = (1 - e^{-u})/u bounded away from cancellation (loss <~ 100 eps).
// Checked against long-double quadrature for rates 1e-300..20 and tau up to 50: worst relative
// error 1.2e-15 (C) and 2e-14 (E). Cost ~40 ns per call.
// ---------------------------------------------------------------------------------------------
namespace {
constexpr int kSmallTerms = 30;      // terms of the small-rate expansion
constexpr double kSmallRateTau = 2.0; // s tau below this uses regime 2

double phi1(double u) noexcept { return u == 0.0 ? 1.0 : -std::expm1(-u) / u; } // (1 - e^-u)/u

// phi2(u) = (u - 1 + e^{-u}) / u^2 = sum_k (-u)^k / (k+2)!; series below 0.5 (20 terms: error
// < 0.5^20/22! ~ 1e-27), direct above (cancellation <= 2/u <= 4 eps).
double phi2(double u) noexcept {
    if (u < 0.5) {
        double term = 0.5, sum = 0.0; // k = 0: 1/2!
        for (int k = 0; k < 20; ++k) {
            sum += term;
            term *= -u / (k + 3);
        }
        return sum;
    }
    return (u + std::expm1(-u)) / (u * u);
}

// Scaled moments K[m] = int_0^1 v^m e^{-x v} dv for m = 0..M (so int_0^tau u^m e^{-lu} du =
// tau^{m+1} K[m] with x = l tau).
// x >= 2M + 5: upward recursion K_m = (m K_{m-1} - e^{-x}) / x from K_0 = phi1(x); stable since
//              x > m means the subtraction never cancels by more than a factor ~2.
// otherwise:   K_M from Kummer's positive series K_M = e^{-x} sum_j x^j / ((M+1)(M+2)...(M+1+j)),
//              then the downward recursion K_{m-1} = (x K_m + e^{-x}) / m (all terms positive).
void scaled_moments(double x, int M, double* K) {
    const double ex = std::exp(-x);
    if (x >= 2.0 * M + 5.0) {
        K[0] = phi1(x);
        for (int m = 1; m <= M; ++m) K[m] = (m * K[m - 1] - ex) / x;
        return;
    }
    double term = 1.0 / (M + 1), sum = 0.0;
    for (int j = 0; j < 500; ++j) {
        sum += term;
        term *= x / (M + 2 + j);
        if (term < 1e-17 * sum) break;
    }
    K[M] = ex * sum;
    for (int m = M; m >= 1; --m) K[m - 1] = (x * K[m] + ex) / m;
}

// I(l, s, tau) = int_0^tau e^{-l u} u phi1(s u) du = tau^2 sum_k (-s tau)^k / (k+1)! K_{k+1}(l tau),
// for s tau < 2. The number of terms adapts to s tau: stop once (s tau)^k / (k+1)! < 1e-17
// (K_m <= 1/(m+1) and the series is alternating with decreasing terms), at most kSmallTerms.
double small_rate_I(double l, double s, double tau) noexcept {
    const double st = s * tau;
    int n = 1;
    for (double c = 1.0; n < kSmallTerms; ++n) {
        c *= st / (n + 1);
        if (c < 1e-17) break;
    }
    double K[kSmallTerms + 2];
    scaled_moments(l * tau, n, K);
    double coef = 1.0, sum = 0.0; // coef = (-s tau)^k / (k+1)!
    for (int k = 0; k < n; ++k) {
        sum += coef * K[k + 1];
        coef *= -st / (k + 2);
    }
    return tau * tau * sum;
}

} // namespace

double g2_C(double p, double q, double tau) noexcept {
    if (tau <= 0.0) return 0.0;
    if ((p + q) * tau <= 1.0) {
        // B_p B_q = (1 - e^{-pu} - e^{-qu} + e^{-(p+q)u}) / (p q) = sum_{n>=2} (-1)^n h_n u^n / n!
        // with h_n = ((p+q)^n - p^n - q^n) / (p q), built by the all-positive recursion
        //   h_2 = 2,  h_n = (p + q) h_{n-1} + p^{n-2} + q^{n-2}
        // (no cancellation, any p, q >= 0). Integrating: C = sum_n (-1)^n h_n tau^{n+1} / (n! (n+1)).
        // Terms shrink like ((p+q) tau)^n / n! with (p+q) tau <= 1: stop below 1e-17 relative.
        const double s_ = p + q;
        double h = 2.0, pp = 1.0, qq = 1.0;    // h_2, p^0, q^0
        double coef = tau * tau * tau / 2.0;   // tau^{n+1} / n! at n = 2
        double sum = coef * h / 3.0;
        for (int n = 3; n < 60; ++n) {
            pp *= p;
            qq *= q;
            h = s_ * h + pp + qq;
            coef *= -tau / n;
            const double term = coef * h / (n + 1);
            sum += term;
            if (std::abs(term) <= 1e-17 * std::abs(sum)) break;
        }
        return sum;
    }
    const double sm = std::min(p, q), lg = std::max(p, q);
    if (sm * tau < kSmallRateTau) return (tau * tau * phi2(sm * tau) - small_rate_I(lg, sm, tau)) / lg;
    // (tau - B_p - B_q + B_{p+q}) / (p q), each B written with expm1.
    const double Bp = tau * phi1(p * tau), Bq = tau * phi1(q * tau), Bpq = tau * phi1((p + q) * tau);
    return ((tau - Bp) - (Bq - Bpq)) / (p * q);
}

double g2_E(double p, double q, double tau) noexcept {
    if (tau <= 0.0) return 0.0;
    if ((p + q) * tau <= 1.0) {
        // e^{-pu} B_q = (e^{-pu} - e^{-(p+q)u}) / q = sum_{n>=1} (-1)^{n+1} g_n u^n / n! with
        // g_n = ((p+q)^n - p^n) / q:  g_1 = 1,  g_n = (p + q) g_{n-1} + p^{n-1}  (all positive).
        // E = sum_n (-1)^{n+1} g_n tau^{n+1} / (n! (n+1)).
        const double s_ = p + q;
        double g = 1.0, pp = 1.0;          // g_1, p^0
        double coef = tau * tau;           // tau^{n+1} / n! at n = 1
        double sum = coef * g / 2.0;
        for (int n = 2; n < 60; ++n) {
            pp *= p;
            g = s_ * g + pp;
            coef *= -tau / n;
            const double term = coef * g / (n + 1);
            sum += term;
            if (std::abs(term) <= 1e-17 * std::abs(sum)) break;
        }
        return sum;
    }
    if (q * tau < kSmallRateTau) return small_rate_I(p, q, tau);
    return tau * (phi1(p * tau) - phi1((p + q) * tau)) / q;
}

// ---------------------------------------------------------------------------------------------

SwaptionSpec SwaptionSpec::regular(double expiry, double tenor, double strike, bool payer, int fixed_freq,
                                   double notional) {
    if (fixed_freq < 1) throw std::invalid_argument("SwaptionSpec::regular: fixed_freq must be >= 1.");
    if (!(tenor > 0.0)) throw std::invalid_argument("SwaptionSpec::regular: tenor must be > 0.");
    const int n = static_cast<int>(std::lround(tenor * fixed_freq));
    if (n < 1 || std::abs(n - tenor * fixed_freq) > 1e-9)
        throw std::invalid_argument("SwaptionSpec::regular: tenor must be a multiple of 1 / fixed_freq.");
    SwaptionSpec s;
    s.expiry = expiry;
    s.strike = strike;
    s.payer = payer;
    s.notional = notional;
    for (int i = 1; i <= n; ++i) {
        s.pay_times.push_back(expiry + static_cast<double>(i) / fixed_freq);
        s.accruals.push_back(1.0 / fixed_freq);
    }
    return s;
}

G2pp::G2pp(curve::DiscountCurve curve, G2ppParams params) : curve_(std::move(curve)), p_(params) {
    if (curve_.empty()) throw std::invalid_argument("G2pp: discount curve is empty.");
    p_.validate();
}

double G2pp::V(double t, double T) const {
    const double tau = T - t;
    if (tau <= 0.0) return 0.0;
    const auto& p = p_;
    return p.sigma * p.sigma * g2_C(p.a, p.a, tau) + p.eta * p.eta * g2_C(p.b, p.b, tau) +
           2.0 * p.rho * p.sigma * p.eta * g2_C(p.a, p.b, tau);
}

ZcbCoeffs G2pp::zcb_coeffs(double t, double T) const {
    if (!(t >= 0.0) || !(T >= t)) throw std::invalid_argument("G2pp::zcb_coeffs: need 0 <= t <= T.");
    ZcbCoeffs c;
    c.log_A = curve_.log_df(T) - curve_.log_df(t) + 0.5 * (V(t, T) - V(0.0, T) + V(0.0, t));
    c.Ba = B(p_.a, T - t);
    c.Bb = B(p_.b, T - t);
    return c;
}

double G2pp::zbo(double t, double T, double S, double K, bool is_call, double x, double y) const {
    if (!(t >= 0.0) || !(T >= t) || !(S > T)) throw std::invalid_argument("G2pp::zbo: need 0 <= t <= T < S.");
    if (!(K > 0.0) || !std::isfinite(K)) throw std::invalid_argument("G2pp::zbo: strike K must be > 0.");
    const double PT = zcb(t, T, x, y);
    const double PS = zcb(t, S, x, y);
    const auto& p = p_;
    const double ba = B(p.a, S - T), bb = B(p.b, S - T), tau = T - t;
    const double var = p.sigma * p.sigma * ba * ba * B(2.0 * p.a, tau) + p.eta * p.eta * bb * bb * B(2.0 * p.b, tau) +
                       2.0 * p.rho * p.sigma * p.eta * ba * bb * B(p.a + p.b, tau);
    if (!(var > 0.0)) {
        const double intrinsic = is_call ? PS - K * PT : K * PT - PS;
        return std::max(intrinsic, 0.0);
    }
    const double sd = std::sqrt(var);
    const double h = std::log(PS / (K * PT)) / sd + 0.5 * sd;
    using math::norm_cdf;
    if (is_call) return PS * norm_cdf(h) - K * PT * norm_cdf(h - sd);
    return K * PT * norm_cdf(-h + sd) - PS * norm_cdf(-h);
}

double G2pp::caplet(double T1, double T2, double delta, double K, bool is_cap, double notional) const {
    if (!(delta > 0.0)) throw std::invalid_argument("G2pp::caplet: accrual delta must be > 0.");
    if (!(1.0 + K * delta > 0.0)) throw std::invalid_argument("G2pp::caplet: need 1 + K delta > 0.");
    const double kk = 1.0 + K * delta;
    // cap pays delta (L - K)^+ at T2 = (1 + K delta) (1/(1+K delta) - P(T1,T2))^+ at T1: a ZCB put.
    return notional * kk * zbo(0.0, T1, T2, 1.0 / kk, !is_cap, 0.0, 0.0);
}

namespace {
void check_swaption(const SwaptionSpec& s) {
    if (s.pay_times.empty()) throw std::invalid_argument("SwaptionSpec: no fixed payments.");
    if (s.pay_times.size() != s.accruals.size())
        throw std::invalid_argument("SwaptionSpec: pay_times and accruals differ in size.");
    if (!std::isfinite(s.expiry) || !(s.expiry >= 0.0)) throw std::invalid_argument("SwaptionSpec: expiry must be >= 0.");
    double prev = s.expiry;
    for (std::size_t i = 0; i < s.pay_times.size(); ++i) {
        if (!(s.pay_times[i] > prev))
            throw std::invalid_argument("SwaptionSpec: pay_times must be > expiry and strictly increasing.");
        if (!(s.accruals[i] > 0.0)) throw std::invalid_argument("SwaptionSpec: accruals must be > 0.");
        prev = s.pay_times[i];
    }
    if (!std::isfinite(s.strike)) throw std::invalid_argument("SwaptionSpec: strike is not finite.");
    if (!std::isfinite(s.notional)) throw std::invalid_argument("SwaptionSpec: notional is not finite.");
}
} // namespace

double G2pp::annuity(const SwaptionSpec& s) const {
    check_swaption(s);
    double a = 0.0;
    for (std::size_t i = 0; i < s.pay_times.size(); ++i) a += s.accruals[i] * curve_.df(s.pay_times[i]);
    return a;
}

double G2pp::forward_swap_rate(const SwaptionSpec& s) const {
    check_swaption(s); // before touching pay_times.back()
    return (curve_.df(s.expiry) - curve_.df(s.pay_times.back())) / annuity(s);
}

double G2pp::forward_swap_value(const SwaptionSpec& s) const {
    check_swaption(s); // before touching pay_times.back()
    return s.notional * (curve_.df(s.expiry) - curve_.df(s.pay_times.back()) - s.strike * annuity(s));
}

double G2pp::swaption(double t, double x, double y, const SwaptionSpec& s, double quad_tol) const {
    check_swaption(s);
    if (s.strike < 0.0) throw std::invalid_argument("G2pp::swaption: strike must be >= 0.");
    const double T = s.expiry;
    if (!(t >= 0.0) || !(t <= T)) throw std::invalid_argument("G2pp::swaption: need 0 <= t <= expiry.");
    const std::size_t n = s.pay_times.size();
    const double omega = s.payer ? 1.0 : -1.0;

    // Fixed-leg cash flows c_i and the bond coefficients at expiry: P(T,t_i) = A_i e^{-Ba_i x - Bb_i y}.
    std::vector<double> w(n), ba(n), bb(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double c = s.strike * s.accruals[i] + (i + 1 == n ? 1.0 : 0.0);
        const ZcbCoeffs zc = zcb_coeffs(T, s.pay_times[i]);
        w[i] = c * std::exp(zc.log_A);
        ba[i] = zc.Ba;
        bb[i] = zc.Bb;
    }

    const double tau = T - t;
    const auto& p = p_;
    if (tau <= 0.0) { // at expiry: intrinsic value
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) sum += w[i] * std::exp(-ba[i] * x - bb[i] * y);
        return s.notional * std::max(omega * (1.0 - sum), 0.0);
    }

    // Distribution of (x(T), y(T)) given F_t under the T-forward measure. The forward-measure drift
    // of x is -sigma^2 B(a,u,T) - rho sigma eta B(b,u,T), which integrates to the E-terms.
    const double mux = x * std::exp(-p.a * tau) - p.sigma * p.sigma * g2_E(p.a, p.a, tau) -
                       p.rho * p.sigma * p.eta * g2_E(p.a, p.b, tau);
    const double muy = y * std::exp(-p.b * tau) - p.eta * p.eta * g2_E(p.b, p.b, tau) -
                       p.rho * p.sigma * p.eta * g2_E(p.b, p.a, tau);
    const double sx = p.sigma * std::sqrt(B(2.0 * p.a, tau));
    const double sy = p.eta * std::sqrt(B(2.0 * p.b, tau));
    const double rxy = p.rho * p.sigma * p.eta * B(p.a + p.b, tau) / (sx * sy);
    const double sq = std::sqrt(1.0 - rxy * rxy);
    const double s_cond = sy * sq; // sd of y(T) given x(T)

    std::vector<double> u(n), ek(n);
    for (std::size_t i = 0; i < n; ++i) ek[i] = 0.5 * bb[i] * bb[i] * s_cond * s_cond;

    // Integrand over z = (x(T) - mux) / sx:
    //   phi(z) * [Phi(-omega h1) - sum_i lambda_i e^{kappa_i} Phi(-omega h2_i)],
    // with y | x ~ N(m, s_cond^2), m = muy + rxy sy z, ybar(x) the root of sum_i u_i e^{-Bb_i y} = 1,
    //   h1 = (ybar - m) / s_cond,   h2_i = h1 + Bb_i s_cond,
    //   lambda_i e^{kappa_i} = u_i exp(-Bb_i m + Bb_i^2 s_cond^2 / 2)   (= E[u_i e^{-Bb_i y}]).
    auto integrand = [&](double z) {
        const double xv = mux + sx * z;
        double S0 = 0.0, S1 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            u[i] = w[i] * std::exp(-ba[i] * xv);
            S0 += u[i];
            S1 += u[i] * bb[i];
        }
        // ln S(y) is convex and decreasing in y; the root of its tangent at y = 0 lies left of
        // the true root, from where Newton converges monotonically.
        double yb = std::log(S0) / (S1 / S0);
        for (int it = 0; it < 60; ++it) {
            double f0 = 0.0, f1 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double e = u[i] * std::exp(-bb[i] * yb);
                f0 += e;
                f1 += e * bb[i];
            }
            const double step = std::log(f0) * f0 / f1; // g / |g'| with g = ln S
            yb += step;
            if (!(std::abs(step) > 1e-15 * (1.0 + std::abs(yb)))) break;
        }
        const double m = muy + rxy * sy * z;
        const double h1 = (yb - m) / s_cond;
        double val = math::norm_cdf(-omega * h1);
        for (std::size_t i = 0; i < n; ++i) {
            val -= u[i] * std::exp(-bb[i] * m + ek[i]) * math::norm_cdf(-omega * (h1 + bb[i] * s_cond));
        }
        return math::norm_pdf(z) * omega * val;
    };
    // |z| <= 10 leaves a Gaussian tail mass of 1.5e-23, far below quad_tol.
    const double I = math::integrate_adaptive(integrand, -10.0, 10.0, quad_tol, 400);
    return s.notional * zcb(t, T, x, y) * std::max(I, 0.0);
}

} // namespace rvx::model
