#pragma once
#include "rvx/curve/discount_curve.hpp"

#include <cmath>
#include <span>
#include <vector>

namespace rvx::model {

// G2++ (two-factor additive Gaussian / 2-factor Hull-White) model, Brigo & Mercurio,
// "Interest Rate Models - Theory and Practice", 2nd ed., section 4.2:
//   dx = -a x dt + sigma dW1,  dy = -b y dt + eta dW2,  d<W1, W2> = rho dt,
//   r(t) = x(t) + y(t) + phi(t),  x(0) = y(0) = 0,
// with phi(t) chosen so that the model reproduces the initial curve P(0, T) exactly.
struct G2ppParams {
    double a{0.5};
    double b{0.05};
    double sigma{0.01};
    double eta{0.008};
    double rho{-0.7};

    // Throws std::invalid_argument unless a, b, sigma, eta > 0 (finite), |rho| < 1 and
    // |a - b| >= 1e-8.
    //
    // a == b is forbidden explicitly: with equal mean reversions r depends on x + y only, which
    // is a single OU process with vol sqrt(sigma^2 + eta^2 + 2 rho sigma eta), so the model
    // degenerates to one factor and (sigma, eta, rho) are not identifiable. None of the closed
    // forms below divide by (a - b), so they would remain numerically valid at the limit; the
    // restriction is about identifiability (and is what the calibrator must respect).
    void validate() const;
};

// B(z, t, T) = (1 - exp(-z (T - t))) / z, written with expm1 so it is exact for small z tau.
[[nodiscard]] inline double B(double z, double tau) noexcept { return -std::expm1(-z * tau) / z; }

// Precomputed deterministic part of P(t, T | x, y) = exp(log_A - Ba x - Bb y).
struct ZcbCoeffs {
    double log_A{};
    double Ba{};
    double Bb{};
    [[nodiscard]] double operator()(double x, double y) const noexcept { return std::exp(log_A - Ba * x - Bb * y); }
};

// European swaption on a fixed-vs-float swap (single curve, floating leg at par at expiry).
// Fixed leg pays strike * accruals[i] at pay_times[i] (all > expiry, strictly increasing).
// The swap at expiry is worth  N * (1 - sum_i c_i P(T, t_i))  to the payer of fixed, with
// c_i = K tau_i and c_n = 1 + K tau_n.
struct SwaptionSpec {
    double expiry{};
    std::vector<double> pay_times;
    std::vector<double> accruals;
    double strike{};
    bool payer{true};
    double notional{1.0};

    // Regular schedule helper: payments at expiry + i / freq, i = 1..round(tenor * freq).
    [[nodiscard]] static SwaptionSpec regular(double expiry, double tenor, double strike, bool payer,
                                              int fixed_freq = 1, double notional = 1.0);
};

class G2pp {
public:
    G2pp(curve::DiscountCurve curve, G2ppParams params);

    [[nodiscard]] const G2ppParams& params() const noexcept { return p_; }
    [[nodiscard]] const curve::DiscountCurve& curve() const noexcept { return curve_; }

    // Variance of int_t^T (x(u) + y(u)) du given F_t (Brigo-Mercurio eq. 4.10):
    //   V(t,T) = sigma^2 C(a,a) + eta^2 C(b,b) + 2 rho sigma eta C(a,b),
    //   C(p,q) = int_0^tau B(p,u) B(q,u) du,  tau = T - t.
    [[nodiscard]] double V(double t, double T) const;

    // Deterministic coefficients of P(t, T | x, y); t <= T.
    [[nodiscard]] ZcbCoeffs zcb_coeffs(double t, double T) const;
    [[nodiscard]] double zcb(double t, double T, double x, double y) const { return zcb_coeffs(t, T)(x, y); }

    // European option at time t (state x, y) on the ZCB maturing at S, option expiry T, strike K
    // (t <= T < S). Time-0 overload: t = 0, x = y = 0. Lognormal-bond (Black-type) formula with
    //   Sigma^2 = sigma^2 B(a,S-T)^2 B(2a,T-t) + eta^2 B(b,S-T)^2 B(2b,T-t)
    //           + 2 rho sigma eta B(a,S-T) B(b,S-T) B(a+b,T-t).
    [[nodiscard]] double zbo(double t, double T, double S, double K, bool is_call, double x, double y) const;
    [[nodiscard]] double zbo(double T, double S, double K, bool is_call) const { return zbo(0.0, T, S, K, is_call, 0.0, 0.0); }

    // Caplet / floorlet at time 0 on the simple rate over [T1, T2] with accrual delta, strike K,
    // paid at T2:  caplet = N (1 + K delta) ZBP(0, T1, T2, 1 / (1 + K delta)), floorlet with ZBC.
    [[nodiscard]] double caplet(double T1, double T2, double delta, double K, bool is_cap, double notional = 1.0) const;

    // European swaption at time t <= expiry given state (x, y) (time-0 overload: t = 0, x = y = 0),
    // Brigo-Mercurio section 4.2.5: one-dimensional integral over x(T) of a closed-form
    // conditional expectation in y(T), with ybar(x) found by Newton per node. Requires strike >= 0
    // (so that all fixed cash flows are non-negative and ybar is unique).
    // quad_tol: absolute tolerance per unit notional passed to the adaptive quadrature.
    [[nodiscard]] double swaption(double t, double x, double y, const SwaptionSpec& s, double quad_tol = 1e-11) const;
    [[nodiscard]] double swaption(const SwaptionSpec& s, double quad_tol = 1e-11) const {
        return swaption(0.0, 0.0, 0.0, s, quad_tol);
    }

    // Time-0 forward value of the underlying swap to the payer of fixed:
    //   N (P(0,T) - sum_i c_i P(0, t_i)); payer - receiver swaption = this (sign flips for receiver).
    [[nodiscard]] double forward_swap_value(const SwaptionSpec& s) const;
    // Time-0 annuity sum tau_i P(0, t_i) (per unit notional) and forward swap rate.
    [[nodiscard]] double annuity(const SwaptionSpec& s) const;
    [[nodiscard]] double forward_swap_rate(const SwaptionSpec& s) const;

private:
    curve::DiscountCurve curve_;
    G2ppParams p_;
};

// Integral helpers, exposed for tests (all for tau >= 0, p, q > 0):
//   C(p, q, tau) = int_0^tau B(p,u) B(q,u) du
//   E(p, q, tau) = int_0^tau exp(-p u) B(q,u) du
[[nodiscard]] double g2_C(double p, double q, double tau) noexcept;
[[nodiscard]] double g2_E(double p, double q, double tau) noexcept;

} // namespace rvx::model
