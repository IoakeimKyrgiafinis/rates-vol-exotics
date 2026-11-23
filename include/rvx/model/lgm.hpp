#pragma once
#include "rvx/curve/discount_curve.hpp"

#include <cmath>
#include <vector>

namespace rvx::model {

// 1-factor Linear Gauss-Markov model (Hagan 2002, "Evaluating and hedging exotic swap instruments via LGM").
//
// State x, numeraire N(t, x) = exp(H(t) x + H(t)^2 zeta(t) / 2) / D(t), D(t) = P(0, t). Under the measure of N the state
// is a driftless Gaussian martingale, x(t) ~ N(0, zeta(t)) with independent increments. Then
//   P(t, T | x)        = D(T) / D(t) exp(-(H(T) - H(t)) x - (H(T)^2 - H(t)^2) zeta(t) / 2),
//   P(t, T | x) / N    = D(T) exp(-H(T) x - H(T)^2 zeta(t) / 2)          (deflated bond, a martingale in t),
// so P(0, T | x = 0) = D(T) (the initial curve is reproduced exactly) and E[P(t, T | x) / N(t, x)] = D(T).
//
// H(t) = (1 - exp(-kappa t)) / kappa (constant mean reversion kappa, any finite real; H(t) = t at kappa = 0, series for
// |kappa t| < 1e-6), H'(t) = exp(-kappa t). H is strictly increasing for every kappa.
// zeta(t): piecewise linear on the knots 0 = s_0 < s_1 < ... < s_m with zeta(0) = 0 and zeta non-decreasing (piecewise
// constant alpha^2 = zeta'); beyond the last knot it extrapolates linearly with the last segment's slope.
//
// Hull-White equivalence: with constant kappa and zeta(t) = sigma^2 (exp(2 kappa t) - 1) / (2 kappa) the model is
// Hull-White 1F with short-rate vol sigma. The bond P(t, T | x) is the Hull-White bond exp(log A - B(t, T) x_HW) with
// B(t, T) = (1 - exp(-kappa (T - t))) / kappa when the state of the bank-account model (Ornstein-Uhlenbeck, the G2++ x factor) is
//   x_HW(t) = exp(-kappa t) x(t) - s(t),   s(t) = -sigma^2 H(t) (exp(kappa t) - 1) / (2 kappa),
// the shift s being the change of measure from the numeraire N to the bank account (agreement with the G2++ oracle to rounding is a
// test). Between knots zeta is linear, which only approximates the exponential, so the equivalence is exact at the knots; a
// closed-form European swaption price depends on zeta at the expiry only, so it is exact when the expiry is a knot.

// H(t) = (1 - exp(-kappa t)) / kappa for finite kappa and t >= 0.
[[nodiscard]] double lgm_H(double kappa, double t) noexcept;
// zeta(t) = sigma^2 (exp(2 kappa t) - 1) / (2 kappa): the Hull-White equivalent variance (sigma^2 t at kappa = 0).
[[nodiscard]] double hull_white_zeta(double kappa, double sigma, double t) noexcept;

// P(t, T | x) = exp(log_a - b x) for a fixed pair (t, T): the deterministic coefficients, precomputed once per pair and
// used by the simulator and the grid.
struct LgmZcbCoeffs {
    double log_a{};
    double b{};
    [[nodiscard]] double operator()(double x) const noexcept { return std::exp(log_a - b * x); }
};

class LgmModel {
public:
    // knots: s_1 < ... < s_m, all > 0 (the knot s_0 = 0 with zeta(0) = 0 is implicit); zeta_values: zeta(s_1) <= ... <= zeta(s_m),
    // all >= 0 and finite. Empty knots mean zeta == 0 (deterministic model). Throws std::invalid_argument naming the input
    // (empty curve, non-finite kappa, knots not finite / > 0 / strictly increasing, size mismatch, zeta not finite / >= 0 /
    // non-decreasing).
    LgmModel(curve::DiscountCurve curve, double kappa, std::vector<double> knots, std::vector<double> zeta_values);

    // Hull-White equivalent model: zeta at the knots from hull_white_zeta(kappa, sigma, s_i).
    [[nodiscard]] static LgmModel hull_white(curve::DiscountCurve curve, double kappa, double sigma, std::vector<double> knots);

    [[nodiscard]] double kappa() const noexcept { return kappa_; }
    [[nodiscard]] const curve::DiscountCurve& curve() const noexcept { return curve_; }
    [[nodiscard]] const std::vector<double>& knots() const noexcept { return knots_; }
    [[nodiscard]] const std::vector<double>& zeta_values() const noexcept { return zeta_; }

    [[nodiscard]] double H(double t) const noexcept { return lgm_H(kappa_, t); }
    [[nodiscard]] double Hprime(double t) const noexcept { return std::exp(-kappa_ * t); }
    // Throws std::invalid_argument for t < 0 or non-finite t.
    [[nodiscard]] double zeta(double t) const;
    // Right derivative zeta'(t) = alpha(t)^2 (the slope of the segment starting at t).
    [[nodiscard]] double zeta_slope(double t) const;

    [[nodiscard]] double numeraire(double t, double x) const;
    // P(t, T | x) and the deflated bond P(t, T | x) / N(t, x); require 0 <= t <= T.
    [[nodiscard]] double zcb(double t, double T, double x) const { return zcb_coeffs(t, T)(x); }
    [[nodiscard]] double deflated_zcb(double t, double T, double x) const { return deflated_zcb_coeffs(t, T)(x); }
    [[nodiscard]] LgmZcbCoeffs zcb_coeffs(double t, double T) const;
    [[nodiscard]] LgmZcbCoeffs deflated_zcb_coeffs(double t, double T) const;

private:
    curve::DiscountCurve curve_;
    double kappa_{};
    std::vector<double> knots_, zeta_;
};

} // namespace rvx::model
