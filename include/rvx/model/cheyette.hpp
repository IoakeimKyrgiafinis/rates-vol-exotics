#pragma once
#include "rvx/curve/discount_curve.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <vector>

namespace rvx::model {

// 2-factor Cheyette (quasi-Gaussian) model with a scalar local-volatility skew, Andersen & Piterbarg, "Interest Rate Modeling"
// vol. 2, ch. 13. Risk-neutral measure, bank-account numeraire B(t) = exp(int_0^t r). State x in R^2, auxiliary y in R^{2x2}
// (symmetric, stored as y11, y12, y22), kappa = diag(kappa_1, kappa_2):
//
//   r(t) = f(0, t) + x_1 + x_2
//   dx   = (y 1 - kappa x) dt + sigma_r(t, x) dW,                W a 2-d standard Brownian motion
//   dy   = (sigma_r sigma_r^T - kappa y - y kappa) dt,           y(0) = 0
//   P(t, T | x, y) = P(0, T) / P(0, t) exp(-G(t, T)^T x - G(t, T)^T y G(t, T) / 2),
//   G_i(t, T) = (1 - exp(-kappa_i (T - t))) / kappa_i
//
// Volatility (separable, scalar local-vol multiplier phi):
//   sigma_r(t, x) = phi(x) diag(lambda(t) w) Cchol,   Cchol = [[1, 0], [rho, sqrt(1 - rho^2)]],   w = (1, c),
//   phi(x)        = max(1 + b (x_1 + x_2), phi_min).
// So factor 1 has vol phi lambda, factor 2 has vol phi lambda c and the correlation of the two factors is rho. lambda(t) is
// piecewise constant: lambda_k on (t_{k-1}, t_k] (t_0 = 0), the last value continued beyond the last knot. b = 0 is the Gaussian
// model (G2++ with constant lambda: a = kappa_1, b = kappa_2, sigma = lambda, eta = c lambda); b > 0 makes the vol rise with
// rates (b ~ 1 / f is roughly lognormal). phi_min keeps the vol positive; the approximate swaption formula
// (cheyette_swaption.hpp) ignores the floor.
//
// y_bar(t) is the deterministic y of the phi = 1 model. For phi = 1 the process is Gaussian with E[x(t)] = s(t) (ds = (y_bar 1 -
// kappa s) dt) and Cov[x(t)] = y_bar(t): both obey the same linear ODE d(.) = sigma sigma^T - kappa (.) - (.) kappa.
//
// G2++ state map (b = 0, constant lambda, kappa_i > 0): P^Cheyette(t, T | x = s(t) + (x_G, y_G), y_bar(t)) = P^G2++(t, T | x_G, y_G).

// G(kappa, tau) = (1 - exp(-kappa tau)) / kappa for tau >= 0 and any finite real kappa: the series tau (1 - z / 2 + z^2 / 6),
// z = kappa tau, for |z| < 1e-6, expm1 otherwise.
[[nodiscard]] double cheyette_G(double kappa, double tau) noexcept;

// (1 - exp(-z)) / z, with the series 1 - z / 2 + z^2 / 6 for |z| < 1e-6.
[[nodiscard]] double exp_decay_ratio(double z) noexcept;

struct CheyetteParams {
    double kappa1{0.03};
    double kappa2{0.60};
    double rho{-0.6};
    double c{0.8};
    double b{0.0};
    double phi_min{0.05};
    std::vector<double> knots;   // t_1 < ... < t_m, all > 0 (t_0 = 0 implicit)
    std::vector<double> lambdas; // lambda_k > 0 on (t_{k-1}, t_k], absolute rate units

    // Throws std::invalid_argument naming the input: non-finite or equal kappas (|kappa_1 - kappa_2| < 1e-6), |rho| >= 1, c < 0,
    // non-finite b, phi_min <= 0, empty knots, knots not finite / > 0 / strictly increasing, size mismatch, lambda <= 0.
    void validate() const;
};

// y(t) of the deterministic (phi = 1) model, symmetric 2x2.
struct CheyetteY {
    double y11{}, y12{}, y22{};
    [[nodiscard]] Eigen::Matrix2d matrix() const {
        Eigen::Matrix2d m;
        m << y11, y12, y12, y22;
        return m;
    }
};

class CheyetteModel {
public:
    // Throws std::invalid_argument for an empty curve or invalid params.
    CheyetteModel(curve::DiscountCurve curve, CheyetteParams params);

    [[nodiscard]] const CheyetteParams& params() const noexcept { return p_; }
    [[nodiscard]] const curve::DiscountCurve& curve() const noexcept { return curve_; }

    // lambda(t): lambda_k on (t_{k-1}, t_k] (lambda_1 at t = 0), the last lambda beyond the last knot. t >= 0.
    [[nodiscard]] double lambda(double t) const;
    // Local-vol multiplier phi at s = x_1 + x_2.
    [[nodiscard]] double phi(double s) const noexcept { return std::max(1.0 + p_.b * s, p_.phi_min); }
    // sigma_r(t, x) = phi(x_1 + x_2) diag(lambda(t) w) Cchol (lambda(t) as in lambda()).
    [[nodiscard]] Eigen::Matrix2d sigma_r(double t, double x1, double x2) const;

    // G_i(t, T), 0 <= t <= T (T may precede t by at most 1e-12: clamped); throws std::invalid_argument otherwise.
    [[nodiscard]] std::array<double, 2> G(double t, double T) const;
    // P(t, T | x, y) from the bond formula (the model's state need not be reachable); 0 <= t <= T as in G.
    [[nodiscard]] double zcb(double t, double T, double x1, double x2, const CheyetteY& y) const;

    // y_bar(t), t >= 0: closed form per piecewise-constant segment,
    //   y_ij(t) = exp(-(k_i + k_j) dt) y_ij(t_{k-1}) + lambda_k^2 w_i w_j (C C^T)_ij (1 - exp(-(k_i + k_j) dt)) / (k_i + k_j),
    // dt = t - t_{k-1}; continued with the last lambda beyond the last knot.
    [[nodiscard]] CheyetteY y_bar(double t) const;

    // One propagation step of the y recursion with a frozen lambda^2 phi^2 (= `var`, factor-1 variance rate): the exact solution of
    // dy = (var A - kappa y - y kappa) dt over dt, A_11 = 1, A_12 = c rho, A_22 = c^2. Used by y_bar and by the simulator.
    [[nodiscard]] CheyetteY propagate_y(const CheyetteY& y0, double var, double dt) const noexcept;

private:
    curve::DiscountCurve curve_;
    CheyetteParams p_;
    std::vector<double> seg_start_;  // 0, t_1, ..., t_m
    std::vector<double> seg_lambda_; // lambda on the segment starting at seg_start_[s]; the last entry repeats lambda_m
    std::vector<CheyetteY> seg_y_;   // y_bar(seg_start_[s])
};

} // namespace rvx::model
