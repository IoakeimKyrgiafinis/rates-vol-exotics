#pragma once
#include "rvx/model/cheyette.hpp"
#include "rvx/trade/swaption.hpp"

#include <array>
#include <cmath>

namespace rvx::model {

// Approximate European swaption in the 2-factor Cheyette model: frozen gradient + Markovian projection of the skew + skew
// averaging (Andersen & Piterbarg, vol. 2, ch. 13). For a swaption with expiry T_e on the fixed leg T_0 = T_e, T_1..T_n:
//
//  1. S(t, x, y) = (P(t, T_0) - P(t, T_n)) / A(t), A = sum_i tau_i P(t, T_i), from the bond formula. The gradient
//       q(t) = dS/dx = [-P_0 G_0 + P_n G_n + S sum_i tau_i P_i G_i] / A     (G_i = G(t, T_i), P_i = P(t, T_i))
//     is evaluated at x = 0, y = y_bar(t) (the phi = 1 model's y) on Gauss-Legendre nodes.
//  2. Swap-rate normal vol at the projection point: sigma_S(t)^2 = || q(t)^T diag(lambda(t) w) Cchol ||^2.
//  3. Projected skew: for the Gaussian (phi = 1) model Cov[x(t)] = y_bar(t) (see cheyette.hpp), so E[x_1 + x_2 | S] is approximated by
//     its linear regression beta(t) (S - S_0), beta = 1^T y_bar q / (q^T y_bar q), and dS ~ sigma_S(t) (1 + b beta(t) (S - S_0)) dW^A.
//  3b. Annuity-measure centring. The regression in step 3 is about x = 0, but under the annuity measure the state is NOT centred at 0:
//     E^A[x_1 + x_2] is about -14 bp at a 10y expiry (the drift y 1 - kappa x of the bank-account measure is more than offset by the
//     measure change, -sigma sigma^T G_annuity, with G_annuity = sum_j (tau_j P_j / A) G(t, T_j)). With phi = 1 + b (x_1 + x_2) the local
//     vol level is therefore 1 + b mu(t), mu < 0 for the usual positive annuity weights, not 1: expanding at x = 0 (the uncentred formula) left
//     the approximation 1-3 bp of vol above the model's own Monte Carlo for b = 25 at 5y-10y expiries (odd in b, growing with lambda^2 and
//     expiry, flat in strike; MC checked against G2++ and the martingale property). m(t) = E^A[x(t)] (phi = 1 model, frozen weights) solves
//       m' = y_bar 1 - kappa m - lambda(t)^2 [[1, c rho], [c rho, c^2]] G_hat(t),  m(0) = 0,   G_hat = sum_j (tau_j P_j / A) G(t, T_j)
//     at (0, y_bar), mu = m_1 + m_2, level l(t) = max(1 + b mu(t), phi_min) (the floor only guards absurd b). Then sigma_S -> sigma_S l and
//     the skew coefficient becomes b_S = b beta / l, which steps 4 and 5 use. The ODE is integrated on the same nodes (integrating factor
//     exp(kappa t), the panel cubic of exp(kappa (t - t_a)) f integrated exactly). For b = 0 the level is exactly 1 (the centring is a no-op).
//  4. Skew averaging (Piterbarg): b_bar = int_0^{T_e} b_S(t) w(t) dt, w = v sigma_S^2 / int v sigma_S^2, v(t) = int_0^t sigma_S^2
//     (the integrals are done on the same nodes: panels of at most `max_panel` years inside every lambda segment, 4 Gauss-Legendre
//     nodes per panel; v at a node by integrating the panel's cubic interpolant exactly).
//  5. Constant-skew diffusion with total variance V = int sigma_S^2: Y = 1 + b_bar (S - S_0) is a unit-mean lognormal martingale with
//     vol |b_bar| sqrt(V), S - K = (Y - K_Y) / b_bar, K_Y = 1 + b_bar (K - S_0). For b_bar > 0 the payer is a call on Y
//     (A / b_bar Black(1, K_Y, |b_bar| sqrt(V))), for b_bar < 0 a put on Y (the mirrored variable), the receiver the other way round;
//     K_Y <= 0 gives the intrinsic value (call) or 0 (put). For |b_bar| sqrt(V) < 1e-6 the Bachelier formula with sigma^2 T_e = V is
//     used (the two agree to O((b_bar sqrt(V))^2) relative at the money, i.e. the price is continuous across b_bar = 0).
//
// The price is A(0) E[(S_T - K)^+] (payer) with S_0 and A(0) from the time-0 curve (single curve). It is an approximation: the phi floor is
// ignored, the gradient is frozen at (x = 0, y_bar), the annuity weights are frozen, and the skew is a single linear regression.
// Its error against the model's own Monte Carlo is measured in tests/test_mc_cheyette.cpp and the demo.
struct CheyetteApproxOptions {
    double max_panel{1.0}; // longest quadrature panel (years); panels never straddle a lambda knot (1.0: integrals converged to ~1e-10 relative)
};

struct CheyetteApproxPrice {
    double price{};        // per unit notional: A(0) times the undiscounted expectation
    double implied_vol{};  // Bachelier implied normal vol (absolute units), NaN if the price is outside the no-arbitrage range
};

class CheyetteSwaptionApprox {
public:
    // Builds the integrals (the only expensive part, a few microseconds); leg.start is the expiry T_e > 0. Throws
    // std::invalid_argument for an invalid leg (FixedLeg::validate), leg.start <= 0 or max_panel <= 0.
    CheyetteSwaptionApprox(const CheyetteModel& model, const trade::FixedLeg& leg, const CheyetteApproxOptions& options = {});

    [[nodiscard]] double expiry() const noexcept { return expiry_; }
    [[nodiscard]] double forward() const noexcept { return forward_; }   // S_0 (curve forward swap rate of the leg)
    [[nodiscard]] double annuity() const noexcept { return annuity_; }   // A(0)
    [[nodiscard]] double total_variance() const noexcept { return variance_; }    // V = int sigma_S^2
    [[nodiscard]] double beta_average() const noexcept { return beta_avg_; }      // int (beta / l) w dt, so skew() = b * beta_average()
    [[nodiscard]] double skew() const noexcept { return b_ * beta_avg_; }         // b_bar
    // mu(T_e) = E^A[x_1 + x_2] at the expiry (phi = 1 model, frozen annuity weights): the centring of step 3b.
    [[nodiscard]] double centring_mu() const noexcept { return mu_end_; }
    [[nodiscard]] double gaussian_vol() const noexcept { return std::sqrt(variance_ / expiry_); } // sqrt(V / T_e)

    // Payer (default) or receiver value per unit notional and implied vol at `strike`.
    [[nodiscard]] CheyetteApproxPrice price(double strike, bool payer = true) const;
    [[nodiscard]] double implied_vol(double strike) const { return price(strike, true).implied_vol; }

private:
    double expiry_{}, forward_{}, annuity_{}, variance_{}, beta_avg_{}, b_{}, mu_end_{};
};

// Swap-rate projection data at time t in [0, T_0] on the phi = 1 model: gradient q = dS/dx at x = 0, y = y_bar(t), the swap-rate normal vol
// sigma_S(t), the regression coefficient beta(t) and G_hat(t) (same kernel as the integrals above, exposed for tests; sigma_S here is the
// uncentred one of step 2).
struct CheyetteSwapProjection {
    double q1{}, q2{};
    double sigma_s{};
    double beta{};
    double ghat1{}, ghat2{}; // annuity-weighted bond coefficients G_hat = sum_j (tau_j P_j / A) G(t, T_j) at (0, y_bar)
};
[[nodiscard]] CheyetteSwapProjection cheyette_swap_projection(const CheyetteModel& model, const trade::FixedLeg& leg, double t);

// Swap rate S(t, x, y) = (P(t, T_0) - P(t, T_n)) / A(t) from the bond formula (0 <= t <= T_0) and its analytic gradient with respect to x.
[[nodiscard]] double cheyette_swap_rate(const CheyetteModel& model, const trade::FixedLeg& leg, double t, double x1, double x2,
                                        const CheyetteY& y);
[[nodiscard]] std::array<double, 2> cheyette_swap_rate_gradient(const CheyetteModel& model, const trade::FixedLeg& leg, double t, double x1,
                                                                double x2, const CheyetteY& y);

} // namespace rvx::model
