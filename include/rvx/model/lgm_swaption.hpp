#pragma once
#include "rvx/curve/discount_curve.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/trade/swaption.hpp"

#include <vector>

namespace rvx::model {

// Closed-form (Jamshidian) European swaption in the LGM model.
//
// At the expiry T_e = T_0 the payer swap value, deflated by the numeraire, is
//   g(x) = sum_{i=0..n} S_i exp(-H_i x - H_i^2 zeta_e / 2),   S_0 = +D(T_0),  S_i = -K tau_i D(T_i) (i >= 1),  S_n -= D(T_n),
// with H_i = H(T_i), zeta_e = zeta(T_e), x ~ N(0, zeta_e). The *undeflated* swap value 1 - sum_{i>=1} (K tau_i + 1_{i=n})
// P(T_e, T_i | x) is strictly increasing in x (every P decreases in x because H increases in T, for any kappa), so g has
// exactly one sign change, at x*, with g > 0 for x > x* (g itself is not monotone: it tends to 0 at both ends). x* is the
// root of the concave increasing function h(x) = g(x) / (D(T_0) exp(-H_0 x - H_0^2 zeta_e / 2)) = 1 + sum_{i>=1} q_i
// exp(-(H_i - H_0) x - (H_i^2 - H_0^2) zeta_e / 2), found by safeguarded Newton inside +-40 sd (clamped to the window edge
// when no root lies in it: the neglected mass is below Phi(-40)). Integrating exp(-H x - H^2 zeta / 2) against the N(0, zeta)
// density over (x*, inf) gives Phi(-(x* + H zeta) / sqrt(zeta)), hence
//   payer    = sum_i S_i Phi(-(x* + H_i zeta_e) / sqrt(zeta_e)),
//   receiver = -sum_i S_i Phi( (x* + H_i zeta_e) / sqrt(zeta_e)),
// and payer - receiver = sum_i S_i = forward swap value exactly. zeta_e = 0 gives the intrinsic value max(+-sum S_i, 0).
// The price depends on zeta only through zeta_e (and increases with it); N(0, 0) = 1 so the deflated value at 0 is the value.
// Requires strike >= 0 (a negative coupon could destroy the single sign change); expiry > 0 unless zeta_e = 0.
class LgmSwaptionPricer {
public:
    // Throws std::invalid_argument for an invalid swaption, a non-finite kappa or strike < 0.
    LgmSwaptionPricer(const curve::DiscountCurve& curve, double kappa, const trade::EuropeanSwaption& swaption);

    // Value per unit notional for zeta_e >= 0 (std::invalid_argument otherwise).
    [[nodiscard]] double value(double zeta_e, bool payer) const;
    // notional * value(zeta_e, swaption.payer).
    [[nodiscard]] double price(double zeta_e) const { return swaption_.notional * value(zeta_e, swaption_.payer); }
    // Exercise boundary x*(zeta_e): the root of g (payer exercises for x > x*, receiver for x < x*); the window edge +-40 sd
    // when there is none (zeta_e > 0 only).
    [[nodiscard]] double boundary(double zeta_e) const;

    [[nodiscard]] const trade::EuropeanSwaption& swaption() const noexcept { return swaption_; }
    [[nodiscard]] double expiry() const noexcept { return swaption_.expiry; }
    // Forward swap rate and annuity of the leg from the time-0 curve (per unit notional).
    [[nodiscard]] double forward() const noexcept { return forward_; }
    [[nodiscard]] double annuity() const noexcept { return annuity_; }
    // Payer forward swap value sum_i S_i (per unit notional).
    [[nodiscard]] double forward_swap_value() const noexcept { return forward_value_; }
    // S_i (i = 0..n) and H_i = H(T_i): the deflated payer value is g(x) = sum S_i exp(-H_i x - H_i^2 zeta_e / 2).
    [[nodiscard]] const std::vector<double>& coefficients() const noexcept { return s_; }
    [[nodiscard]] const std::vector<double>& exponents() const noexcept { return h_; }

private:
    trade::EuropeanSwaption swaption_;
    std::vector<double> s_, h_;      // S_i, H_i (i = 0..n)
    std::vector<double> q_, dh_, e_; // q_i = S_i / S_0, H_i - H_0, (H_i^2 - H_0^2) / 2 (i = 1..n)
    double forward_{}, annuity_{}, forward_value_{};
};

// European swaption price including notional, in the given model (uses zeta(expiry)).
[[nodiscard]] double lgm_european_price(const LgmModel& model, const trade::EuropeanSwaption& swaption);

// Bachelier implied normal vol (absolute units) of the model price, with the curve annuity and forward of the leg; NaN when
// the price is outside the no-arbitrage range (e.g. numerically at intrinsic).
[[nodiscard]] double lgm_european_implied_vol(const LgmModel& model, const trade::EuropeanSwaption& swaption);

} // namespace rvx::model
