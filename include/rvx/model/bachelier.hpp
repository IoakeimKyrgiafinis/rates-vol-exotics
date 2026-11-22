#pragma once

namespace rvx::model {

// Bachelier (normal) model for a forward F with normal vol sigma (absolute, e.g. 0.01 = 100 bp)
// over time T, scaled by an annuity / discount factor:
//   call = A [ (F - K) Phi(d) + s phi(d) ],  put = A [ (K - F) Phi(-d) + s phi(d) ],
//   s = sigma sqrt(T), d = (F - K) / s.
// For swaptions: payer = call on the forward swap rate, receiver = put, A = annuity.
// Throws std::invalid_argument for T < 0, sigma < 0 or annuity <= 0.
[[nodiscard]] double bachelier_price(double F, double K, double T, double sigma, double annuity, bool is_call);

// Implied normal vol from a Bachelier price. Returns NaN (never throws) when the price is
// outside the no-arbitrage range (below the discounted intrinsic value, or not finite), or
// when T <= 0 / annuity <= 0. A price equal to intrinsic returns 0.
// Solves s phi(m/s) - m Phi(-m/s) = time value (m = |F - K|) by safeguarded Newton on the log of
// the time value (the function is increasing in s), relative accuracy ~1e-14 in sigma.
[[nodiscard]] double bachelier_implied_vol(double price, double F, double K, double T, double annuity,
                                           bool is_call) noexcept;

} // namespace rvx::model
