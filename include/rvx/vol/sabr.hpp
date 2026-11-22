#pragma once

namespace rvx::vol {

// Shifted SABR: dF = alpha_t (F + shift)^beta dW, d alpha_t = nu alpha_t dZ, dW dZ = rho dt, alpha_0 = alpha.
// alpha is in the units of the (F + shift)^beta backbone (for beta = 0: an absolute normal vol).
struct SabrParams {
    double alpha{};
    double beta{};
    double rho{};
    double nu{};
    double shift{0.0};
    // Throws std::invalid_argument naming the offending field unless alpha > 0, 0 <= beta <= 1,
    // |rho| < 1, nu >= 0, shift >= 0, all finite.
    void validate() const;
};

// Hagan et al. (2002, "Managing smile risk", appendix B) normal-vol expansion, shifted (f = F + shift,
// k = K + shift, f_av = sqrt(f k)):
//   sigma_N = alpha (1 - beta)(f - k) / (f^(1-beta) - k^(1-beta)) * zeta / xhat(zeta)
//             * [1 + (-beta (2 - beta) alpha^2 / (24 f_av^(2-2 beta)) + rho alpha nu beta / (4 f_av^(1-beta))
//                    + (2 - 3 rho^2) nu^2 / 24) T],
//   zeta = nu (f - k) / (alpha f_av^beta),  xhat = ln((sqrt(1 - 2 rho zeta + zeta^2) + zeta - rho) / (1 - rho)).
// Absolute normal vol (0.01 = 100 bp). Limits are evaluated without dividing near-zeros:
//   - the backbone factor is f_av^beta sinhc(x/2) / sinhc((1-beta) x/2), x = ln(f/k) (sinhc(y) = sinh(y)/y):
//     k -> f gives f^beta, beta -> 1 gives (f - k)/ln(f/k), beta = 0 gives 1;
//   - zeta / xhat(zeta) uses the series 1 - rho zeta/2 + (2 - 3 rho^2) zeta^2/12 + rho (5 - 6 rho^2) zeta^3/24
//     for |zeta| < 1e-5 (so nu = 0 gives exactly 1), and otherwise a closed form of xhat taken from
//     whichever of the two equivalent expressions avoids cancellation (see detail::xhat), in a log1p
//     version for |zeta| < 0.5 and as a plain log beyond;
//   - for beta = 0 no positivity is needed (F, K may be negative); for beta > 0 f and k must be > 0.
// T >= 0. The return value can be <= 0 for extreme parameters (the time correction can turn negative
// for |rho| near 1 and large nu^2 T); callers that need a vol (sabr_price) check this.
// Throws std::invalid_argument on invalid params, non-finite F / K, T < 0, or beta > 0 with f <= 0 / k <= 0.
[[nodiscard]] double sabr_normal_vol(double F, double K, double T, const SabrParams& p);

// Hagan's Black (lognormal) vol formula (2.17a), shifted; for reporting / comparison only. Needs f > 0 and
// k > 0 for every beta. beta = 1, nu -> 0 gives alpha.
[[nodiscard]] double sabr_lognormal_vol(double F, double K, double T, const SabrParams& p);

// The alpha that reproduces sigma_atm at K = F in sabr_normal_vol, i.e. the smallest positive root of the
// cubic  f^beta alpha [1 + (c2 alpha^2 + c1 alpha + c0) T] = sigma_atm,
//   c2 = -beta (2 - beta) / (24 f^(2-2 beta)), c1 = rho nu beta / (4 f^(1-beta)), c0 = (2 - 3 rho^2) nu^2 / 24.
// Method: the critical points of the cubic partition (0, inf) into monotone intervals; the first interval
// on which the cubic changes sign from negative (it is -sigma_atm < 0 at alpha = 0) brackets the root, which
// is then polished by a bisection-safeguarded Newton iteration to ~1 ulp. beta = 0 is linear and solved in
// closed form. Throws std::invalid_argument for invalid inputs (sigma_atm <= 0, beta in [0, 1], |rho| < 1,
// nu >= 0, shift >= 0, T > 0, f > 0 when beta > 0) and when no positive root exists.
[[nodiscard]] double sabr_atm_alpha(double F, double T, double sigma_atm, double beta, double rho, double nu,
                                    double shift = 0.0);

// annuity * Bachelier(F, K, sigma_N(K), T), payer = call on the forward, receiver = put. Throws
// std::invalid_argument when the SABR vol is not positive or on invalid inputs.
[[nodiscard]] double sabr_price(double F, double K, double T, double annuity, const SabrParams& p, bool is_payer);

namespace detail {
// Building blocks of zeta / xhat(zeta), exposed for the tests.
inline constexpr double kZetaSeriesSwitch = 1e-5;
// xhat(zeta) = ln((sqrt(D) + zeta - rho)/(1 - rho)), D = 1 - 2 rho zeta + zeta^2 (log1p version for |zeta| < 0.5).
// Valid (and used) when zeta >= rho, where sqrt(D) + zeta - rho has no cancellation.
[[nodiscard]] double xhat_first_form(double zeta, double rho) noexcept;
// The equivalent xhat(zeta) = ln((1 + rho)/(sqrt(D) - zeta + rho)), valid (and used) when zeta < rho
// (for rho near +1 and zeta < 0 the first form loses all digits).
[[nodiscard]] double xhat_second_form(double zeta, double rho) noexcept;
// xhat with the form chosen as above.
[[nodiscard]] double xhat(double zeta, double rho) noexcept;
// zeta / xhat(zeta): the series for |zeta| < kZetaSeriesSwitch, the closed form otherwise.
[[nodiscard]] double zeta_over_xhat(double zeta, double rho) noexcept;
[[nodiscard]] double zeta_over_xhat_series(double zeta, double rho) noexcept;
[[nodiscard]] double zeta_over_xhat_closed(double zeta, double rho) noexcept;
} // namespace detail

} // namespace rvx::vol
