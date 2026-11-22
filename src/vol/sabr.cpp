#include "rvx/vol/sabr.hpp"

#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <utility>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace rvx::vol {

void SabrParams::validate() const {
    if (!std::isfinite(alpha) || !(alpha > 0.0)) throw std::invalid_argument("SabrParams: alpha must be finite and > 0.");
    if (!std::isfinite(beta) || !(beta >= 0.0 && beta <= 1.0))
        throw std::invalid_argument("SabrParams: beta must lie in [0, 1].");
    if (!std::isfinite(rho) || !(std::abs(rho) < 1.0)) throw std::invalid_argument("SabrParams: |rho| must be < 1.");
    if (!std::isfinite(nu) || !(nu >= 0.0)) throw std::invalid_argument("SabrParams: nu must be finite and >= 0.");
    if (!std::isfinite(shift) || !(shift >= 0.0)) throw std::invalid_argument("SabrParams: shift must be finite and >= 0.");
}

namespace detail {

// For |zeta| < kLog1pRegime the closed forms are written with log1p (the argument of the log is close to 1, a plain log
// would lose ~ eps/|xhat| relative accuracy) and the cancellation inside the bracket is mild; beyond it |xhat| is not small
// and the plain logs of the cancellation-free ratios are used (log1p of an argument near -1 would lose digits instead).
constexpr double kLog1pRegime = 0.5;

double xhat_first_form(double zeta, double rho) noexcept {
    const double d = (zeta - rho) * (zeta - rho) + (1.0 - rho) * (1.0 + rho); // 1 - 2 rho zeta + zeta^2
    const double sd = std::sqrt(d);
    if (std::abs(zeta) >= kLog1pRegime) return std::log((sd + zeta - rho) / (1.0 - rho));
    // sd + zeta - rho = (1 - rho) + zeta (1 + (zeta - 2 rho)/(sd + 1)), using sd - 1 = (zeta^2 - 2 rho zeta)/(sd + 1).
    const double num = zeta * (1.0 + (zeta - 2.0 * rho) / (sd + 1.0));
    return std::log1p(num / (1.0 - rho));
}

double xhat_second_form(double zeta, double rho) noexcept {
    const double d = (zeta - rho) * (zeta - rho) + (1.0 - rho) * (1.0 + rho);
    const double sd = std::sqrt(d);
    if (std::abs(zeta) >= kLog1pRegime) return std::log((1.0 + rho) / (sd - zeta + rho));
    // (1 + rho)/(sd - zeta + rho) = 1 + (1 - sd + zeta)/(sd - zeta + rho), 1 - sd = (2 rho zeta - zeta^2)/(1 + sd).
    const double num = zeta * (1.0 + (2.0 * rho - zeta) / (1.0 + sd));
    return std::log1p(num / (sd - zeta + rho));
}

double xhat(double zeta, double rho) noexcept {
    return zeta >= rho ? xhat_first_form(zeta, rho) : xhat_second_form(zeta, rho);
}

double zeta_over_xhat_series(double zeta, double rho) noexcept {
    // xhat' = 1/sqrt(1 - 2 rho zeta + zeta^2) = sum P_n(rho) zeta^n (Legendre generating function), inverted.
    return 1.0 + zeta * (-0.5 * rho + zeta * ((2.0 - 3.0 * rho * rho) / 12.0 + zeta * rho * (5.0 - 6.0 * rho * rho) / 24.0));
}

double zeta_over_xhat_closed(double zeta, double rho) noexcept { return zeta / xhat(zeta, rho); }

double zeta_over_xhat(double zeta, double rho) noexcept {
    return std::abs(zeta) < kZetaSeriesSwitch ? zeta_over_xhat_series(zeta, rho) : zeta_over_xhat_closed(zeta, rho);
}

} // namespace detail

namespace {

// sinh(y)/y with the removable singularity at 0.
double sinhc(double y) noexcept { return y == 0.0 ? 1.0 : std::sinh(y) / y; }

// 1 + (-beta(2-beta) alpha^2 / (24 fav^(2-2beta)) + rho alpha nu beta / (4 fav^(1-beta)) + (2-3rho^2) nu^2/24) T
double normal_time_factor(const SabrParams& p, double fav, double T) noexcept {
    double c = (2.0 - 3.0 * p.rho * p.rho) * p.nu * p.nu / 24.0;
    if (p.beta > 0.0) {
        const double fb = std::pow(fav, 1.0 - p.beta); // fav^(1-beta)
        c += -p.beta * (2.0 - p.beta) * p.alpha * p.alpha / (24.0 * fb * fb) + p.rho * p.alpha * p.nu * p.beta / (4.0 * fb);
    }
    return 1.0 + c * T;
}

void check_inputs(const char* who, double F, double K, double T) {
    if (!std::isfinite(F) || !std::isfinite(K)) throw std::invalid_argument(std::string(who) + ": F and K must be finite.");
    if (!std::isfinite(T) || !(T >= 0.0)) throw std::invalid_argument(std::string(who) + ": T must be finite and >= 0.");
}

} // namespace

double sabr_normal_vol(double F, double K, double T, const SabrParams& p) {
    p.validate();
    check_inputs("sabr_normal_vol", F, K, T);
    const double f = F + p.shift, k = K + p.shift;
    double backbone = 1.0, zeta = 0.0, fav = 0.0;
    if (p.beta == 0.0) {
        zeta = p.nu * (f - k) / p.alpha; // f, k may be negative; the vol depends on f - k only
    } else {
        if (!(f > 0.0) || !(k > 0.0))
            throw std::invalid_argument("sabr_normal_vol: beta > 0 requires F + shift > 0 and K + shift > 0.");
        const double x = f == k ? 0.0 : std::log1p((f - k) / k); // ln(f/k)
        fav = f == k ? f : std::sqrt(f * k);
        const double fb = std::pow(fav, p.beta);
        backbone = fb * sinhc(0.5 * x) / sinhc(0.5 * (1.0 - p.beta) * x); // (1-beta)(f-k)/(f^(1-beta)-k^(1-beta))
        zeta = p.nu * (f - k) / (p.alpha * fb);
    }
    return p.alpha * backbone * detail::zeta_over_xhat(zeta, p.rho) * normal_time_factor(p, fav, T);
}

double sabr_lognormal_vol(double F, double K, double T, const SabrParams& p) {
    p.validate();
    check_inputs("sabr_lognormal_vol", F, K, T);
    const double f = F + p.shift, k = K + p.shift;
    if (!(f > 0.0) || !(k > 0.0))
        throw std::invalid_argument("sabr_lognormal_vol: requires F + shift > 0 and K + shift > 0.");
    const double x = f == k ? 0.0 : std::log1p((f - k) / k); // ln(f/k)
    const double fav = f == k ? f : std::sqrt(f * k);
    const double b = 1.0 - p.beta;
    const double fb = std::pow(fav, b); // fav^(1-beta)
    const double z = p.nu / p.alpha * fb * x;
    const double bx2 = b * b * x * x;
    const double denom = 1.0 + bx2 / 24.0 + bx2 * bx2 / 1920.0;
    const double corr = 1.0 + (b * b * p.alpha * p.alpha / (24.0 * fb * fb) + p.rho * p.beta * p.nu * p.alpha / (4.0 * fb) +
                               (2.0 - 3.0 * p.rho * p.rho) * p.nu * p.nu / 24.0) * T;
    return p.alpha / (fb * denom) * detail::zeta_over_xhat(z, p.rho) * corr;
}

double sabr_atm_alpha(double F, double T, double sigma_atm, double beta, double rho, double nu, double shift) {
    if (!std::isfinite(F)) throw std::invalid_argument("sabr_atm_alpha: F must be finite.");
    if (!std::isfinite(T) || !(T > 0.0)) throw std::invalid_argument("sabr_atm_alpha: T must be finite and > 0.");
    if (!std::isfinite(sigma_atm) || !(sigma_atm > 0.0))
        throw std::invalid_argument("sabr_atm_alpha: sigma_atm must be finite and > 0.");
    if (!std::isfinite(beta) || !(beta >= 0.0 && beta <= 1.0))
        throw std::invalid_argument("sabr_atm_alpha: beta must lie in [0, 1].");
    if (!std::isfinite(rho) || !(std::abs(rho) < 1.0)) throw std::invalid_argument("sabr_atm_alpha: |rho| must be < 1.");
    if (!std::isfinite(nu) || !(nu >= 0.0)) throw std::invalid_argument("sabr_atm_alpha: nu must be finite and >= 0.");
    if (!std::isfinite(shift) || !(shift >= 0.0)) throw std::invalid_argument("sabr_atm_alpha: shift must be finite and >= 0.");
    const double f = F + shift;
    if (beta > 0.0 && !(f > 0.0)) throw std::invalid_argument("sabr_atm_alpha: beta > 0 requires F + shift > 0.");

    // g(alpha) = a3 alpha^3 + a2 alpha^2 + a1 alpha - sigma_atm.
    const double c0 = (2.0 - 3.0 * rho * rho) * nu * nu / 24.0;
    double a3 = 0.0, a2 = 0.0, a1 = 1.0 + c0 * T;
    if (beta > 0.0) {
        const double fb = std::pow(f, beta), g1 = std::pow(f, 1.0 - beta);
        a3 = fb * T * (-beta * (2.0 - beta) / (24.0 * g1 * g1));
        a2 = fb * T * (rho * nu * beta / (4.0 * g1));
        a1 = fb * (1.0 + c0 * T);
    } // beta = 0: linear, f^0 = 1 and c1 = c2 = 0 (f may be <= 0 there)
    if (a3 == 0.0 && a2 == 0.0) {
        if (!(a1 > 0.0))
            throw std::invalid_argument(
                "sabr_atm_alpha: no positive alpha reproduces sigma_atm (1 + (2 - 3 rho^2) nu^2 T / 24 <= 0).");
        return sigma_atm / a1;
    }
    auto g = [&](double a) { return ((a3 * a + a2) * a + a1) * a - sigma_atm; };
    auto dg = [&](double a) { return (3.0 * a3 * a + 2.0 * a2) * a + a1; };

    // Breakpoints: 0 and the positive critical points (roots of 3 a3 a^2 + 2 a2 a + a1), ascending.
    double bp[3];
    int nb = 0;
    bp[nb++] = 0.0;
    {
        const double qa = 3.0 * a3, qb = 2.0 * a2, qc = a1;
        double r[2];
        int nr = 0;
        if (qa == 0.0) {
            if (qb != 0.0) r[nr++] = -qc / qb;
        } else {
            const double disc = qb * qb - 4.0 * qa * qc;
            if (disc >= 0.0) {
                const double q = -0.5 * (qb + std::copysign(std::sqrt(disc), qb));
                r[nr++] = q / qa;
                if (q != 0.0) r[nr++] = qc / q;
            }
        }
        if (nr == 2 && r[0] > r[1]) std::swap(r[0], r[1]);
        for (int i = 0; i < nr; ++i)
            if (r[i] > 0.0 && std::isfinite(r[i])) bp[nb++] = r[i];
    }
    // g(0) = -sigma_atm < 0; the first breakpoint at which g >= 0 closes the bracket (g is monotone between breakpoints).
    constexpr double eps = std::numeric_limits<double>::epsilon();
    for (int i = 1; i < nb; ++i) {
        double lo = bp[i - 1], hi = bp[i];
        if (g(hi) < 0.0) continue;
        // Bisection-safeguarded Newton on [lo, hi], g(lo) < 0 <= g(hi), g increasing.
        double x = a1 > 0.0 ? std::clamp(sigma_atm / a1, lo, hi) : 0.5 * (lo + hi);
        for (int it = 0; it < 200; ++it) {
            const double gx = g(x);
            if (gx == 0.0) return x;
            if (gx < 0.0) lo = x; else hi = x;
            const double d = dg(x);
            double xn = d > 0.0 ? x - gx / d : 0.5 * (lo + hi);
            if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
            const bool done = std::abs(xn - x) <= 2.0 * eps * xn || hi - lo <= 2.0 * eps * hi;
            x = xn;
            if (done) break;
        }
        return x;
    }
    throw std::invalid_argument(
        "sabr_atm_alpha: no positive alpha reproduces sigma_atm (the ATM cubic never reaches it for these beta, rho, nu, T).");
}

double sabr_price(double F, double K, double T, double annuity, const SabrParams& p, bool is_payer) {
    const double vol = sabr_normal_vol(F, K, T, p);
    if (!(vol > 0.0)) throw std::invalid_argument("sabr_price: the SABR normal vol is not positive for these parameters.");
    return model::bachelier_price(F, K, T, vol, annuity, is_payer);
}

} // namespace rvx::vol
