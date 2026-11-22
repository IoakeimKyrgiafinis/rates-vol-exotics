#include "rvx/model/bachelier.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_risk.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

using namespace rvx::vol;

namespace {

// Richardson-extrapolated central difference: D(h) = (g(x + h) - g(x - h)) / 2h has error c2 h^2 + c4 h^4 + ...;
// (4 D(h/2) - D(h)) / 3 removes the h^2 term, leaving O(h^4) ~ (1e-3)^4 of the scale: far below the 1e-6 we check.
template <class G>
double richardson(G&& g, double x, double h) {
    auto d = [&](double hh) { return (g(x + hh) - g(x - hh)) / (2.0 * hh); };
    return (4.0 * d(0.5 * h) - d(h)) / 3.0;
}

double rel(double a, double b) { return std::abs(a - b) / std::abs(b); }

struct Case {
    double beta, rho, nu, shift;
};

} // namespace

TEST(SabrRisk, VolDerivativesMatchRichardsonReference) {
    const double F = 0.03, T = 3.0, A = 3.7;
    const Case cases[] = {{0.0, -0.4, 0.45, 0.0}, {0.5, -0.3, 0.35, 0.0}, {1.0, 0.25, 0.6, 0.0}, {0.7, -0.2, 0.5, 0.02}};
    for (const auto& c : cases) {
        const double f = F + c.shift;
        const double alpha = 0.01 / std::pow(f, c.beta);
        const SabrParams p{alpha, c.beta, c.rho, c.nu, c.shift};
        for (double dK : {-0.01, 0.0, 0.0075}) {
            const double K = F + dK;
            const auto r = sabr_risk(F, K, T, A, p, true);
            auto vol_of = [&](auto mutate) {
                return [&, mutate](double x) {
                    SabrParams q = p;
                    double Fq = F;
                    mutate(q, Fq, x);
                    return sabr_normal_vol(Fq, K, T, q);
                };
            };
            const double ra = richardson(vol_of([](SabrParams& q, double&, double x) { q.alpha = x; }), p.alpha, 1e-3 * p.alpha);
            const double rr = richardson(vol_of([](SabrParams& q, double&, double x) { q.rho = x; }), p.rho, 1e-3);
            const double rn = richardson(vol_of([](SabrParams& q, double&, double x) { q.nu = x; }), p.nu, 1e-3 * p.nu);
            const double rf = richardson(vol_of([](SabrParams&, double& Fq, double x) { Fq = x; }), F, 1e-3 * f);
            // Library central differences use h = 1e-4 (relative): truncation ~ (1e-4)^2 f'''/(6 f') ~ 1e-9, rounding
            // ~ eps sigma / (h f') ~ 1e-11; both leave > 2 orders of margin below 1e-6.
            EXPECT_LT(rel(r.dvol_dalpha, ra), 1e-6) << "beta=" << c.beta << " dK=" << dK;
            EXPECT_LT(rel(r.dvol_drho, rr), 1e-6) << "beta=" << c.beta << " dK=" << dK;
            EXPECT_LT(rel(r.dvol_dnu, rn), 1e-6) << "beta=" << c.beta << " dK=" << dK;
            EXPECT_LT(rel(r.dvol_dF, rf), 1e-6) << "beta=" << c.beta << " dK=" << dK;
            // price sensitivities are normal vega times the vol derivatives
            EXPECT_LT(rel(r.vega_alpha, r.normal_vega * ra), 1e-6);
            EXPECT_LT(rel(r.rho_risk, r.normal_vega * rr), 1e-6);
            EXPECT_LT(rel(r.volvol_risk, r.normal_vega * rn), 1e-6);
            // normal vega against a numerical derivative of the Bachelier price in sigma
            const double sig = r.normal_vol;
            const double nv = richardson([&](double s) { return rvx::model::bachelier_price(F, K, T, s, A, true); }, sig, 1e-3 * sig);
            EXPECT_LT(rel(r.normal_vega, nv), 1e-8);
        }
    }
}

TEST(SabrRisk, AnalyticValuesBetaZero) {
    const double F = 0.03, T = 2.0, alpha = 0.0085, rho = -0.35, nu = 0.5;
    const SabrParams p{alpha, 0.0, rho, nu, 0.0};
    const auto r = sabr_risk(F, F, T, 1.0, p, true);
    // ATM, beta = 0: sigma = alpha (1 + (2 - 3 rho^2) nu^2 T / 24) is smooth and polynomial in alpha, rho, nu (quadratic in rho and nu:
    // the central differences are exact up to rounding, ~1e-13 relative).
    EXPECT_LT(rel(r.dvol_dalpha, 1.0 + (2.0 - 3.0 * rho * rho) * nu * nu * T / 24.0), 1e-9);
    EXPECT_LT(rel(r.dvol_drho, -alpha * rho * nu * nu * T / 4.0), 1e-9);
    EXPECT_LT(rel(r.dvol_dnu, alpha * (2.0 - 3.0 * rho * rho) * nu * T / 12.0), 1e-9);
    // ATM slope in F at fixed K = F: d sigma / dF = -rho nu / 2 (first order in zeta), the O(zeta^2) term vanishes at zeta = 0.
    EXPECT_LT(rel(r.dvol_dF, -0.5 * rho * nu * (1.0 + (2.0 - 3.0 * rho * rho) * nu * nu * T / 24.0)), 1e-6);
    // ATM Bachelier delta of a payer is A/2, normal vega A sqrt(T) / sqrt(2 pi)
    EXPECT_NEAR(r.bachelier_delta, 0.5, 1e-15);
    EXPECT_NEAR(r.normal_vega, std::sqrt(T) / std::sqrt(2.0 * 3.14159265358979323846), 1e-15);

    // nu = 0 (forward difference branch): sigma = alpha - rho nu (F - K)/2 + O(nu^2) => d sigma / d nu = -rho (F - K) / 2.
    // The one-sided step 1e-6 adds O(h) = alpha (2 - 3 rho^2) T h / 12 ~ 1e-9, vs a slope of ~1e-3: relative 1e-6 (bound 1e-5).
    const SabrParams p0{alpha, 0.0, rho, 0.0, 0.0};
    const double K = F + 0.01;
    const auto r0 = sabr_risk(F, K, T, 1.0, p0, true);
    EXPECT_LT(rel(r0.dvol_dnu, -0.5 * rho * (F - K)), 1e-5);
    EXPECT_LT(rel(r0.dvol_dalpha, 1.0), 1e-8);
}

TEST(SabrRisk, BartlettDeltaEqualsDeltaWithAlphaMovingAlongTheBackbone) {
    const double T = 2.0, A = 4.1;
    const Case cases[] = {{0.0, -0.4, 0.45, 0.0}, {0.5, -0.3, 0.35, 0.0}, {1.0, 0.25, 0.6, 0.0}, {0.7, -0.5, 0.5, 0.01}};
    for (const auto& c : cases) {
        for (double F : {0.02, 0.04}) {
            const double f = F + c.shift;
            const double alpha = 0.01 / std::pow(f, c.beta);
            const SabrParams p{alpha, c.beta, c.rho, c.nu, c.shift};
            const double backbone = std::pow(f, c.beta);
            for (double dK : {-0.01, 0.0, 0.005}) {
                for (bool payer : {true, false}) {
                    const double K = F + dK;
                    const auto r = sabr_risk(F, K, T, A, p, payer);
                    // Bump F and alpha together: d alpha = (rho nu / f^beta) dF (the coefficient evaluated at the base point).
                    auto price_at = [&](double h) {
                        SabrParams q = p;
                        q.alpha = alpha + (c.rho * c.nu / backbone) * h;
                        return sabr_price(F + h, K, T, A, q, payer);
                    };
                    const double numeric = richardson(price_at, 0.0, 1e-4 * f);
                    // Richardson reference error ~ (1e-4)^4 negligible; the library delta carries the 1e-4-step FD error of dvol/dF
                    // (~1e-9 relative to the vol slope), so 1e-6 relative is conservative.
                    EXPECT_LT(rel(r.delta_bartlett, numeric), 1e-6) << "beta=" << c.beta << " F=" << F << " dK=" << dK << " payer=" << payer;
                    // Hagan (sticky parameters) delta: bump F only
                    auto price_f = [&](double h) { return sabr_price(F + h, K, T, A, p, payer); };
                    EXPECT_LT(rel(r.delta_sticky_params, richardson(price_f, 0.0, 1e-4 * f)), 1e-6);
                    // the Bartlett correction is the vega_alpha * rho nu / f^beta piece
                    EXPECT_NEAR(r.delta_bartlett - r.delta_sticky_params, r.vega_alpha * c.rho * c.nu / backbone, 1e-14 * A);
                    // With rho < 0 and alpha co-moving, the Bartlett delta differs from the Hagan delta (a non-trivial check).
                    if (std::abs(c.rho * c.nu) > 0.1 && std::abs(dK) > 0.0) EXPECT_GT(std::abs(r.delta_bartlett - r.delta_sticky_params), 1e-6 * A);
                }
            }
        }
    }
}

TEST(SabrRisk, PayerReceiverRelations) {
    const SabrParams p{0.0095, 0.0, -0.3, 0.4, 0.0};
    const double F = 0.03, K = 0.035, T = 5.0, A = 2.2;
    const auto pay = sabr_risk(F, K, T, A, p, true);
    const auto rec = sabr_risk(F, K, T, A, p, false);
    // payer - receiver = A (F - K): the vega-type sensitivities are equal, the deltas differ by A, prices by A (F - K).
    EXPECT_NEAR(pay.vega_alpha, rec.vega_alpha, 1e-15);
    EXPECT_NEAR(pay.rho_risk, rec.rho_risk, 1e-15);
    EXPECT_NEAR(pay.volvol_risk, rec.volvol_risk, 1e-15);
    EXPECT_NEAR(pay.delta_sticky_params - rec.delta_sticky_params, A, 1e-14);
    EXPECT_NEAR(pay.delta_bartlett - rec.delta_bartlett, A, 1e-14);
    EXPECT_NEAR(pay.price - rec.price, A * (F - K), 1e-14);
}

TEST(SabrRisk, InvalidInputsThrow) {
    const SabrParams p{0.0095, 0.0, -0.3, 0.4, 0.0};
    EXPECT_THROW((void)sabr_risk(0.03, 0.03, 1.0, 0.0, p, true), std::invalid_argument);
    EXPECT_THROW((void)sabr_risk(0.03, 0.03, 0.0, 1.0, p, true), std::invalid_argument);
    EXPECT_THROW((void)sabr_risk(0.03, 0.03, 1.0, 1.0, SabrParams{-1.0, 0.0, 0.0, 0.1, 0.0}, true), std::invalid_argument);
    EXPECT_THROW((void)sabr_risk(0.03, -0.01, 1.0, 1.0, SabrParams{0.05, 0.5, 0.0, 0.1, 0.0}, true), std::invalid_argument);
}
