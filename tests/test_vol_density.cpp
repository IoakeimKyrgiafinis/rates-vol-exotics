#include "rvx/math/normal.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_density.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace rvx::vol;

TEST(SabrDensity, LongExpiryHighVolOfVolHasNegativeDensity) {
    // beta = 0, T = 20, alpha = 1% (100 bp), rho = -0.5, nu = 0.8: the Hagan expansion's smile is so convex that the implied call
    // prices are not convex in K. Measured (documented in docs/results.md): minimum density about -1.8 per unit rate at K - F ~ -340 bp
    // (the peak is ~80), and the density integrates to ~1.24 over +-5 ATM standard deviations, i.e. it is not a probability density.
    const double F = 0.03, T = 20.0;
    const SabrParams p{0.01, 0.0, -0.5, 0.8, 0.0};
    const double s = 0.01 * std::sqrt(T);
    const auto r = density_check(F, T, p, F - 5.0 * s, F + 5.0 * s, 2001);
    EXPECT_GT(r.n_negative, 100);
    EXPECT_EQ(static_cast<std::size_t>(r.n_negative), r.negative_strikes.size());
    EXPECT_LT(r.min_density, -1.0);
    EXPECT_LT(r.min_density_strike, F);                    // rho < 0: the left wing
    EXPECT_GT(r.min_density_strike, F - 0.05);
    EXPECT_GT(r.integral, 1.05);                           // more than unit mass: a signature of the arbitrage
    EXPECT_NEAR(r.integral, r.expected_mass, 1e-4 * r.integral); // the two mass computations agree (second differences vs slope of price)
    for (double K : r.negative_strikes) EXPECT_TRUE(K >= F - 5.0 * s && K <= F + 5.0 * s);
    EXPECT_TRUE(std::is_sorted(r.negative_strikes.begin(), r.negative_strikes.end()));
    // mirror image: the sign of rho flips the wing, not the existence of the problem
    const SabrParams pm{0.01, 0.0, 0.5, 0.8, 0.0};
    const auto m = density_check(F, T, pm, F - 5.0 * s, F + 5.0 * s, 2001);
    EXPECT_NEAR(m.min_density, r.min_density, 1e-6 * std::abs(r.min_density));
    EXPECT_GT(m.min_density_strike, F);
    // a huge tolerance suppresses the flags but not the minimum
    const auto lax = density_check(F, T, p, F - 5.0 * s, F + 5.0 * s, 2001, 100.0);
    EXPECT_EQ(lax.n_negative, 0);
    EXPECT_EQ(lax.min_density, r.min_density);
    std::printf("[ info ] SABR beta=0 T=20 alpha=1%% rho=-0.5 nu=0.8: min density %.3f at K-F=%.0f bp, %d of %zu nodes below -1e-6, integral %.4f\n",
                r.min_density, 1e4 * (r.min_density_strike - F), r.n_negative, r.density.size(), r.integral);
}

TEST(SabrDensity, BenignSmileHasNoNegativeDensity) {
    // T = 1, nu = 0.3: the expansion is accurate, the density is positive everywhere on +-8 ATM standard deviations and integrates to 1.
    const double F = 0.03, T = 1.0;
    const SabrParams p{0.01, 0.0, -0.3, 0.3, 0.0};
    const double s = 0.01;
    const auto r = density_check(F, T, p, F - 8.0 * s, F + 8.0 * s, 4001);
    EXPECT_EQ(r.n_negative, 0);
    EXPECT_TRUE(r.negative_strikes.empty());
    EXPECT_GT(r.min_density, -1e-6);
    EXPECT_NEAR(r.integral, 1.0, 1e-4); // 8 standard deviations on the left, ~ 8 on the right (the wings are fatter than normal)
    EXPECT_NEAR(r.integral, r.expected_mass, 1e-6);
    // beta = 0.5 on a positive strike grid is fine too
    const SabrParams p5{0.0577, 0.5, -0.3, 0.3, 0.0};
    const auto r5 = density_check(F, T, p5, 0.002, 0.07, 1001);
    EXPECT_EQ(r5.n_negative, 0);
    // a shifted beta = 0.5 smile may extend below zero
    const SabrParams ps{0.0577, 0.5, -0.3, 0.3, 0.03};
    const auto rs = density_check(F, T, ps, -0.02, 0.07, 1001);
    EXPECT_EQ(rs.n_negative, 0);
}

TEST(SabrDensity, NuToZeroGivesTheNormalPdf) {
    // beta = 0, nu = 0: sigma_N = alpha at every strike, so the call is Bachelier with constant vol and d2C/dK2 = phi((K - F)/s)/s,
    // s = alpha sqrt(T). The central second difference has error h^2 p''''/12 <= (h/s)^2 peak / 4 (p'''' <= 3 peak / s^4);
    // with h = s/1000 that is 2.5e-7 of the peak, rounding ~ eps C / h^2 ~ 1e-10 of the peak. Tolerance 1e-6 of the peak.
    const double F = 0.02, T = 4.0, alpha = 0.008;
    const double s = alpha * std::sqrt(T);
    for (double nu : {0.0, 1e-8}) {
        const SabrParams p{alpha, 0.0, -0.4, nu, 0.0};
        const auto r = density_check(F, T, p, F - 6.0 * s, F + 6.0 * s, 12001);
        const double peak = 1.0 / (std::sqrt(2.0 * 3.14159265358979323846) * s);
        double worst = 0.0;
        for (std::size_t i = 0; i < r.strikes.size(); ++i)
            worst = std::max(worst, std::abs(r.density[i] - rvx::math::norm_pdf((r.strikes[i] - F) / s) / s));
        EXPECT_LT(worst, 1e-6 * peak) << "nu=" << nu;
        EXPECT_EQ(r.n_negative, 0);
        EXPECT_NEAR(r.max_density, peak, 1e-6 * peak);
        EXPECT_NEAR(r.integral, std::erf(6.0 / std::sqrt(2.0)), 1e-6);
    }
}

TEST(SabrDensity, InvalidInputsThrow) {
    const SabrParams p{0.01, 0.0, -0.3, 0.3, 0.0};
    EXPECT_THROW((void)density_check(0.03, 1.0, p, 0.02, 0.04, 4), std::invalid_argument);
    EXPECT_THROW((void)density_check(0.03, 1.0, p, 0.04, 0.02, 100), std::invalid_argument);
    EXPECT_THROW((void)density_check(0.03, 1.0, p, 0.03, 0.03, 100), std::invalid_argument);
    EXPECT_THROW((void)density_check(0.03, 0.0, p, 0.02, 0.04, 100), std::invalid_argument);
    EXPECT_THROW((void)density_check(0.03, 1.0, p, 0.02, 0.04, 100, -1.0), std::invalid_argument);
    EXPECT_THROW((void)density_check(0.03, 1.0, SabrParams{-0.01, 0.0, 0.0, 0.1, 0.0}, 0.02, 0.04, 100), std::invalid_argument);
    EXPECT_THROW((void)density_check(0.03, 1.0, SabrParams{0.05, 0.5, 0.0, 0.1, 0.0}, -0.01, 0.04, 100), std::invalid_argument); // K <= 0, beta > 0
}
