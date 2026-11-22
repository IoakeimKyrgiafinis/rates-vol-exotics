#include "rvx/math/normal.hpp"
#include "rvx/model/bachelier.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace rvx::model;
using rvx::math::norm_cdf;
using rvx::math::norm_pdf;

TEST(Bachelier, PriceMatchesTextbookFormulaAndParity) {
    const double A = 4.3;
    for (double F : {-0.005, 0.02, 0.045}) {
        for (double dK : {-0.02, -0.003, 0.0, 0.004, 0.015}) {
            const double K = F + dK;
            for (double T : {0.25, 2.0, 10.0}) {
                for (double sig : {0.002, 0.01, 0.025}) {
                    const double s = sig * std::sqrt(T), d = (F - K) / s;
                    const double call = A * ((F - K) * norm_cdf(d) + s * norm_pdf(d));
                    const double put = A * ((K - F) * norm_cdf(-d) + s * norm_pdf(d));
                    // Same formula rearranged (intrinsic + symmetric time value): rounding only.
                    EXPECT_NEAR(bachelier_price(F, K, T, sig, A, true), call, 1e-15 * A);
                    EXPECT_NEAR(bachelier_price(F, K, T, sig, A, false), put, 1e-15 * A);
                    EXPECT_NEAR(bachelier_price(F, K, T, sig, A, true) - bachelier_price(F, K, T, sig, A, false),
                                A * (F - K), 1e-15 * A);
                }
            }
        }
    }
    EXPECT_THROW((void)bachelier_price(0.03, 0.03, 1.0, -0.01, 1.0, true), std::invalid_argument);
    EXPECT_THROW((void)bachelier_price(0.03, 0.03, -1.0, 0.01, 1.0, true), std::invalid_argument);
}

TEST(Bachelier, ImpliedVolRoundTrip) {
    // Spec item 7: across strikes and vols, calls and puts (ITM and OTM).
    // Conditioning: the inversion works on the time value tv = price/A - intrinsic, which carries
    // an absolute rounding error of ~2 eps (price/A). Since d ln(tv) / d ln(sigma) >= 1, the vol's
    // relative error is at most that of tv: tolerance 1e-12 + 8 eps (price/A) / tv (relative).
    // Cases whose time value is lost to rounding or underflow (tv < 1e3 eps price) are skipped.
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double F = 0.04, A = 7.5;
    int checked = 0;
    for (double dK : {-0.03, -0.01, -0.002, 0.0, 0.0005, 0.005, 0.02, 0.04}) {
        for (double T : {0.1, 1.0, 5.0, 30.0}) {
            for (double sig_bp : {1.0, 20.0, 80.0, 150.0, 400.0}) {
                const double sig = sig_bp * 1e-4;
                for (bool call : {true, false}) {
                    const double v = bachelier_price(F, F + dK, T, sig, A, call) / A;
                    const double tv = v - std::max((call ? 1.0 : -1.0) * -dK, 0.0);
                    if (!(tv > 1e3 * eps * v) || tv < 1e-280) continue;
                    const double iv = bachelier_implied_vol(v * A, F, F + dK, T, A, call);
                    EXPECT_NEAR(iv, sig, sig * (1e-12 + 8.0 * eps * v / tv)) << dK << " " << T << " " << sig_bp << " " << call;
                    ++checked;
                }
            }
        }
    }
    EXPECT_GT(checked, 200);
}

TEST(Bachelier, ImpliedVolOutsideBoundsIsNaN) {
    const double F = 0.03, K = 0.02, A = 2.0;
    EXPECT_TRUE(std::isnan(bachelier_implied_vol(0.9 * A * (F - K), F, K, 1.0, A, true))); // below intrinsic
    EXPECT_TRUE(std::isnan(bachelier_implied_vol(-1e-4, F, F, 1.0, A, true)));               // negative
    EXPECT_TRUE(std::isnan(bachelier_implied_vol(std::nan(""), F, K, 1.0, A, true)));
    EXPECT_TRUE(std::isnan(bachelier_implied_vol(0.01, F, K, 0.0, A, true)));                // T = 0
    EXPECT_TRUE(std::isnan(bachelier_implied_vol(0.01, F, K, 1.0, -1.0, true)));             // bad annuity
    EXPECT_EQ(bachelier_implied_vol(A * (F - K), F, K, 1.0, A, true), 0.0);                   // at intrinsic
    // ATM closed form: price = A sigma sqrt(T / 2 pi).
    const double sig = 0.0123;
    EXPECT_NEAR(bachelier_implied_vol(A * sig * std::sqrt(2.0 / (2.0 * std::numbers::pi)), F, F, 2.0, A, false), sig, 1e-16);
}
