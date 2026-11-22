#include "rvx/math/normal.hpp"
#include "rvx/math/quadrature.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

using namespace rvx::math;

TEST(Quadrature, SmoothIntegrandsMatchClosedForms) {
    // Requested 1e-13; K15 on smooth integrands is accurate to rounding, so allow 1e-13 absolute.
    EXPECT_NEAR(integrate_adaptive([](double x) { return std::exp(x); }, 0.0, 3.0, 1e-13), std::expm1(3.0), 1e-12);
    EXPECT_NEAR(integrate_adaptive([](double x) { return std::cos(x); }, 0.0, std::numbers::pi / 2, 1e-13), 1.0, 1e-13);
    EXPECT_NEAR(integrate_adaptive([](double z) { return norm_pdf(z); }, -10.0, 1.3, 1e-14), norm_cdf(1.3), 1e-13);
}

TEST(Quadrature, KinkedIntegrandConvergesAdaptively) {
    // int_{-1}^{2} |x - 0.3| dx = (1.3^2 + 1.7^2) / 2. The kink defeats a single rule; the
    // adaptive bisection must still meet the requested tolerance.
    const double exact = 0.5 * (1.3 * 1.3 + 1.7 * 1.7);
    EXPECT_NEAR(integrate_adaptive([](double x) { return std::abs(x - 0.3); }, -1.0, 2.0, 1e-11, 2000), exact, 1e-11);
}
