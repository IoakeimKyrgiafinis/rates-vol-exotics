#include "rvx/math/normal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

using namespace rvx::math;

TEST(Normal, CdfKnownValues) {
    EXPECT_NEAR(norm_cdf(0.0), 0.5, 1e-15);
    EXPECT_NEAR(norm_cdf(1.959963984540054), 0.975, 1e-12);
    EXPECT_NEAR(norm_cdf(-3.0), 0.0013498980316301, 1e-14);
}

TEST(Normal, InverseRoundTrip) {
    for (double u : {1e-10, 1e-4, 0.01, 0.3, 0.5, 0.77, 0.99, 1.0 - 1e-9}) {
        EXPECT_NEAR(norm_cdf(inv_norm_cdf(u)), u, 1e-13 * std::max(1.0, u / (1.0 - u)));
    }
}
