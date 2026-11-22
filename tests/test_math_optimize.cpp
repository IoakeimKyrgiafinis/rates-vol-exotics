#include "rvx/math/optimize.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace rvx::math;

TEST(LevenbergMarquardt, ConvergesOnRosenbrock) {
    // r = (10 (x1 - x0^2), 1 - x0): unique zero at (1, 1).
    auto r = [](const Eigen::VectorXd& x) {
        Eigen::VectorXd v(2);
        v << 10.0 * (x(1) - x(0) * x(0)), 1.0 - x(0);
        return v;
    };
    Eigen::VectorXd x0(2);
    x0 << -1.2, 1.0;
    const auto res = levenberg_marquardt(r, x0, 200);
    EXPECT_TRUE(res.converged);
    EXPECT_FALSE(res.stalled);
    // Forward-difference Jacobian (h = 1e-6) limits the solution to ~1e-6.
    EXPECT_NEAR(res.x(0), 1.0, 1e-5);
    EXPECT_NEAR(res.x(1), 1.0, 1e-5);
}

TEST(LevenbergMarquardt, NonZeroResidualMinimumIsConverged) {
    // Linear least squares with an inconsistent system: the minimum has cost > 0 and r orthogonal
    // to J, so the gradient test (not a zero cost) must declare convergence.
    auto r = [](const Eigen::VectorXd& x) {
        Eigen::VectorXd v(3);
        v << x(0) - 1.0, x(0) - 2.0, x(0) - 4.0;
        return v;
    };
    const auto res = levenberg_marquardt(r, Eigen::VectorXd::Constant(1, 10.0), 100);
    EXPECT_TRUE(res.converged);
    EXPECT_FALSE(res.stalled);
    EXPECT_NEAR(res.x(0), 7.0 / 3.0, 1e-6); // FD Jacobian of a linear map is exact up to rounding
    EXPECT_GT(res.fx, 1.0);
}

TEST(LevenbergMarquardt, StuckStartIsNotReportedConverged) {
    // The residual decreases with slope -1 inside a +-2e-6 window around the start (what the
    // forward-difference Jacobian sees) but jumps to 10 for any larger move: no trial step can
    // reduce the cost while the gradient is clearly non-zero. The old code returned converged.
    const double xs = 0.3;
    auto r = [&](const Eigen::VectorXd& x) {
        const double d = x(0) - xs;
        return Eigen::VectorXd::Constant(1, std::abs(d) <= 2e-6 ? 1.0 - d : 10.0);
    };
    const auto res = levenberg_marquardt(r, Eigen::VectorXd::Constant(1, xs), 100);
    EXPECT_FALSE(res.converged);
    EXPECT_TRUE(res.stalled);
    EXPECT_GT(res.gradient_measure, 0.5);
}

TEST(LevenbergMarquardt, IterationLimitIsNeitherConvergedNorStalled) {
    auto r = [](const Eigen::VectorXd& x) {
        Eigen::VectorXd v(2);
        v << 10.0 * (x(1) - x(0) * x(0)), 1.0 - x(0);
        return v;
    };
    Eigen::VectorXd x0(2);
    x0 << -1.2, 1.0;
    const auto res = levenberg_marquardt(r, x0, 2);
    EXPECT_FALSE(res.converged);
    EXPECT_FALSE(res.stalled);
    EXPECT_EQ(res.iterations, 2);
}
