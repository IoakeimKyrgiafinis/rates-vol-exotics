#include "rvx/math/brownian_bridge.hpp"
#include "rvx/math/sobol.hpp"

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <set>

using namespace rvx::math;

TEST(Sobol, PolynomialsArePrimitiveAndOrdered) {
    const auto polys = primitive_polynomials(500);
    ASSERT_EQ(polys.size(), 500u);
    for (const auto& p : polys) {
        const std::uint64_t full = (std::uint64_t{1} << p.degree) | (std::uint64_t{p.a} << 1) | 1u;
        EXPECT_TRUE(is_primitive(full, p.degree));
    }
    // Known counts: phi(2^s - 1)/s primitive polynomials of degree s.
    EXPECT_EQ(polys[0].degree, 1u);
    EXPECT_EQ(polys[1].degree, 2u);
    EXPECT_EQ(polys[3].degree, 3u);
    EXPECT_EQ(polys[5].degree, 4u);
    EXPECT_EQ(polys[11].degree, 5u);
    EXPECT_EQ(polys[12].degree, 6u);
    EXPECT_FALSE(is_primitive(0b10101, 4)); // x^4+x^2+1 = (x^2+x+1)^2
}

TEST(Sobol, EachDimensionIsAZeroOneNet) {
    // First 2^m points of every 1-D projection hit each 2^-m cell exactly once.
    const std::size_t dims = 600;
    const unsigned m = 10;
    SobolSequence seq(dims);
    std::vector<std::vector<int>> counts(dims, std::vector<int>(1u << m, 0));
    std::vector<double> u(dims);
    for (std::size_t i = 0; i < (1u << m); ++i) {
        seq.next(u);
        for (std::size_t d = 0; d < dims; ++d) counts[d][static_cast<std::size_t>(u[d] * (1u << m))]++;
    }
    for (std::size_t d = 0; d < dims; ++d) {
        for (int c : counts[d]) ASSERT_EQ(c, 1) << "dimension " << d;
    }
}

TEST(Sobol, FirstTwoDimensionsFormZeroMTwoNet) {
    for (std::uint64_t seed : {0ull, 12345ull}) { // digital shift keeps the net property
        const unsigned m = 8;
        SobolSequence seq(2, seed);
        std::vector<std::array<double, 2>> pts;
        std::vector<double> u(2);
        for (std::size_t i = 0; i < (1u << m); ++i) {
            seq.next(u);
            pts.push_back({u[0], u[1]});
        }
        for (unsigned a = 0; a <= m; ++a) {
            const unsigned b = m - a;
            std::set<std::pair<std::size_t, std::size_t>> boxes;
            for (auto& p : pts) {
                boxes.insert({static_cast<std::size_t>(p[0] * (1u << a)), static_cast<std::size_t>(p[1] * (1u << b))});
            }
            EXPECT_EQ(boxes.size(), std::size_t{1} << m) << "a=" << a;
        }
    }
}

TEST(Sobol, ScrambledPointsStayInsideUnitInterval) {
    SobolSequence seq(50, 99);
    std::vector<double> u(50);
    for (int i = 0; i < 1000; ++i) {
        seq.next(u);
        for (double x : u) {
            ASSERT_GT(x, 0.0);
            ASSERT_LT(x, 1.0);
        }
    }
}

TEST(BrownianBridge, MapIsOrthogonal) {
    // The bridge maps iid N(0,1) to iid N(0,1) increments, so its matrix A
    // must satisfy A A^T = I, on uniform and non-uniform grids.
    for (const auto& times : {std::vector<double>{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7},
                              std::vector<double>{0.01, 0.25, 0.26, 0.5, 0.9, 1.0, 1.7, 2.0, 2.05}}) {
        const BrownianBridge bb(times);
        const std::size_t n = times.size();
        Eigen::MatrixXd A(n, n);
        std::vector<double> e(n), out(n);
        for (std::size_t j = 0; j < n; ++j) {
            std::fill(e.begin(), e.end(), 0.0);
            e[j] = 1.0;
            bb.transform(e, out);
            for (std::size_t i = 0; i < n; ++i) A(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = out[i];
        }
        const Eigen::MatrixXd I = A * A.transpose();
        EXPECT_TRUE(I.isIdentity(1e-12)) << I;
    }
}

TEST(BrownianBridge, FirstVariateSetsTerminalValue) {
    const std::vector<double> times{0.25, 0.5, 0.75, 1.0};
    const BrownianBridge bb(times);
    std::vector<double> z{1.3, 0.0, 0.0, 0.0}, out(4);
    bb.transform(z, out);
    double w = 0.0;
    for (std::size_t i = 0; i < 4; ++i) w += out[i] * std::sqrt(0.25);
    EXPECT_NEAR(w, 1.3, 1e-14); // W(1) = sqrt(1) * z0
}
