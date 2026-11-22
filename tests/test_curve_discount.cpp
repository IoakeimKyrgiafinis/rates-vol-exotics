#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

using namespace rvx::curve;

TEST(DiscountCurve, ExactAtPillarsAndDfZeroIsOne) {
    const std::vector<double> t{0.25, 1.0, 2.0, 5.0, 10.0};
    const std::vector<double> p{0.99, 0.96, 0.92, 0.80, 0.62};
    const DiscountCurve c(t, p);
    EXPECT_EQ(c.df(0.0), 1.0);
    // exp(log(P)) round trip: 2 ulp.
    for (std::size_t i = 0; i < t.size(); ++i) EXPECT_NEAR(c.df(t[i]), p[i], 4e-16);
}

TEST(DiscountCurve, LogLinearInterpolationAndPiecewiseFlatForwards) {
    const std::vector<double> t{0.25, 1.0, 2.0, 5.0, 10.0};
    const std::vector<double> p{0.99, 0.96, 0.92, 0.80, 0.62};
    const DiscountCurve c(t, p);
    // Independent forwards per segment: ln(P_{i-1}/P_i)/(t_i - t_{i-1}), with P_{-1} = 1 at t = 0.
    std::vector<double> f(t.size());
    double tp = 0.0, pp = 1.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        f[i] = std::log(pp / p[i]) / (t[i] - tp);
        tp = t[i];
        pp = p[i];
    }
    tp = 0.0;
    pp = 1.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        for (double w : {0.0, 0.1, 0.37, 0.5, 0.9, 0.999}) {
            const double s = tp + w * (t[i] - tp);
            // Forward is constant on the segment (right-continuous at its left end): rounding only.
            EXPECT_NEAR(c.fwd(s), f[i], 1e-14) << "segment " << i << " w " << w;
            // Log-linear DF: P(s) = P_{i-1}^{1-w} P_i^w.
            EXPECT_NEAR(c.df(s), std::pow(pp, 1.0 - w) * std::pow(p[i], w), 1e-15);
        }
        tp = t[i];
        pp = p[i];
    }
    // Right-continuity at a pillar: fwd(t_i) belongs to the next segment.
    EXPECT_NEAR(c.fwd(1.0), f[2], 1e-14);
    // Extrapolation beyond the last pillar: flat last forward.
    EXPECT_NEAR(c.fwd(25.0), f.back(), 1e-14);
    EXPECT_NEAR(c.df(25.0), p.back() * std::exp(-f.back() * 15.0), 1e-15);
    // zero rate, simple forward rate.
    EXPECT_NEAR(c.zero_rate(2.0), -std::log(0.92) / 2.0, 1e-15);
    EXPECT_NEAR(c.zero_rate(0.0), f[0], 1e-15);
    EXPECT_NEAR(c.fwd_rate(1.0, 2.0), (0.96 / 0.92 - 1.0), 1e-15);
}

TEST(DiscountCurve, FromZeroRates) {
    const std::vector<double> t{0.5, 1.0, 3.0};
    const std::vector<double> z{0.04, 0.042, 0.045};
    const auto c = DiscountCurve::from_zero_rates(t, z);
    for (std::size_t i = 0; i < t.size(); ++i) EXPECT_NEAR(c.zero_rate(t[i]), z[i], 1e-15);
}

TEST(DiscountCurve, InvalidInputsThrow) {
    EXPECT_THROW(DiscountCurve({1.0, 0.5}, {0.99, 0.98}), std::invalid_argument);   // non-monotone pillars
    EXPECT_THROW(DiscountCurve({1.0, 1.0}, {0.99, 0.98}), std::invalid_argument);   // repeated pillar
    EXPECT_THROW(DiscountCurve({0.0, 1.0}, {1.0, 0.98}), std::invalid_argument);    // t <= 0
    EXPECT_THROW(DiscountCurve({1.0, 2.0}, {0.99, -0.1}), std::invalid_argument);   // DF <= 0
    EXPECT_THROW(DiscountCurve({1.0, 2.0}, {1.01, 0.98}), std::invalid_argument);   // DF > 1
    EXPECT_THROW(DiscountCurve({1.0, 2.0}, {0.99}), std::invalid_argument);         // size mismatch
    EXPECT_THROW(DiscountCurve({}, {}), std::invalid_argument);
    const DiscountCurve c({1.0}, {0.97});
    EXPECT_THROW((void)c.df(-0.1), std::invalid_argument);
    EXPECT_THROW((void)c.fwd_rate(2.0, 1.0), std::invalid_argument);
    const std::vector<double> ten{1.0, 0.5}, y{0.04, 0.04};
    EXPECT_THROW((void)bootstrap_par_curve(ten, y), std::invalid_argument);          // non-monotone tenors
    const std::vector<double> ten2{0.5, 1.25}, y2{0.04, 0.04};
    EXPECT_THROW((void)bootstrap_par_curve(ten2, y2), std::invalid_argument);        // off the coupon grid
}

TEST(Bootstrap, RepricesFixtureParInstruments) {
    const auto q = rvx::market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv");
    ASSERT_GE(q.tenors.size(), 10u);
    const auto c = bootstrap_par_curve(q.tenors, q.par_yields);
    for (std::size_t i = 0; i < q.tenors.size(); ++i) {
        // Spec: reprice every input to 1e-10 (the bootstrap is exact up to ~60 additions of rounding).
        EXPECT_NEAR(par_instrument_price(c, q.tenors[i], q.par_yields[i]), 1.0, 1e-10) << "tenor " << q.tenors[i];
    }
    // Pillars are exact: DF at each money-market pillar equals 1/(1 + y T) independently.
    for (std::size_t i = 0; i < q.tenors.size() && q.tenors[i] < 1.0; ++i)
        EXPECT_NEAR(c.df(q.tenors[i]), 1.0 / (1.0 + q.par_yields[i] * q.tenors[i]), 1e-15);
}

TEST(Bootstrap, FlatParCurveGivesGeometricDiscountFactors) {
    // Flat semi-annual par yield y: every par bond prices at par iff P(j/2) = (1 + y/2)^-j
    // (independent closed form); money-market tenor 0.5 also gives 1/(1 + y/2).
    const double y = 0.05;
    const std::vector<double> ten{0.5, 1.0, 2.0, 5.0, 10.0, 30.0};
    const std::vector<double> ys(ten.size(), y);
    const auto c = bootstrap_par_curve(ten, ys);
    for (int j = 1; j <= 60; ++j) EXPECT_NEAR(c.df(j / 2.0), std::pow(1.0 + y / 2.0, -j), 1e-13) << j;
    // Annual coupons: P(j) = (1 + y)^-j.
    const std::vector<double> ten_a{1.0, 3.0, 10.0}, ys_a(3, y);
    const auto ca = bootstrap_par_curve(ten_a, ys_a, 1);
    for (int j = 1; j <= 10; ++j) EXPECT_NEAR(ca.df(j), std::pow(1.0 + y, -j), 1e-13) << j;
}

TEST(Bootstrap, ParYieldsLinearlyInterpolatedOnCouponGrid) {
    // 1y at 4%, 3y at 5%: the 2y coupon date uses a 4.5% par yield. Check P(2) against a hand
    // bootstrap: P(0.5) and P(1) from the first par bond (MM 6m = 4%), P(1.5) at 4.25%, P(2) at 4.5%.
    const std::vector<double> ten{0.5, 1.0, 3.0}, ys{0.04, 0.04, 0.05};
    const auto c = bootstrap_par_curve(ten, ys);
    const double p05 = 1.0 / 1.02;
    const double p10 = (1.0 - 0.02 * p05) / 1.02;
    const double p15 = (1.0 - 0.02125 * (p05 + p10)) / 1.02125;
    const double p20 = (1.0 - 0.0225 * (p05 + p10 + p15)) / 1.0225;
    EXPECT_NEAR(c.df(1.0), p10, 1e-15);
    EXPECT_NEAR(c.df(1.5), p15, 1e-15);
    EXPECT_NEAR(c.df(2.0), p20, 1e-15);
}
