#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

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

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Phase 7 acceptance 1: the real SOFR curve path. Annual-fixed par rates read off discount factors in the Eris layout (one node per calendar day,
// t = days / 365 in ACT/365F years) and bootstrapped with coupon_freq = 1.
// ---------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

// A smooth synthetic zero curve in the Eris layout: z(t) = 3.5% + 1.2% (1 - e^{-t/7}) - 0.4% e^{-t/1.5}, P = exp(-z t) at t = d / 365 for every day
// d = 1 .. 40 * 365 + 10. Its forward rate is positive everywhere, so the DFs strictly decrease; integer years are nodes (365 i days), 1m / 3m / 6m are not.
double synthetic_zero(double t) { return 0.035 + 0.012 * (1.0 - std::exp(-t / 7.0)) - 0.004 * std::exp(-t / 1.5); }

DiscountCurve eris_layout_curve() {
    std::vector<double> t, p;
    for (int d = 1; d <= 40 * 365 + 10; ++d) {
        const double td = d / 365.0;
        t.push_back(td);
        p.push_back(std::exp(-synthetic_zero(td) * td));
    }
    return DiscountCurve(t, p);
}

// Independent of the bootstrap: S(T) = (1 - P(T)) / sum_{i=1..T} P(i).
double annual_par_rate(const DiscountCurve& c, int maturity) {
    double annuity = 0.0;
    for (int i = 1; i <= maturity; ++i) annuity += c.df(i);
    return (1.0 - c.df(maturity)) / annuity;
}

double money_market_yield(const DiscountCurve& c, double tenor) { return (1.0 / c.df(tenor) - 1.0) / tenor; }

struct ParQuotes {
    std::vector<double> tenors, yields;
};

// 1m, 3m, 6m money-market yields followed by the annual par rates at the given maturities.
ParQuotes real_style_quotes(const DiscountCurve& eris, const std::vector<int>& maturities) {
    ParQuotes q;
    for (const double t : {1.0 / 12.0, 0.25, 0.5}) {
        q.tenors.push_back(t);
        q.yields.push_back(money_market_yield(eris, t));
    }
    for (const int m : maturities) {
        q.tenors.push_back(m);
        q.yields.push_back(annual_par_rate(eris, m));
    }
    return q;
}

} // namespace

TEST(RealCurve, AnnualParRatesOnEveryYearReproduceDfsAndParRates) {
    const DiscountCurve eris = eris_layout_curve();
    std::vector<int> years(30);
    for (int i = 0; i < 30; ++i) years[static_cast<std::size_t>(i)] = i + 1;
    const ParQuotes q = real_style_quotes(eris, years);
    const auto c = bootstrap_par_curve(q.tenors, q.yields, 1);
    // With a par rate at every coupon date the bootstrap is the exact inverse of the par-rate formula: the DFs agree up to rounding (about 1e-15 after 30
    // accumulations). The spec bounds are 1e-10 for the DFs and 1e-12 for the par rates; the rates are compared through the bootstrapped curve's own
    // annuity, so this also proves every par bond reprices at par.
    for (int i = 1; i <= 30; ++i) {
        EXPECT_NEAR(c.df(i), eris.df(i), 1e-10) << i;
        EXPECT_NEAR(annual_par_rate(c, i), q.yields[static_cast<std::size_t>(i) + 2], 1e-12) << i;
        EXPECT_NEAR(par_instrument_price(c, i, q.yields[static_cast<std::size_t>(i) + 2], 1), 1.0, 1e-12) << i;
    }
    for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(par_instrument_price(c, q.tenors[k], q.yields[k], 1), 1.0, 1e-13) << k; // money-market points
    // The curve is built with annual coupons: the default semi-annual bootstrap of the same quotes is a different curve (checks that the frequency matters).
    EXPECT_GT(std::abs(bootstrap_par_curve(q.tenors, q.yields).df(10.0) - eris.df(10.0)), 1e-5);
}

TEST(RealCurve, SparsePillarsAreExactAtMoneyMarketPointsAndCloseElsewhere) {
    const DiscountCurve eris = eris_layout_curve();
    const std::vector<int> pillars{1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 30};
    const ParQuotes q = real_style_quotes(eris, pillars);
    const auto c = bootstrap_par_curve(q.tenors, q.yields, 1);
    // The 1m / 3m / 6m points are zero-coupon: reproduced exactly. The 1y par rate fixes P(1) exactly too.
    for (const double t : {1.0 / 12.0, 0.25, 0.5, 1.0}) EXPECT_NEAR(c.df(t), eris.df(t), 1e-14) << t;
    // Between the pillars the bootstrap interpolates the par rates linearly, so the DFs at the pillars after 2y carry the interpolation error of the par
    // curve. Spec target: < 0.5 bp in the zero rate at the pillars (measured 0.22 bp on this deliberately curved synthetic curve, printed below). At the
    // other integer years the error is the same interpolation error with no pillar to pin it: measured 0.91 bp, bound 1.5 bp (the real curve: 1.75 bp between the pillars, measured by the demo's monthly check).
    double worst_pillar = 0.0, worst_between = 0.0;
    for (int i = 1; i <= 30; ++i) {
        const double dz = std::abs(c.zero_rate(i) - eris.zero_rate(i)) * 1e4;
        const bool is_pillar = std::find(pillars.begin(), pillars.end(), i) != pillars.end();
        double& worst = is_pillar ? worst_pillar : worst_between;
        worst = std::max(worst, dz);
    }
    std::printf("[RealCurve] synthetic sparse pillars: max |dz| at pillars %.4f bp, at the other integer years %.4f bp\n", worst_pillar, worst_between);
    EXPECT_LT(worst_pillar, 0.5);
    EXPECT_LT(worst_between, 1.5);
}

TEST(RealCurve, CommittedSofrParFileLoadsWithAnnualCoupons) {
    const auto q = rvx::market::load_par_curve_csv(RVX_MARKET_DIR "/real/sofr_par_2026-11-20.csv");
    EXPECT_EQ(q.coupon_freq, 1);
    ASSERT_EQ(q.tenors.size(), 15u);
    ASSERT_EQ(q.par_yields.size(), 15u);
    EXPECT_NEAR(q.tenors[0], 1.0 / 12.0, 1e-15);
    EXPECT_EQ(q.tenors[2], 0.5);
    EXPECT_EQ(q.tenors.back(), 30.0);
    for (std::size_t i = 1; i < q.tenors.size(); ++i) EXPECT_GT(q.tenors[i], q.tenors[i - 1]);
    for (const double y : q.par_yields) EXPECT_TRUE(y > 0.03 && y < 0.06) << y; // a plausible SOFR curve, Nov 2026
    const auto c = bootstrap_par_curve(q.tenors, q.par_yields, q.coupon_freq);
    for (std::size_t i = 0; i < q.tenors.size(); ++i)
        EXPECT_NEAR(par_instrument_price(c, q.tenors[i], q.par_yields[i], q.coupon_freq), 1.0, 1e-12) << q.tenors[i];
}

namespace {

std::string write_par_file(const std::string& name, const std::string& comments, const char* eol = "\n") {
    const auto path = (std::filesystem::temp_directory_path() / name).string();
    std::ofstream out(path, std::ios::binary);
    std::string text = comments + "tenor_years,par_yield\n0.5,0.04\n1,0.041\n2,0.042\n";
    for (std::size_t pos = 0; (pos = text.find('\n', pos)) != std::string::npos; pos += std::strlen(eol)) text.replace(pos, 1, eol);
    out << text;
    return path;
}

} // namespace

TEST(ParCurveCsv, CouponFreqDirectiveIsOptionalAndDefaultsToTwo) {
    namespace m = rvx::market;
    EXPECT_EQ(m::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv").coupon_freq, 2); // existing fixtures: unchanged
    EXPECT_EQ(m::load_par_curve_csv(write_par_file("rvx_par_none.csv", "# a comment\n")).coupon_freq, 2);
    EXPECT_EQ(m::load_par_curve_csv(write_par_file("rvx_par_colon.csv", "# coupon_freq: 1\n")).coupon_freq, 1);
    EXPECT_EQ(m::load_par_curve_csv(write_par_file("rvx_par_eq.csv", "#coupon_freq=4\n")).coupon_freq, 4);
    EXPECT_EQ(m::load_par_curve_csv(write_par_file("rvx_par_spaces.csv", "   #   coupon_freq   :   12  \n")).coupon_freq, 12);
    EXPECT_EQ(m::load_par_curve_csv(write_par_file("rvx_par_crlf.csv", "# coupon_freq: 1\n", "\r\n")).coupon_freq, 1);
    // a comment that merely starts with the word is not a directive
    EXPECT_EQ(m::load_par_curve_csv(write_par_file("rvx_par_text.csv", "# coupon_freq is read from the next line\n# coupon_freq 1\n")).coupon_freq, 2);
    const auto q = m::load_par_curve_csv(write_par_file("rvx_par_data.csv", "# coupon_freq: 1\n"));
    EXPECT_EQ(q.tenors.size(), 3u); // the data rows are unaffected by the directive
    EXPECT_EQ(q.par_yields[2], 0.042);
}

TEST(ParCurveCsv, BadCouponFreqDirectiveThrowsNamingFileAndLine) {
    namespace m = rvx::market;
    for (const char* bad : {"# coupon_freq: x\n", "# coupon_freq: 0\n", "# coupon_freq: 13\n", "# coupon_freq: 1.5\n", "# coupon_freq:\n", "# coupon_freq: 1 2\n"}) {
        const auto path = write_par_file("rvx_par_bad.csv", std::string("# first line\n") + bad);
        try {
            (void)m::load_par_curve_csv(path);
            ADD_FAILURE() << "no throw for " << bad;
        } catch (const std::invalid_argument& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("rvx_par_bad.csv:2:"), std::string::npos) << msg;
            EXPECT_NE(msg.find("coupon_freq"), std::string::npos) << msg;
        }
    }
    EXPECT_THROW((void)m::load_par_curve_csv(write_par_file("rvx_par_twice.csv", "# coupon_freq: 1\n# coupon_freq: 2\n")), std::invalid_argument);
}
