// Phase 3 acceptance 1 (bond formula, G series, y_bar), 2a (G2++ state map) and the model part of 8 (input validation).
#include "rvx/model/cheyette.hpp"
#include "rvx/model/g2pp.hpp"

#include "cheyette_test_support.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>

using namespace rvx;
using model::CheyetteModel;
using model::CheyetteParams;
using model::CheyetteY;

namespace {

template <class F>
void expect_invalid(F&& f, const std::string& what) {
    try {
        f();
        FAIL() << "expected std::invalid_argument mentioning '" << what << "'";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find(what), std::string::npos) << "message: " << e.what();
    }
}

CheyetteModel make_model(const CheyetteParams& p) { return CheyetteModel(test::sample_curve(), p); }

} // namespace

TEST(CheyetteModel, BondAtZeroStateIsTheInitialCurve) {
    // P(0, T | x = 0, y = 0) = P(0, T) / P(0, 0) exp(0) is the curve itself; and for t > 0 the zero state gives the forward discount P(0, T) / P(0, t).
    const auto curve = test::sample_curve();
    const CheyetteModel m(curve, test::cheyette_params(10.0));
    for (double T : {0.1, 0.25, 1.0, 2.7, 5.0, 10.0, 17.3, 30.0}) {
        EXPECT_NEAR(m.zcb(0.0, T, 0.0, 0.0, CheyetteY{}) / curve.df(T), 1.0, 1e-15) << "T = " << T;
        for (double t : {0.5, 3.0}) {
            if (T < t) continue;
            EXPECT_NEAR(m.zcb(t, T, 0.0, 0.0, CheyetteY{}) / (curve.df(T) / curve.df(t)), 1.0, 1e-15);
        }
    }
    EXPECT_DOUBLE_EQ(m.zcb(2.0, 2.0, 0.3, -0.1, CheyetteY{1e-3, 2e-4, 5e-4}), 1.0); // P(t, t) = 1 for any state
}

TEST(CheyetteModel, GSeriesIsContinuousAtKappaToZero) {
    // The series branch (|kappa tau| < 1e-6) and the expm1 branch meet: compare both sides of the switch with a long-double reference.
    auto ref = [](double kappa, double tau) {
        const long double z = static_cast<long double>(kappa) * tau;
        return static_cast<double>(-expm1l(-z) / static_cast<long double>(kappa));
    };
    for (double kappa : {1e-7, -1e-7, 3e-8}) {
        for (double zf : {0.5e-6, 0.999e-6, 1.001e-6, 2e-6}) {
            const double tau = zf / std::abs(kappa);
            EXPECT_NEAR(model::cheyette_G(kappa, tau) / ref(kappa, tau), 1.0, 2e-15) << "kappa = " << kappa << " kappa tau = " << zf;
        }
    }
    EXPECT_DOUBLE_EQ(model::cheyette_G(0.0, 7.3), 7.3);
    EXPECT_DOUBLE_EQ(model::cheyette_G(0.4, 0.0), 0.0);
    EXPECT_NEAR(model::cheyette_G(-0.02, 10.0), (std::exp(0.2) - 1.0) / 0.02, 1e-14);
    // tau (1 - z/2 + z^2/6) is the series: one more term would be z^3 / 24 ~ 4e-20 relative at the switch
    EXPECT_NEAR(model::cheyette_G(1e-9, 5.0) / 5.0, 1.0 - 0.5 * 5e-9, 1e-16);
    // same ratio helper used by y_bar
    EXPECT_NEAR(model::exp_decay_ratio(0.9e-6), -std::expm1(-0.9e-6) / 0.9e-6, 1e-15);
    EXPECT_DOUBLE_EQ(model::exp_decay_ratio(0.0), 1.0);
}

TEST(CheyetteModel, YBarClosedFormMatchesRk4OfTheOde) {
    // dy/dt = lambda(t)^2 [[1, c rho], [c rho, c^2]] - kappa y - y kappa, integrated with RK4, h = 1/400 (knots are multiples of h; the local
    // error of RK4 is (kappa h)^5 / 120-ish per step, ~1e-17, total below 1e-13): the closed form must agree to 1e-10 relative.
    const CheyetteParams p = test::cheyette_params();
    const CheyetteModel m = make_model(p);
    const double k1 = p.kappa1, k2 = p.kappa2, c = p.c, rho = p.rho;
    const int per_year = 400;
    const double h = 1.0 / per_year;
    double y11 = 0.0, y12 = 0.0, y22 = 0.0;
    auto rhs = [&](double lam, double a, double b_, double d, double& da, double& db, double& dd) {
        da = lam * lam - 2.0 * k1 * a;
        db = lam * lam * c * rho - (k1 + k2) * b_;
        dd = lam * lam * c * c - 2.0 * k2 * d;
    };
    int checked = 0;
    for (int i = 0; i < 14 * per_year; ++i) {
        const double t = i * h;
        const double lam = m.lambda(t + 0.5 * h); // constant on the step
        double a1, b1, d1, a2, b2, d2, a3, b3, d3, a4, b4, d4;
        rhs(lam, y11, y12, y22, a1, b1, d1);
        rhs(lam, y11 + 0.5 * h * a1, y12 + 0.5 * h * b1, y22 + 0.5 * h * d1, a2, b2, d2);
        rhs(lam, y11 + 0.5 * h * a2, y12 + 0.5 * h * b2, y22 + 0.5 * h * d2, a3, b3, d3);
        rhs(lam, y11 + h * a3, y12 + h * b3, y22 + h * d3, a4, b4, d4);
        y11 += h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4);
        y12 += h / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4);
        y22 += h / 6.0 * (d1 + 2 * d2 + 2 * d3 + d4);
        const double t1 = (i + 1) * h;
        if ((i + 1) % 50 == 0) { // every 0.125 years: knots, mid-segment points and the continuation beyond the last knot (10 -> 14)
            const CheyetteY y = m.y_bar(t1);
            EXPECT_NEAR(y.y11 / y11, 1.0, 1e-10) << "t = " << t1;
            EXPECT_NEAR(y.y12 / y12, 1.0, 1e-10) << "t = " << t1;
            EXPECT_NEAR(y.y22 / y22, 1.0, 1e-10) << "t = " << t1;
            ++checked;
        }
    }
    EXPECT_EQ(checked, 14 * 8);
    // y_bar(0) = 0, symmetric positive semi-definite everywhere
    const CheyetteY y0 = m.y_bar(0.0);
    EXPECT_EQ(y0.y11, 0.0);
    EXPECT_EQ(y0.y12, 0.0);
    EXPECT_EQ(y0.y22, 0.0);
    for (double t = 0.01; t < 15.0; t += 0.37) {
        const CheyetteY y = m.y_bar(t);
        EXPECT_GE(y.y11 * y.y22 - y.y12 * y.y12, -1e-18);
        EXPECT_GT(y.y11, 0.0);
    }
}

TEST(CheyetteModel, VolatilityMatrixStructureAndFloor) {
    const CheyetteParams p = test::cheyette_params(25.0);
    const CheyetteModel m = make_model(p);
    // lambda_k on (t_{k-1}, t_k]: left-open, right-closed; flat continuation; lambda_1 at t = 0
    EXPECT_EQ(m.lambda(0.0), 0.0055);
    EXPECT_EQ(m.lambda(1.0), 0.0055);
    EXPECT_EQ(m.lambda(1.0 + 1e-9), 0.0065);
    EXPECT_EQ(m.lambda(10.0), 0.0070);
    EXPECT_EQ(m.lambda(40.0), 0.0070);
    for (double s : {-0.02, 0.0, 0.013}) {
        const double x1 = 0.4 * s, x2 = 0.6 * s;
        const Eigen::Matrix2d sg = m.sigma_r(2.5, x1, x2);
        const double phi = 1.0 + 25.0 * s, lam = m.lambda(2.5);
        const Eigen::Matrix2d cov = sg * sg.transpose();
        EXPECT_NEAR(cov(0, 0), phi * phi * lam * lam, 1e-18);
        EXPECT_NEAR(cov(0, 1), phi * phi * lam * lam * p.c * p.rho, 1e-18);
        EXPECT_NEAR(cov(1, 1), phi * phi * lam * lam * p.c * p.c, 1e-18);
        EXPECT_EQ(sg(0, 1), 0.0);
    }
    // phi floor: 1 + b s < phi_min -> phi_min (here s = -0.05: raw 1 - 1.25 = -0.25)
    EXPECT_DOUBLE_EQ(m.phi(-0.05), 0.05);
    // raw 0.05 exactly at -0.038 in real arithmetic; in doubles 1 + 25 s cancels (1 - 0.95), so the raw value is 0.05 to within a few 1e-17 ... 1e-16
    // (rounding of 25 s, and of the sum: 4.4e-17 without FMA contraction, which the build disables; the old EXPECT_DOUBLE_EQ passed only through FMA)
    EXPECT_NEAR(m.phi(-0.038), 0.05, 2e-16);
    EXPECT_NEAR(m.phi(0.1), 3.5, 1e-15);
    const Eigen::Matrix2d sf = m.sigma_r(0.5, -0.04, -0.01);
    EXPECT_NEAR(sf(0, 0), 0.05 * 0.0055, 1e-18);
}

TEST(CheyetteModel, MatchesG2ppBondsUnderTheStateMap) {
    // Acceptance 2a. b = 0 and constant lambda: Cheyette with a = kappa1, b = kappa2, sigma = lambda, eta = c lambda is G2++. The Gaussian
    // state of the Cheyette model is x(t) = s(t) + (x_G(t), y_G(t)) with s the deterministic mean shift (documented in cheyette.hpp, closed
    // form in cheyette_test_support.hpp) and y = y_bar(t): bond prices agree to rounding (tolerance 1e-12 relative, observed ~1e-15).
    const auto curve = test::sample_curve();
    for (double lambda : {0.0040, 0.0085}) {
        const CheyetteParams p = test::cheyette_const_params(lambda);
        const CheyetteModel m(curve, p);
        const model::G2pp g2(curve, {p.kappa1, p.kappa2, lambda, p.c * lambda, p.rho});
        double worst = 0.0;
        for (double t : {0.25, 0.5, 1.0, 3.0, 7.0}) {
            const auto s = test::cheyette_mean_shift(p, lambda, t);
            const CheyetteY yb = m.y_bar(t);
            for (double T : {t, t + 0.5, t + 2.0, t + 10.0, 25.0}) {
                if (T < t) continue;
                for (const auto& st : {std::array<double, 2>{0.0, 0.0}, std::array<double, 2>{0.012, -0.006}, std::array<double, 2>{-0.02, 0.011}}) {
                    const double pc = m.zcb(t, T, s[0] + st[0], s[1] + st[1], yb);
                    const double pg = g2.zcb(t, T, st[0], st[1]);
                    worst = std::max(worst, std::abs(pc / pg - 1.0));
                }
            }
        }
        EXPECT_LT(worst, 1e-12) << "lambda = " << lambda;
    }
}

TEST(CheyetteModel, InputValidationNamesTheInput) {
    const auto curve = test::sample_curve();
    auto bad = [&](auto&& mutate, const char* what) {
        CheyetteParams p = test::cheyette_params();
        mutate(p);
        expect_invalid([&] { CheyetteModel(curve, p); }, what);
    };
    bad([](CheyetteParams& p) { p.kappa2 = p.kappa1; }, "kappa1");
    bad([](CheyetteParams& p) { p.kappa2 = p.kappa1 + 5e-7; }, "kappa1");
    bad([](CheyetteParams& p) { p.kappa1 = std::nan(""); }, "kappa1");
    bad([](CheyetteParams& p) { p.rho = 1.0; }, "rho");
    bad([](CheyetteParams& p) { p.rho = -1.0; }, "rho");
    bad([](CheyetteParams& p) { p.c = -0.1; }, "c must");
    bad([](CheyetteParams& p) { p.lambdas[2] = 0.0; }, "lambdas[2]");
    bad([](CheyetteParams& p) { p.lambdas[0] = -1e-3; }, "lambdas[0]");
    bad([](CheyetteParams& p) { p.knots[3] = p.knots[2]; }, "knots must be strictly increasing");
    bad([](CheyetteParams& p) { p.knots[0] = 0.0; }, "knots[0]");
    bad([](CheyetteParams& p) { p.lambdas.pop_back(); }, "same size");
    bad([](CheyetteParams& p) { p.knots.clear(); p.lambdas.clear(); }, "knots must not be empty");
    bad([](CheyetteParams& p) { p.phi_min = 0.0; }, "phi_min");
    bad([](CheyetteParams& p) { p.phi_min = -0.1; }, "phi_min");
    bad([](CheyetteParams& p) { p.b = std::numeric_limits<double>::infinity(); }, "b must");
    expect_invalid([&] { CheyetteModel(curve::DiscountCurve{}, test::cheyette_params()); }, "curve");
    // negative kappa is allowed, c = 0 too
    CheyetteParams ok = test::cheyette_params();
    ok.kappa1 = -0.02;
    ok.c = 0.0;
    EXPECT_NO_THROW(CheyetteModel(curve, ok));

    const CheyetteModel m = make_model(test::cheyette_params());
    expect_invalid([&] { (void)m.zcb(3.0, 2.0, 0.0, 0.0, CheyetteY{}); }, "maturity");
    expect_invalid([&] { (void)m.G(-1.0, 2.0); }, "t must");
    expect_invalid([&] { (void)m.y_bar(-0.5); }, "t must");
    expect_invalid([&] { (void)m.lambda(std::nan("")); }, "t must");
}
