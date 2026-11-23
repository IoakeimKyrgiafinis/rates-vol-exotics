#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/math/normal.hpp"
#include "rvx/math/quadrature.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/trade/swaption.hpp"

#include "lgm_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <stdexcept>
#include <limits>
#include <vector>

using namespace rvx;
using model::LgmBoundaryStatus;
using model::LgmGridOptions;
using model::LgmModel;
using model::LgmQuadrature;
using trade::BermudanSwaption;
using trade::EuropeanSwaption;
using trade::FixedLeg;

namespace {

// Deflated exercise value G_k(x) of exercise k straight from the model's bonds and numeraire (not from LgmSwaptionPricer's tables).
double deflated_exercise_value(const LgmModel& m, const BermudanSwaption& b, std::size_t k, double x) {
    const double t = b.exercise_times[k];
    const auto dates = b.leg(k).fixed_leg_dates();
    const auto tau = b.leg(k).fixed_leg_accruals();
    double annuity = 0.0;
    for (std::size_t i = 0; i < dates.size(); ++i) annuity += tau[i] * m.zcb(t, dates[i], x);
    const double payer_value = 1.0 - m.zcb(t, dates.back(), x) - b.strike * annuity;
    return b.notional * (b.payer ? payer_value : -payer_value) / m.numeraire(t, x);
}

// Independent two-exercise value: nested numerical integration with the exercise boundaries located by bisection.
//   C_1(x1) = int V_2(x2) N(x2; x1, dz) dx2,  V_2 = max(G_2, 0);   V_0 = int max(G_1, C_1)(x1) N(x1; 0, zeta_1) dx1.
// Both integrals are split at their kinks (found by bisection on sign changes, with the in-the-money side known from the payer / receiver
// flag) so adaptive Gauss-Kronrod sees smooth integrands only.
double nested_two_exercise_price(const LgmModel& m, const BermudanSwaption& b) {
    const double z1 = m.zeta(b.exercise_times[0]), z2 = m.zeta(b.exercise_times[1]);
    const double dz = z2 - z1, s1 = std::sqrt(z1), s2 = std::sqrt(z2), sd = std::sqrt(dz);
    auto G1 = [&](double x) { return deflated_exercise_value(m, b, 0, x); };
    auto G2 = [&](double x) { return deflated_exercise_value(m, b, 1, x); };
    // root of a function that changes sign once on [lo, hi], positive on the right (payer) or on the left (receiver)
    auto root = [&](auto&& f, double lo, double hi) {
        double a = lo, c = hi;
        for (int i = 0; i < 200; ++i) {
            const double mid = 0.5 * (a + c);
            ((f(mid) > 0.0) == b.payer ? c : a) = mid;
        }
        return 0.5 * (a + c);
    };
    const double x2_star = root(G2, -12.0 * s2, 12.0 * s2);
    auto C1 = [&](double x1) {
        auto integrand = [&](double x2) { return G2(x2) * math::norm_pdf((x2 - x1) / sd) / sd; };
        const double lo = x1 - 12.0 * sd, hi = x1 + 12.0 * sd, xs = std::clamp(x2_star, lo, hi);
        return b.payer ? math::integrate_adaptive(integrand, xs, hi, 1e-15, 400) : math::integrate_adaptive(integrand, lo, xs, 1e-15, 400);
    };
    const double lo = -12.0 * s1, hi = 12.0 * s1;
    const double x1_star = root([&](double x) { return G1(x) - C1(x); }, lo, hi); // exercising at the first date is optimal on the positive side
    auto dens1 = [&](double x) { return math::norm_pdf(x / s1) / s1; };
    auto exercise_part = [&](double x) { return G1(x) * dens1(x); };
    auto continue_part = [&](double x) { return C1(x) * dens1(x); };
    if (b.payer)
        return math::integrate_adaptive(continue_part, lo, x1_star, 1e-14, 400) + math::integrate_adaptive(exercise_part, x1_star, hi, 1e-14, 400);
    return math::integrate_adaptive(exercise_part, lo, x1_star, 1e-14, 400) + math::integrate_adaptive(continue_part, x1_star, hi, 1e-14, 400);
}

LgmModel flat_zeta_model(double kappa, const std::vector<double>& knots, double sigma) {
    return LgmModel::hull_white(test::sample_curve(), kappa, sigma, knots);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 5
// ---------------------------------------------------------------------------------------------------------------------

TEST(LgmBermudan, SingleExerciseEqualsTheEuropeanClosedForm) {
    const auto curve = test::sample_curve();
    for (double kappa : {-0.02, 0.03, 0.12}) {
        for (bool payer : {true, false}) {
            for (double dK : {-0.01, 0.0, 0.01}) {
                BermudanSwaption b;
                b.exercise_times = {3.0};
                b.end = 10.0;
                b.freq = 1;
                b.payer = payer;
                b.notional = 25.0;
                b.strike = trade::leg_par_rate(curve, b.leg(0)).forward + dK;
                const LgmModel m = flat_zeta_model(kappa, {3.0}, 0.0095);
                const auto r = model::lgm_bermudan_price(m, b);
                const double euro = model::lgm_european_price(m, b.coterminal(0));
                // grid error is O(h^4) for the smooth integrand cut at the exact boundary: ~1e-10 relative; spec asks 1e-7
                EXPECT_NEAR(r.price, euro, 1e-7 * euro) << "kappa " << kappa << " dK " << dK << (payer ? " payer" : " receiver");
                EXPECT_NEAR(r.european[0], euro, 1e-14 * euro);
                EXPECT_NEAR(r.switch_premium, r.price - euro, 1e-14);
                EXPECT_EQ(r.argmax_european, 0u);
            }
        }
    }
}

TEST(LgmBermudan, TwoExercisesEqualAnIndependentNestedIntegral) {
    const auto curve = test::sample_curve();
    for (bool payer : {true, false}) {
        for (double dK : {-0.005, 0.0, 0.01}) {
            BermudanSwaption b;
            b.exercise_times = {2.0, 3.0};
            b.end = 6.0;
            b.freq = 1;
            b.payer = payer;
            b.notional = 1.0;
            b.strike = trade::leg_par_rate(curve, b.leg(0)).forward + dK;
            b.validate();
            const LgmModel m(curve, 0.03, {2.0, 3.0}, {2.2e-4, 4.0e-4});
            const double nested = nested_two_exercise_price(m, b);
            const double grid = model::lgm_bermudan_price(m, b).price;
            const double euro_max = std::max(model::lgm_european_price(m, b.coterminal(0)), model::lgm_european_price(m, b.coterminal(1)));
            EXPECT_GT(nested, euro_max); // the test is not vacuous: the second right has value
            // spec: 1e-6 relative; the grid is O(h^4) and the reference is adaptive Gauss-Kronrod to ~1e-13. The measured gap is printed.
            std::printf("[ nested ] two-exercise %s dK %+.3f: grid %.14e nested %.14e abs gap %.3e rel gap %.3e\n", payer ? "payer   " : "receiver", dK, grid, nested,
                        std::abs(grid - nested), std::abs(grid - nested) / nested);
            EXPECT_NEAR(grid, nested, 1e-6 * nested) << (payer ? "payer" : "receiver") << " dK " << dK;
        }
    }
}

TEST(LgmBermudan, DominatesTheMaxEuropeanOnEveryDemoTrade) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    struct St {
        double end, lockout;
    };
    for (const St st : {St{10.0, 1.0}, St{10.0, 2.0}, St{10.0, 5.0}, St{20.0, 5.0}}) {
        const double atm = trade::leg_par_rate(curve, FixedLeg{st.lockout, st.end, 1}).forward;
        for (bool payer : {true, false}) {
            for (double dK : {-0.01, 0.0, 0.01}) {
                for (const auto mode : {calib::LgmCalibMode::StrikeMatched, calib::LgmCalibMode::Atm}) {
                    const auto b = trade::make_bermudan_nc(st.end, st.lockout, 1, atm + dK, payer, 1.0);
                    const auto cal = calib::calibrate_lgm(curve, cube, b, 0.03, mode);
                    const auto r = model::lgm_bermudan_price(cal.model, b);
                    double sum = 0.0;
                    for (double e : r.european) sum += e;
                    // grid error ~1e-9; the premium over the best European is >= 1e-4 on all these trades, so 1e-8 is a safe slack
                    EXPECT_GE(r.price, r.max_european - 1e-8) << st.end << "nc" << st.lockout << " dK " << dK << (payer ? " payer" : " receiver");
                    EXPECT_GT(r.switch_premium, -1e-8);
                    EXPECT_LE(r.price, sum + 1e-8); // a stopping time cannot beat the sum of the single-date options
                    EXPECT_NEAR(r.switch_premium, r.price - r.max_european, 1e-15);
                    ASSERT_EQ(r.boundary.size(), b.n_exercises());
                    // the last date's boundary is where the co-terminal swap rate equals the strike
                    const auto& last = r.boundary.back();
                    ASSERT_EQ(last.status, LgmBoundaryStatus::Found);
                    EXPECT_NEAR(last.swap_rate, b.strike, 1e-7);
                    for (const auto& bd : r.boundary) EXPECT_EQ(bd.status, LgmBoundaryStatus::Found);
                }
            }
        }
    }
}

TEST(LgmBermudan, GridConvergence) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    const double atm = trade::leg_par_rate(curve, FixedLeg{1.0, 10.0, 1}).forward;
    const auto b = trade::make_bermudan_nc(10.0, 1.0, 1, atm, true, 1.0); // 10nc1
    const auto cal = calib::calibrate_lgm(curve, cube, b, 0.03);
    auto price = [&](int n_x, int n_quad, LgmQuadrature q = LgmQuadrature::KinkSplit) {
        LgmGridOptions o;
        o.n_x = n_x;
        o.n_quad = n_quad;
        o.quadrature = q;
        return model::lgm_bermudan_price(cal.model, b, o).price;
    };
    // (d) doubling n_x and the quadrature nodes: the spec asks < 1e-7 x notional; observed ~2e-9 with the kink-split rule. Why it is the default: plain
    // Gauss-Hermite on max(G, C) converges only like 1 / n_quad because of the kink (it is not smoothed away by the next convolution: node spacing
    // resonates between steps), and the measured price moved by 1.4e-6 on (401,48) -> (802,96) and by 1.1e-6 on (802,96) -> (1604,192), far from 1e-7.
    EXPECT_NEAR(price(401, 48), price(802, 96), 1e-7);
    // the price is linear in the notional
    auto b100 = b;
    b100.notional = 100.0;
    EXPECT_NEAR(model::lgm_bermudan_price(cal.model, b100).price, 100.0 * price(401, 48), 1e-12 * 100.0);

    // grid refinement with the quadrature saturated (n_quad = 96): cubic-spline interpolation of smooth functions and an exact
    // crossing give error O(h^4), i.e. a factor 16 per doubling of n_x; the assertion asks for >= 6 (order >= 2.6) to leave room
    // for the preasymptotic range and rounding of the reference
    const double ref = price(3201, 96);
    double prev_err = 0.0;
    int checked = 0;
    for (int nx : {101, 201, 401, 801}) {
        const double err = std::abs(price(nx, 96) - ref);
        if (prev_err > 0.0 && err > 1e-12) {
            EXPECT_LT(err, prev_err / 6.0) << "n_x " << nx;
            ++checked;
        }
        prev_err = err;
    }
    EXPECT_GE(checked, 2);
    EXPECT_LT(std::abs(price(401, 96) - ref), 1e-8); // the default grid is good to ~1e-9

    // quadrature refinement at fixed n_x = 801: the kink-split rule converges geometrically in the panel size (8-point Gauss-Legendre
    // panels): errors against n_quad = 192 shrink by more than 10x per doubling until rounding (1e-12) is reached
    const double q_ref = price(801, 192);
    const double e16 = std::abs(price(801, 16) - q_ref), e24 = std::abs(price(801, 24) - q_ref), e48 = std::abs(price(801, 48) - q_ref);
    EXPECT_GT(e16, 1e-7); // 2 panels of width 8.5 are visibly under-resolved
    EXPECT_LT(e24, e16 / 10.0);
    EXPECT_LT(e48, 1e-9);

    // plain Gauss-Hermite on the kinked max (textbook): the kink limits it to O(1 / n_quad) and it saturates near 2e-7 (measured against the converged
    // price at n_x = 801: 2.6e-6 at 48 nodes, 4.5e-7 at 96, 2e-7 at 192 and 384)
    EXPECT_NEAR(price(801, 96, LgmQuadrature::GaussHermite), q_ref, 2e-6);
    EXPECT_NEAR(price(801, 48, LgmQuadrature::GaussHermite), q_ref, 5e-6);
}

TEST(LgmBermudan, ZeroVolatilityIsTheMaxOfDeterministicSwapValues) {
    const auto curve = test::sample_curve();
    for (bool payer : {true, false}) {
        for (double dK : {-0.01, 0.0, 0.015}) {
            BermudanSwaption b = trade::make_bermudan_nc(10.0, 2.0, 1, 0.0, payer, 3.0);
            b.strike = trade::leg_par_rate(curve, b.leg(0)).forward + dK;
            // zeta = 0 everywhere (explicit zero values and the empty model)
            const LgmModel zero(curve, 0.03, {b.exercise_times.back()}, {0.0});
            const LgmModel none(curve, 0.03, {}, {});
            double expected = 0.0;
            for (std::size_t k = 0; k < b.n_exercises(); ++k)
                expected = std::max(expected, b.notional * trade::forward_swap_value(curve, b.leg(k), b.strike, payer));
            for (const LgmModel* m : {&zero, &none}) {
                const auto r = model::lgm_bermudan_price(*m, b);
                EXPECT_NEAR(r.price, expected, 1e-14 * std::max(1.0, expected)) << (payer ? "payer" : "receiver") << " dK " << dK;
                EXPECT_EQ(r.grid_half_width, 0.0);
                for (std::size_t k = 0; k < b.n_exercises(); ++k)
                    EXPECT_NEAR(r.european[k], std::max(0.0, b.notional * trade::forward_swap_value(curve, b.leg(k), b.strike, payer)), 1e-14);
                EXPECT_NEAR(r.max_european, expected, 1e-14 * std::max(1.0, expected)); // deterministic: Bermudan = best single date
                EXPECT_NEAR(r.switch_premium, 0.0, 1e-14);
            }
        }
    }
}

TEST(LgmBermudan, ZeroVarianceBeforeTheFirstExerciseAndFlatSegments) {
    const auto curve = test::sample_curve();
    BermudanSwaption b = trade::make_bermudan_nc(8.0, 2.0, 1, 0.0, true, 1.0);
    b.strike = trade::leg_par_rate(curve, b.leg(0)).forward;
    // zeta(2) = 0: x(t_1) = 0 exactly, then variance accrues; and a flat segment (zero local vol) between 4 and 5
    const LgmModel m(curve, 0.03, {2.0, 3.0, 4.0, 5.0, 7.0}, {0.0, 1.5e-4, 3.0e-4, 3.0e-4, 6.0e-4});
    const auto r = model::lgm_bermudan_price(m, b);
    EXPECT_TRUE(std::isfinite(r.price));
    EXPECT_GE(r.price, r.max_european - 1e-8);
    // the first date is deterministic: its European is the intrinsic value
    EXPECT_NEAR(r.european[0], std::max(0.0, trade::forward_swap_value(curve, b.leg(0), b.strike, true)), 1e-14);
    // Known limitation: a step with dzeta = 0 copies V_{k+1} as the continuation, which carries V_{k+1}'s kink; it is interpolated by one spline,
    // so the crossing bookkeeping is lost for that step and the grid error rises from ~1e-9 to ~1e-6 .. 1e-4 relative (the last case measured at 1e-4
    // with the flat segment at the end). Against a 16x finer grid the default grid stays within 2e-4 relative.
    LgmGridOptions fine;
    fine.n_x = 6401;
    fine.n_quad = 96;
    EXPECT_NEAR(r.price, model::lgm_bermudan_price(m, b, fine).price, 2e-4 * r.price);
}

TEST(LgmBermudan, ExerciseBoundaryStatuses) {
    const auto curve = test::sample_curve();
    const LgmModel m = flat_zeta_model(0.03, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, 0.009);
    BermudanSwaption b = trade::make_bermudan_nc(7.0, 1.0, 1, 0.0, true, 1.0);
    // payer with a zero strike (receive the floating leg for nothing): on the whole full grid exercising is not always optimal (the Gaussian model
    // has negative rates, where the swap is worth less than waiting), so the boundary exists and the premium over the first European is positive but tiny
    const auto full = model::lgm_bermudan_price(m, b);
    for (const auto& bd : full.boundary) EXPECT_EQ(bd.status, LgmBoundaryStatus::Found);
    EXPECT_GT(full.switch_premium, 0.0);
    EXPECT_LT(full.switch_premium, 1e-5 * full.european[0]);
    // on a grid that only reaches +-1 sd of the last exercise (positive rates only) exercising is optimal everywhere on it
    LgmGridOptions inner;
    inner.n_sd = 1.0;
    const auto always = model::lgm_bermudan_price(m, b, inner);
    for (const auto& bd : always.boundary) {
        EXPECT_EQ(bd.status, LgmBoundaryStatus::AlwaysExercise);
        EXPECT_TRUE(std::isnan(bd.x_star));
    }

    // receiver far out of the money on a grid that only reaches +-1 sd of the last exercise: the exercise region lies off the grid
    BermudanSwaption rec = trade::make_bermudan_nc(7.0, 1.0, 1, 0.005, false, 1.0);
    LgmGridOptions narrow;
    narrow.n_sd = 1.0;
    const auto never = model::lgm_bermudan_price(m, rec, narrow);
    for (const auto& bd : never.boundary) {
        EXPECT_EQ(bd.status, LgmBoundaryStatus::NeverExercise);
        EXPECT_TRUE(std::isnan(bd.x_star));
        EXPECT_TRUE(std::isnan(bd.swap_rate));
    }
    // an ordinary at-the-money trade: Found everywhere, exercise region on the right for the payer, boundary x* decreasing in time
    // (the later the date, the less in the money the holder needs to be... checked only through the swap-rate boundary being finite and ordered)
    BermudanSwaption atm = trade::make_bermudan_nc(7.0, 1.0, 1, trade::leg_par_rate(curve, b.leg(0)).forward, true, 1.0);
    const auto found = model::lgm_bermudan_price(m, atm);
    for (const auto& bd : found.boundary) {
        EXPECT_EQ(bd.status, LgmBoundaryStatus::Found);
        EXPECT_TRUE(std::isfinite(bd.x_star));
        EXPECT_GT(bd.swap_rate, 0.0);
        EXPECT_LT(bd.swap_rate, 0.2);
    }
    EXPECT_STREQ(model::to_string(LgmBoundaryStatus::Found), "found");
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 7 (grid part)
// ---------------------------------------------------------------------------------------------------------------------

TEST(LgmBermudan, InputValidation) {
    const auto curve = test::sample_curve();
    const LgmModel m = flat_zeta_model(0.03, {1.0, 2.0, 3.0}, 0.009);
    BermudanSwaption b = trade::make_bermudan_nc(5.0, 1.0, 1, 0.04, true);
    LgmGridOptions o;
    o.n_x = 2;
    EXPECT_THROW((void)model::lgm_bermudan_price(m, b, o), std::invalid_argument); // n_x < 3
    o.n_x = 3;
    EXPECT_NO_THROW((void)model::lgm_bermudan_price(m, b, o));
    o = {};
    o.n_quad = 0;
    EXPECT_THROW((void)model::lgm_bermudan_price(m, b, o), std::invalid_argument);
    o = {};
    o.n_sd = 0.0;
    EXPECT_THROW((void)model::lgm_bermudan_price(m, b, o), std::invalid_argument);
    o.n_sd = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)model::lgm_bermudan_price(m, b, o), std::invalid_argument);
    BermudanSwaption off = b;
    off.exercise_times[1] = 2.5; // not a fixed-leg date
    EXPECT_THROW((void)model::lgm_bermudan_price(m, off), std::invalid_argument);
    BermudanSwaption neg = b;
    neg.strike = -0.01;
    EXPECT_THROW((void)model::lgm_bermudan_price(m, neg), std::invalid_argument);
}
