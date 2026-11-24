// Phase 4, section 3: Andersen-Broadie upper bound (acceptance 1 and 2 upper parts, 6 upper part, 7, 8 upper part).
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/lsm_upper.hpp"
#include "rvx/mc/path_generator.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/trade/swaption.hpp"

#include "cheyette_test_support.hpp"
#include "lgm_test_support.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;
using mc::LsmOptions;
using mc::LsmUpperOptions;
using model::LgmModel;

namespace {

// Low price on Sobol LGM paths (2^12 regression, 2^13 pricing in 8 replicates) and the generator whose outer paths are pseudo-random (iid s.e. of the gap).
mc::LsmResult lgm_low(const LgmModel& m, const trade::BermudanSwaption& b, std::size_t n_reg = 1u << 12, std::size_t n_prc = 1u << 13) {
    mc::LgmSimOptions a;
    mc::LgmSimOptions pr = a;
    pr.rqmc_replicates = 8;
    const auto reg = mc::simulate_lgm(m, b.exercise_times, n_reg, 11, a);
    const auto prc = mc::simulate_lgm(m, b.exercise_times, n_prc, 22, pr);
    LsmOptions opt;
    opt.pricing_replicates = 8;
    return mc::lsm_price(b, reg, prc, opt);
}

mc::LgmGenerator pseudo_generator(const LgmModel& m, int n_threads = 0) {
    mc::LgmSimOptions o;
    o.rng = mc::RngKind::Pseudo;
    o.n_threads = n_threads;
    return mc::LgmGenerator(m, o);
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

} // namespace

// Acceptance 1 (upper part): with one exercise date the rule is exact and the dual is exact too: the gap is 0 (pathwise, hence to rounding).
TEST(LsmUpper, OneExerciseDateHasZeroGap) {
    const auto curve = test::sample_curve();
    for (const bool payer : {true, false}) {
        trade::BermudanSwaption b;
        b.exercise_times = {5.0};
        b.end = 10.0;
        b.payer = payer;
        b.strike = trade::leg_par_rate(curve, trade::FixedLeg{5.0, 10.0, 1}).forward + (payer ? 0.005 : -0.005);
        const auto lgm = LgmModel::hull_white(curve, 0.03, 0.009, {5.0});
        const auto low = lgm_low(lgm, b);
        LsmUpperOptions uo;
        uo.n_outer = 200;
        uo.n_inner = 50;
        const auto u = mc::lsm_upper_bound(low, pseudo_generator(lgm), 5, uo);
        EXPECT_NEAR(u.gap, 0.0, 4.0 * u.gap_se + 1e-14) << (payer ? "payer" : "receiver");
        EXPECT_NEAR(u.upper, low.low, 1e-12);
        EXPECT_DOUBLE_EQ(u.upper_se, low.low_se);
    }
}

// Acceptance 2 (upper part): upper >= grid - 4 s.e. and upper - low <= 1% of the price. 10nc1 (ATM payer and receiver) and 10nc5 (payer / receiver at ATM
// and ATM +- 100 bp), 250 outer x 150 inner paths. Observed (scratch probe at 500 x 200 and 300 x 200, test run at 250 x 150): the gap is 0.003% .. 0.5% of the
// price, always positive; it is biased upward by the finite number of inner paths (see lsm_upper.hpp) and its own s.e. is 0.1% .. 0.4% of the price, which is why the
// 1% bound is the stated one. The upper bound is not below the grid beyond 4 s.e. in any cell.
TEST(LsmUpper, BracketsTheLgmGridWithAGapBelowOnePercent) {
    const auto curve = test::sample_curve();
    const auto& cube = test::fixture_cube();
    struct Case {
        double end, lockout;
        bool payer;
        double off;
    };
    const std::vector<Case> cases = {{10, 1, true, 0.0},   {10, 1, false, 0.0},  {10, 5, true, -0.01}, {10, 5, true, 0.0},
                                     {10, 5, true, 0.01},  {10, 5, false, -0.01}, {10, 5, false, 0.0},  {10, 5, false, 0.01}};
    double worst_gap = 0.0;
    for (const Case& c : cases) {
        const double atm = trade::leg_par_rate(curve, trade::FixedLeg{c.lockout, c.end, 1}).forward;
        const auto b = trade::make_bermudan_nc(c.end, c.lockout, 1, atm + c.off, c.payer);
        const auto cal = calib::calibrate_lgm(curve, cube, b, 0.03);
        const double grid = model::lgm_bermudan_price(cal.model, b).price;
        const auto low = lgm_low(cal.model, b);
        LsmUpperOptions uo;
        uo.n_outer = 250;
        uo.n_inner = 150;
        const auto u = mc::lsm_upper_bound(low, pseudo_generator(cal.model), 33, uo);
        const std::string tag = std::to_string(static_cast<int>(c.end)) + "nc" + std::to_string(static_cast<int>(c.lockout)) + (c.payer ? " payer " : " receiver ") +
                                std::to_string(c.off);
        EXPECT_GE(u.upper, grid - 4.0 * u.upper_se) << tag;
        EXPECT_LE(u.upper - low.low, 0.01 * grid) << tag;
        // The gap is >= 0 PATHWISE, not just within s.e.: with k* the first exercise date of the rule, the telescoping sum gives pi_{k*} = Z_{k*} - C_0, so
        // D >= Z_{k*} - pi_{k*} = C_0 = L_0 (k* = 0: D >= Z_0 = L_0; no exercise: D >= Z_{K-1} + C_0 >= L_0), hence the mean gap is >= 0 up to the rounding of
        // the telescoping sums (a few eps of the largest term, far below 1e-15 x price on average over paths), and upper >= low exactly.
        EXPECT_GE(u.gap, -1e-15 * grid) << tag;
        EXPECT_GT(u.gap_se, 0.0) << tag;
        EXPECT_NEAR(u.upper, low.low + u.gap, 1e-12 * grid) << tag;
        EXPECT_NEAR(u.upper_se, std::sqrt(low.low_se * low.low_se + u.gap_se * u.gap_se), 1e-12 * grid) << tag;
        // the outer paths give an independent unbiased estimate of the policy value (the low price on another set of paths)
        EXPECT_NEAR(u.outer_policy_value, low.low, 4.0 * std::sqrt(low.low_se * low.low_se + u.outer_policy_value_se * u.outer_policy_value_se)) << tag;
        worst_gap = std::max(worst_gap, (u.upper - low.low) / grid);
    }
    std::printf("[ lsm-upper ] largest (upper - low) / grid over %zu LGM cells: %.3f%%\n", cases.size(), 100.0 * worst_gap);
}

// The inner-sample bias claimed in the header: the gap shrinks when the number of inner paths grows (same outer paths, same seed).
TEST(LsmUpper, GapIsBiasedUpwardByFewInnerPaths) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward, true);
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    const auto low = lgm_low(lgm, b);
    LsmUpperOptions uo;
    uo.n_outer = 200;
    uo.n_inner = 8;
    const auto few = mc::lsm_upper_bound(low, pseudo_generator(lgm), 7, uo);
    uo.n_inner = 128;
    const auto many = mc::lsm_upper_bound(low, pseudo_generator(lgm), 7, uo);
    EXPECT_GT(few.gap, 2.0 * many.gap) << "gap with 8 inner paths " << few.gap << ", with 128 " << many.gap;
    EXPECT_GT(many.gap, -4.0 * many.gap_se);
}

// Acceptance 6 (upper part): bit-identical for one thread and all threads (outer paths, inner paths and the OpenMP loop over outer paths).
TEST(LsmUpper, BitIdenticalForOneThreadAndAllThreads) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward, false);
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    const auto low = lgm_low(lgm, b, 1u << 11, 1u << 11);
    mc::LsmUpperResult r[2];
    for (int i = 0; i < 2; ++i) {
        LsmUpperOptions uo;
        uo.n_outer = 150;
        uo.n_inner = 40;
        uo.n_threads = i == 0 ? 1 : 0;
        r[i] = mc::lsm_upper_bound(low, pseudo_generator(lgm, i == 0 ? 1 : 0), 17, uo);
    }
    EXPECT_TRUE(same_bits(r[0].upper, r[1].upper));
    EXPECT_TRUE(same_bits(r[0].upper_se, r[1].upper_se));
    EXPECT_TRUE(same_bits(r[0].gap, r[1].gap));
    EXPECT_TRUE(same_bits(r[0].gap_se, r[1].gap_se));
    EXPECT_TRUE(same_bits(r[0].outer_policy_value, r[1].outer_policy_value));

    // the same for the Cheyette generator
    const model::CheyetteModel cm(curve, test::cheyette_params(5.0));
    mc::LsmUpperResult c[2];
    mc::CheyetteSimOptions a;
    const auto reg = mc::simulate_cheyette(cm, b.exercise_times, 1024, 11, a);
    const auto prc = mc::simulate_cheyette(cm, b.exercise_times, 1024, 22, a);
    LsmOptions opt;
    opt.basis = mc::LsmBasis::two_factor();
    const auto clow = mc::lsm_price(b, reg, prc, opt);
    for (int i = 0; i < 2; ++i) {
        mc::CheyetteSimOptions o;
        o.rng = mc::RngKind::Pseudo;
        o.n_threads = i == 0 ? 1 : 0;
        LsmUpperOptions uo;
        uo.n_outer = 40;
        uo.n_inner = 20;
        uo.n_threads = i == 0 ? 1 : 0;
        c[i] = mc::lsm_upper_bound(clow, mc::CheyetteGenerator(cm, o), 17, uo);
    }
    EXPECT_TRUE(same_bits(c[0].upper, c[1].upper));
    EXPECT_TRUE(same_bits(c[0].gap_se, c[1].gap_se));
}

// Acceptance 7: dominance. LSM low >= max co-terminal European (within 4 paired s.e.) and upper >= low on the 10nc2 LGM trades (payer / receiver, ATM and
// ATM +- 100 bp), the 20nc5 trades at ATM (the other two demo structures are covered by the grid comparison above) and on a calibrated 2-factor Cheyette 10nc2.
TEST(LsmUpper, DominanceOverTheMaxEuropeanAndLowerBound) {
    const auto curve = test::sample_curve();
    const auto& cube = test::fixture_cube();
    struct Structure {
        double end, lockout;
    };
    for (const Structure st : {Structure{10.0, 2.0}, Structure{20.0, 5.0}}) {
        const double atm = trade::leg_par_rate(curve, trade::FixedLeg{st.lockout, st.end, 1}).forward;
        for (const bool payer : {true, false}) {
            for (const double off : {-0.01, 0.0, 0.01}) {
                if (st.end > 15.0 && off != 0.0) continue; // 20nc5 at ATM only (14 exercise dates: the most expensive structure)
                const auto b = trade::make_bermudan_nc(st.end, st.lockout, 1, atm + off, payer);
                const auto cal = calib::calibrate_lgm(curve, cube, b, 0.03);
                const auto low = lgm_low(cal.model, b);
                LsmUpperOptions uo;
                uo.n_outer = 100;
                uo.n_inner = 50;
                const auto u = mc::lsm_upper_bound(low, pseudo_generator(cal.model), 3, uo);
                const std::string tag = std::to_string(static_cast<int>(st.end)) + "nc" + std::to_string(static_cast<int>(st.lockout)) + (payer ? " payer " : " receiver ") +
                                        std::to_string(off);
                EXPECT_GE(low.low + 4.0 * low.switch_premium_se, low.max_european) << tag;
                EXPECT_GT(low.max_european, 0.0) << tag;
                EXPECT_GE(u.gap, -1e-15 * low.low) << tag; // pathwise >= 0 (see the bracketing test), so upper >= low exactly
            }
        }
    }
    // calibrated 2-factor Cheyette, 10nc2 ATM payer
    const double atm = trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward;
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, atm, true);
    const auto cal = calib::calibrate_cheyette(curve, cube, b);
    mc::CheyetteSimOptions so;
    so.steps_per_year = 12.0;
    mc::CheyetteSimOptions pr = so;
    pr.rqmc_replicates = 8;
    const auto reg = mc::simulate_cheyette(cal.model, b.exercise_times, 1u << 12, 11, so);
    const auto prc = mc::simulate_cheyette(cal.model, b.exercise_times, 1u << 13, 22, pr);
    LsmOptions opt;
    opt.basis = mc::LsmBasis::two_factor();
    opt.pricing_replicates = 8;
    const auto low = mc::lsm_price(b, reg, prc, opt);
    EXPECT_GE(low.low + 4.0 * low.switch_premium_se, low.max_european);
    mc::CheyetteSimOptions go;
    go.rng = mc::RngKind::Pseudo;
    go.steps_per_year = 12.0;
    LsmUpperOptions uo;
    uo.n_outer = 60;
    uo.n_inner = 40;
    const auto u = mc::lsm_upper_bound(low, mc::CheyetteGenerator(cal.model, go), 3, uo);
    EXPECT_GE(u.gap, -1e-15 * low.low); // pathwise >= 0
    EXPECT_GT(u.upper, 0.0);
}

// Acceptance 8 (upper part): n_outer / n_inner == 0, negative thread count, a result without a rule.
TEST(LsmUpper, InputValidation) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(6.0, 1.0, 1, 0.04, true);
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    const auto low = lgm_low(lgm, b, 512, 512);
    const auto gen = pseudo_generator(lgm);
    LsmUpperOptions ok;
    ok.n_outer = 8;
    ok.n_inner = 8;
    EXPECT_NO_THROW((void)mc::lsm_upper_bound(low, gen, 1, ok));
    LsmUpperOptions bad = ok;
    bad.n_outer = 0;
    EXPECT_THROW((void)mc::lsm_upper_bound(low, gen, 1, bad), std::invalid_argument);
    bad = ok;
    bad.n_inner = 0;
    EXPECT_THROW((void)mc::lsm_upper_bound(low, gen, 1, bad), std::invalid_argument);
    bad = ok;
    bad.n_threads = -1;
    EXPECT_THROW((void)mc::lsm_upper_bound(low, gen, 1, bad), std::invalid_argument);
    EXPECT_THROW((void)mc::lsm_upper_bound(mc::LsmResult{}, gen, 1, ok), std::invalid_argument);
}
