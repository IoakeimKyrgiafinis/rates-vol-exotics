// Phase 4, section 2: Longstaff-Schwartz low-biased price (acceptance 1 and 2 low parts, 3, 5, 6 low part, 8 LSM part).
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/path_generator.hpp"
#include "rvx/model/cheyette.hpp"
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
#include <vector>

using namespace rvx;
using mc::LsmBasis;
using mc::LsmOptions;
using model::LgmModel;

namespace {

// LGM paths for the regression (one Sobol stream) and the pricing set (Sobol, `reps` independently shifted replicates for the standard error).
struct LgmSets {
    mc::LgmPaths regression, pricing;
};
LgmSets lgm_sets(const LgmModel& m, const std::vector<double>& dates, std::size_t n_reg, std::size_t n_prc, std::size_t reps, int n_threads = 0) {
    mc::LgmSimOptions a;
    a.n_threads = n_threads;
    mc::LgmSimOptions b = a;
    b.rqmc_replicates = reps;
    return {mc::simulate_lgm(m, dates, n_reg, 11, a), mc::simulate_lgm(m, dates, n_prc, 22, b)};
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 5: the regression core
// ---------------------------------------------------------------------------------------------------------------------

TEST(LsmRegression, RecoversAKnownPolynomialContinuationToRoundingAndTooFewSamplesGiveNoFit) {
    // noise-free y = c0 + c1 u + c2 u^2 + c3 u^3 (+ a + r + u r terms) in the standardised variables, u = (S - mean) / sd with the divisor-n mean / sd: the
    // fitted coefficients agree to 1e-10 (the design matrix is orthogonalised by the standardisation, cond ~ 10) and so does the prediction at fresh points.
    const std::size_t n = 400;
    std::vector<double> S(n), A(n), R(n);
    unsigned long long st = 12345;
    auto uni = [&] {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(st >> 11) / 9007199254740992.0;
    };
    for (std::size_t i = 0; i < n; ++i) {
        S[i] = 0.02 + 0.05 * uni();
        A[i] = 4.0 + 3.0 * uni() + 20.0 * (S[i] - 0.04);
        R[i] = 0.01 + 0.04 * uni();
    }
    auto moments = [&](const std::vector<double>& v) {
        double m = 0.0;
        for (double x : v) m += x;
        m /= static_cast<double>(n);
        double q = 0.0;
        for (double x : v) q += (x - m) * (x - m);
        return std::pair{m, std::sqrt(q / static_cast<double>(n))};
    };
    const auto [mS, sS] = moments(S);
    const auto [mA, sA] = moments(A);
    const auto [mR, sR] = moments(R);

    // (i) polynomial in S only
    {
        const double c[4] = {1.5, -0.7, 0.3, 0.2};
        std::vector<double> y(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double u = (S[i] - mS) / sS;
            y[i] = c[0] + c[1] * u + c[2] * u * u + c[3] * u * u * u;
        }
        const auto fit = mc::fit_continuation(LsmBasis::one_factor(), S, {}, {}, y, 16);
        ASSERT_TRUE(fit.fitted);
        ASSERT_EQ(fit.coef.size(), 4u);
        for (std::size_t d = 0; d < 4; ++d) EXPECT_NEAR(fit.coef[d], c[d], 1e-10) << "coefficient " << d;
        EXPECT_NEAR(fit.r2, 1.0, 1e-12);
        for (double s : {0.015, 0.03, 0.055, 0.08}) {
            const double u = (s - mS) / sS;
            EXPECT_NEAR(fit.eval(s), c[0] + c[1] * u + c[2] * u * u + c[3] * u * u * u, 1e-10) << "S " << s;
        }
    }
    // (ii) degree 2 + annuity + short rate + cross term
    {
        LsmBasis basis{2, true, true, true, 0.25};
        const double c[7] = {0.8, 0.5, -0.4, 0.9, -1.2, 0.35, 0.6}; // 1, u, u^2, a, rr, u rr -> 6 used + spare
        std::vector<double> y(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double u = (S[i] - mS) / sS, a = (A[i] - mA) / sA, rr = (R[i] - mR) / sR;
            y[i] = c[0] + c[1] * u + c[2] * u * u + c[3] * a + c[4] * rr + c[5] * u * rr;
        }
        ASSERT_EQ(basis.size(), 6u);
        const auto fit = mc::fit_continuation(basis, S, A, R, y, 24);
        ASSERT_TRUE(fit.fitted);
        for (std::size_t d = 0; d < 6; ++d) EXPECT_NEAR(fit.coef[d], c[d], 1e-10) << "coefficient " << d;
        const double s = 0.05, a = 6.1, r = 0.03;
        const double u = (s - mS) / sS, aa = (a - mA) / sA, rr = (r - mR) / sR;
        EXPECT_NEAR(fit.eval(s, a, r), c[0] + c[1] * u + c[2] * u * u + c[3] * aa + c[4] * rr + c[5] * u * rr, 1e-10);
    }
    // (iii) fewer samples than the threshold: nothing is fitted
    {
        std::vector<double> y(n, 1.0);
        const auto fit = mc::fit_continuation(LsmBasis::one_factor(), S, {}, {}, y, n + 1);
        EXPECT_FALSE(fit.fitted);
        EXPECT_EQ(fit.n, n);
        EXPECT_EQ(fit.eval(0.04), 0.0);
        EXPECT_TRUE(mc::fit_continuation(LsmBasis::one_factor(), S, {}, {}, y, n).fitted);
    }
}

TEST(LsmRegression, FewerInTheMoneyPathsThanTheThresholdMeansNoExerciseAtThatDate) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward, true);
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    const auto sets = lgm_sets(lgm, b.exercise_times, 4096, 4096, 4);
    LsmOptions opt;
    opt.pricing_replicates = 4;
    const auto base = mc::lsm_price(b, sets.regression, sets.pricing, opt);
    const std::size_t K = b.n_exercises();
    const std::size_t nb = opt.basis.size();
    for (std::size_t k = 0; k + 1 < K; ++k) {
        EXPECT_TRUE(base.rule.fit(k).fitted) << "date " << k;
        EXPECT_GT(base.dates[k].exercise_probability, 0.0) << "date " << k;
    }
    // threshold exactly one above the ITM count of date 0 -> no regression there (and nowhere else if the counts are comparable)
    const std::size_t n0 = base.dates[0].n_itm_regression;
    LsmOptions edge = opt;
    edge.min_itm_per_basis = n0 / nb;              // threshold <= n0: still fitted
    EXPECT_TRUE(mc::lsm_price(b, sets.regression, sets.pricing, edge).rule.fit(0).fitted);
    edge.min_itm_per_basis = n0 / nb + 1;          // threshold > n0 (nb * (n0 / nb + 1) > n0): no regression at date 0
    const auto skipped = mc::lsm_price(b, sets.regression, sets.pricing, edge);
    EXPECT_FALSE(skipped.rule.fit(0).fitted);
    EXPECT_EQ(skipped.dates[0].exercise_probability, 0.0);
    // a threshold above every ITM count: only the last date exercises, so the price is exactly the last co-terminal European on the same paths
    LsmOptions none = opt;
    none.min_itm_per_basis = 4096;
    const auto last_only = mc::lsm_price(b, sets.regression, sets.pricing, none);
    for (std::size_t k = 0; k + 1 < K; ++k) {
        EXPECT_FALSE(last_only.rule.fit(k).fitted);
        EXPECT_EQ(last_only.dates[k].exercise_probability, 0.0);
    }
    EXPECT_TRUE(same_bits(last_only.low, last_only.european.back()));
    EXPECT_LE(last_only.low, base.low + 4.0 * base.low_se); // waiting for the last date cannot beat the optimised rule
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 1 (low part) and 2 (low part): LGM paths against the LGM grid
// ---------------------------------------------------------------------------------------------------------------------

// One exercise date: the rule is exact (exercise when in the money), so the low price is the co-terminal European price of the closed form.
TEST(LsmLow, OneExerciseDateEqualsTheEuropeanClosedForm) {
    const auto curve = test::sample_curve();
    for (const bool payer : {true, false}) {
        trade::BermudanSwaption b;
        b.exercise_times = {5.0};
        b.end = 10.0;
        b.freq = 1;
        b.payer = payer;
        b.strike = trade::leg_par_rate(curve, trade::FixedLeg{5.0, 10.0, 1}).forward + (payer ? 0.005 : -0.005);
        b.notional = 1e6;
        const auto lgm = LgmModel::hull_white(curve, 0.03, 0.009, {5.0});
        const double closed = model::lgm_european_price(lgm, b.coterminal(0)); // includes the notional
        const auto sets = lgm_sets(lgm, {5.0}, 4096, 1u << 14, 8);
        LsmOptions opt;
        opt.pricing_replicates = 8;
        const auto r = mc::lsm_price(b, sets.regression, sets.pricing, opt);
        EXPECT_NEAR(r.low, closed, 4.0 * r.low_se) << (payer ? "payer" : "receiver");
        EXPECT_GT(r.low_se, 0.0);
        EXPECT_NEAR(r.european[0], r.low, 1e-9 * closed); // the single co-terminal European IS the price
        EXPECT_NEAR(r.switch_premium, 0.0, 1e-9 * closed);
    }
}

// 10nc1 and 10nc5 payer / receiver at ATM and ATM +- 100 bp, StrikeMatched LGM with kappa = 0.03: LSM low (Sobol, 2^13 regression paths, 2^14 pricing paths in
// 8 shifted replicates) against the grid. bias_tol is the stated regression bias: 0.15% of the price. Measurement (scratch probe, same code): with 2^20
// regression paths the low price differs from the grid by at most 0.021% (the degree 3 rule is almost optimal: that is the policy sub-optimality); with
// 2^13 / 2^14 regression paths and 12 regression seeds against a fixed 2^19 pricing set the worst single-run bias over the 12 cases is -0.080% (mean at most
// -0.057%). The test allows 0.15%, twice the worst run.
TEST(LsmLow, MatchesTheLgmGridOnLgmPaths) {
    const auto curve = test::sample_curve();
    const auto& cube = test::fixture_cube();
    struct Structure {
        double end, lockout;
    };
    constexpr double kBiasTol = 1.5e-3; // relative to the grid price
    double worst = 0.0, worst_z = 0.0;
    for (const Structure st : {Structure{10.0, 1.0}, Structure{10.0, 5.0}}) {
        const double atm = trade::leg_par_rate(curve, trade::FixedLeg{st.lockout, st.end, 1}).forward;
        for (const bool payer : {true, false}) {
            for (const double off : {-0.01, 0.0, 0.01}) {
                const auto b = trade::make_bermudan_nc(st.end, st.lockout, 1, atm + off, payer);
                const auto cal = calib::calibrate_lgm(curve, cube, b, 0.03);
                const double grid = model::lgm_bermudan_price(cal.model, b).price;
                const auto sets = lgm_sets(cal.model, b.exercise_times, 1u << 13, 1u << 14, 8);
                LsmOptions opt;
                opt.pricing_replicates = 8;
                const auto r = mc::lsm_price(b, sets.regression, sets.pricing, opt);
                const std::string tag = std::to_string(static_cast<int>(st.end)) + "nc" + std::to_string(static_cast<int>(st.lockout)) + (payer ? " payer " : " receiver ") +
                                        std::to_string(off);
                EXPECT_GE(r.low, grid - 4.0 * r.low_se - kBiasTol * grid) << tag;
                EXPECT_LE(r.low, grid + 4.0 * r.low_se) << tag;
                EXPECT_GE(r.max_european, 0.0);
                EXPECT_GE(r.low + 4.0 * r.switch_premium_se, r.max_european) << tag; // dominance, paired s.e.
                EXPECT_NEAR(r.in_sample, r.low, 0.02 * r.low) << tag;                // diagnostic only: same order
                worst = std::max(worst, std::abs(r.low / grid - 1.0));
                worst_z = std::max(worst_z, std::abs(r.low - grid) / r.low_se);
            }
        }
    }
    std::printf("[ lsm-low ] worst |low / grid - 1| %.3f%%, worst |low - grid| / s.e. %.2f over 12 LGM cases\n", 100.0 * worst, worst_z);
}

// Exercise diagnostics against the grid's boundary: the critical co-terminal swap rate of the fitted 1-D rule agrees with the grid exercise boundary within
// 10 bp at every date but the last (observed up to 3.8 bp with 2^14 paths, 10nc2 ATM), and the exercise probabilities are consistent.
TEST(LsmLow, ExerciseDiagnosticsAreConsistentWithTheGridBoundary) {
    const auto curve = test::sample_curve();
    const auto& cube = test::fixture_cube();
    const double atm = trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward;
    for (const bool payer : {true, false}) {
        const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, atm, payer);
        const auto cal = calib::calibrate_lgm(curve, cube, b, 0.03);
        const auto grid = model::lgm_bermudan_price(cal.model, b);
        const auto sets = lgm_sets(cal.model, b.exercise_times, 1u << 14, 1u << 14, 8);
        LsmOptions opt;
        opt.pricing_replicates = 8;
        const auto r = mc::lsm_price(b, sets.regression, sets.pricing, opt);
        const std::size_t K = b.n_exercises();
        double sum_prob = 0.0, t_mean = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            const auto& d = r.dates[k];
            EXPECT_DOUBLE_EQ(d.time, b.exercise_times[k]);
            EXPECT_GE(d.itm_fraction, d.exercise_probability) << "date " << k;
            EXPECT_GT(d.n_itm_regression, 0u);
            sum_prob += d.exercise_probability;
            t_mean += d.exercise_probability * d.time;
            if (k + 1 < K) {
                EXPECT_TRUE(d.regression_fitted);
                EXPECT_GT(d.regression_r2, 0.0);
                EXPECT_LE(d.regression_r2, 1.0);
                ASSERT_EQ(grid.boundary[k].status, model::LgmBoundaryStatus::Found);
                EXPECT_NEAR(d.critical_swap_rate, grid.boundary[k].swap_rate, 10e-4) << (payer ? "payer" : "receiver") << " date " << k;
            } else {
                EXPECT_FALSE(d.regression_fitted);
                EXPECT_DOUBLE_EQ(d.critical_swap_rate, b.strike);
            }
        }
        EXPECT_NEAR(r.exercise_probability, sum_prob, 1e-12);
        EXPECT_NEAR(r.expected_exercise_time, t_mean / sum_prob, 1e-9);
        EXPECT_GT(r.expected_exercise_time, b.exercise_times.front());
        EXPECT_LT(r.expected_exercise_time, b.exercise_times.back());
        EXPECT_GT(r.switch_premium, 0.0);
        ASSERT_EQ(r.european.size(), K);
        EXPECT_LT(r.european[r.argmax_european] - r.max_european, 1e-15);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 3: 1-factor Gaussian Cheyette paths against the Hull-White LGM grid
// ---------------------------------------------------------------------------------------------------------------------

// b = 0, c = 0, constant lambda = 85 bp, kappa_1 = 0.03: factor 2 and y_12, y_22 stay 0 and the model is Hull-White, whose Bermudan is the LGM grid with
// zeta(t) = sigma^2 (exp(2 kappa t) - 1) / (2 kappa) at the exercise dates (the price depends on zeta only there). 5nc1 payer / receiver ATM, 24 Euler steps
// per year, Sobol with 2^13 regression paths and 2^14 pricing paths in 8 replicates. Tolerance: 4 s.e. + Euler bias + regression bias. Euler bias, measured by step doubling
// (low price at 12 / 24 / 48 / 96 steps per year with 2^17 + 2^17 paths): the error against the grid falls like 1 / steps; the 24-step price differs from the
// 96-step price by at most 0.14% of the price over the six cells (payer / receiver, ATM +- 100 bp), so the Euler allowance is 0.2%; regression bias 0.15% as above.
TEST(LsmLow, OneFactorGaussianCheyetteMatchesTheHullWhiteLgmGrid) {
    const auto curve = test::sample_curve();
    const double kappa = 0.03, lambda = 0.0085;
    constexpr double kEulerTol = 2.0e-3, kBiasTol = 1.5e-3;
    model::CheyetteParams p = test::cheyette_params(0.0);
    p.kappa1 = kappa;
    p.c = 0.0;
    p.knots = {30.0};
    p.lambdas = {lambda};
    const model::CheyetteModel cm(curve, p);
    const double atm = trade::leg_par_rate(curve, trade::FixedLeg{1.0, 5.0, 1}).forward;
    struct Case {
        bool payer;
        double off;
    };
    for (const Case c : {Case{true, 0.0}, Case{false, 0.0}}) {
        const auto b = trade::make_bermudan_nc(5.0, 1.0, 1, atm + c.off, c.payer);
        const double grid = model::lgm_bermudan_price(LgmModel::hull_white(curve, kappa, lambda, b.exercise_times), b).price;
        mc::CheyetteSimOptions a;
        a.steps_per_year = 24.0;
        mc::CheyetteSimOptions pr = a;
        pr.rqmc_replicates = 8;
        const auto reg = mc::simulate_cheyette(cm, b.exercise_times, 1u << 13, 11, a);
        const auto prc = mc::simulate_cheyette(cm, b.exercise_times, 1u << 14, 22, pr);
        LsmOptions opt;
        opt.pricing_replicates = 8;
        const auto r = mc::lsm_price(b, reg, prc, opt);
        EXPECT_NEAR(r.low, grid, 4.0 * r.low_se + (kEulerTol + kBiasTol) * grid) << (c.payer ? "payer " : "receiver ") << c.off;
        std::printf("[ lsm-chey1f ] %s %+.0f bp: low %.3f bp (s.e. %.3f) grid %.3f bp, diff %+.3f%%\n", c.payer ? "payer" : "receiver", 1e4 * c.off, 1e4 * r.low,
                    1e4 * r.low_se, 1e4 * grid, 100.0 * (r.low / grid - 1.0));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 6 (low part): bit-identical for any thread count
// ---------------------------------------------------------------------------------------------------------------------

TEST(LsmLow, BitIdenticalForOneThreadAndAllThreads) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward, true);
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    mc::LsmResult res[2];
    for (int i = 0; i < 2; ++i) {
        const auto sets = lgm_sets(lgm, b.exercise_times, 1u << 12, 1u << 12, 8, i == 0 ? 1 : 0);
        LsmOptions opt;
        opt.pricing_replicates = 8;
        res[i] = mc::lsm_price(b, sets.regression, sets.pricing, opt);
    }
    EXPECT_TRUE(same_bits(res[0].low, res[1].low));
    EXPECT_TRUE(same_bits(res[0].low_se, res[1].low_se));
    EXPECT_TRUE(same_bits(res[0].in_sample, res[1].in_sample));
    for (std::size_t k = 0; k < b.n_exercises(); ++k) EXPECT_TRUE(same_bits(res[0].dates[k].exercise_probability, res[1].dates[k].exercise_probability));

    // the same for Cheyette paths (2-factor basis)
    const model::CheyetteModel cm(curve, test::cheyette_params(5.0));
    mc::LsmResult cres[2];
    for (int i = 0; i < 2; ++i) {
        mc::CheyetteSimOptions a;
        a.n_threads = i == 0 ? 1 : 0;
        mc::CheyetteSimOptions pr = a;
        pr.rqmc_replicates = 4;
        const auto reg = mc::simulate_cheyette(cm, b.exercise_times, 2048, 11, a);
        const auto prc = mc::simulate_cheyette(cm, b.exercise_times, 2048, 22, pr);
        LsmOptions opt;
        opt.basis = LsmBasis::two_factor();
        opt.pricing_replicates = 4;
        cres[i] = mc::lsm_price(b, reg, prc, opt);
    }
    EXPECT_TRUE(same_bits(cres[0].low, cres[1].low));
    EXPECT_TRUE(same_bits(cres[0].in_sample, cres[1].in_sample));
}

// ---------------------------------------------------------------------------------------------------------------------
// Rule-replicated low price: a total s.e. that includes the noise of the exercise rule
// ---------------------------------------------------------------------------------------------------------------------

namespace {

// 10nc2 ATM payer Hull-White LGM (cheap: 8 exercise dates); the generator is i.i.d. (pseudo-random) or Sobol with `replicates` shifted groups.
struct ReplicatedCase {
    trade::BermudanSwaption bermudan;
    LgmModel lgm;
    mc::LgmGenerator generator;
};
ReplicatedCase replicated_case(int n_threads = 0, bool sobol = false, std::size_t replicates = 1) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, trade::leg_par_rate(curve, trade::FixedLeg{2.0, 10.0, 1}).forward, true);
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    mc::LgmSimOptions o;
    o.rng = sobol ? mc::RngKind::Sobol : mc::RngKind::Pseudo;
    o.rqmc_replicates = replicates;
    o.n_threads = n_threads;
    return {b, lgm, mc::LgmGenerator(lgm, o)};
}

mc::LsmReplicatedOptions replicated_options(std::size_t n_rules, std::size_t n_reg, std::size_t n_prc, std::uint64_t seed) {
    mc::LsmReplicatedOptions o;
    o.n_rules = n_rules;
    o.n_regression = n_reg;
    o.n_pricing = n_prc;
    o.seed = seed;
    return o;
}

} // namespace

// The reported figures are the plain statistics of the per-rule lows: mean, sample s.d. / sqrt(n_rules), and rule_sd = sample s.d.; the rules are different
// draws (their lows differ) and each is the lsm_price result of its own pair of path sets (its own dates / diagnostics are filled).
TEST(LsmRuleReplicated, MeanAndSeAreTheSampleStatisticsOfTheRuleLows) {
    const auto c = replicated_case();
    const auto r = mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(12, 1u << 10, 1u << 11, 5));
    ASSERT_EQ(r.lows.size(), 12u);
    ASSERT_EQ(r.rules.size(), 12u);
    double m = 0.0;
    for (double v : r.lows) m += v;
    m /= 12.0;
    double q = 0.0;
    for (double v : r.lows) q += (v - m) * (v - m);
    const double sd = std::sqrt(q / 11.0);
    EXPECT_NEAR(r.low, m, 1e-12 * m);
    EXPECT_NEAR(r.rule_sd, sd, 1e-12 * sd);
    EXPECT_NEAR(r.low_se, sd / std::sqrt(12.0), 1e-12 * sd);
    EXPECT_GT(r.low_se, 0.0);
    for (std::size_t i = 0; i < r.rules.size(); ++i) {
        EXPECT_TRUE(same_bits(r.rules[i].low, r.lows[i]));
        EXPECT_EQ(r.rules[i].dates.size(), c.bermudan.n_exercises());
        EXPECT_TRUE(r.rules[i].rule.fit(0).fitted);
        if (i > 0) EXPECT_FALSE(same_bits(r.lows[i], r.lows[0])) << "rules " << i << " and 0 must come from different path sets";
    }
    // the replicated mean is close to the Hull-White grid price (regression bias at 2^10 paths only lowers it)
    const double grid = model::lgm_bermudan_price(c.lgm, c.bermudan).price;
    EXPECT_GE(r.low, grid - 4.0 * r.low_se - 0.01 * grid);
    EXPECT_LE(r.low, grid + 4.0 * r.low_se);
}

// Coverage. Deliberately small regression sets (2^7 Sobol paths) and a pricing set of 2^14 Sobol paths in 8 shifted groups: the rule noise dominates, so the
// s.e. of ONE rule's low (pricing set only, valid thanks to the 8 groups) is far below the spread of the lows across rules, which the replicated s.e. does
// include (measured: 0.65 bp against 2.75 bp, bp of notional; with a 2^10 regression set the rule noise is only ~0.4 bp and does not show against the pricing
// noise). Ten independent replicated runs (8 rules each, different seeds) then: their means scatter like the reported s.e. says (sample s.d. of the 10 means
// within [0.4, 2.5] x the mean reported s.e.: the s.d. of an s.d. estimate from 10 values is 24%, the s.e. itself carries 7 degrees of freedom and the rule
// noise has heavy tails; measured 1.21 bp against a mean reported s.e. of 0.86 bp) and every pairwise difference of two runs is within 4 combined s.e.
// (measured worst 2.7).
TEST(LsmRuleReplicated, TotalSeCoversTheSpreadOfRuleLowsThatTheSingleRuleSeMisses) {
    const auto c = replicated_case(0, true, 1); // regression sets: one Sobol stream
    const auto pricing = replicated_case(0, true, 8); // pricing sets: Sobol in 8 shifted groups
    constexpr std::size_t kRuns = 10, kRules = 8;
    std::vector<mc::LsmReplicatedResult> runs;
    double single_se2 = 0.0, rule_sd2 = 0.0, mean_se = 0.0, worst_z = 0.0;
    for (std::size_t i = 0; i < kRuns; ++i) {
        auto o = replicated_options(kRules, 1u << 7, 1u << 14, 100 + i);
        o.lsm.pricing_replicates = 8;
        runs.push_back(mc::lsm_price_rule_replicated(c.bermudan, c.generator, pricing.generator, o));
        for (const auto& rr : runs.back().rules) single_se2 += rr.low_se * rr.low_se / static_cast<double>(kRules * kRuns);
        rule_sd2 += runs.back().rule_sd * runs.back().rule_sd / static_cast<double>(kRuns);
        mean_se += runs.back().low_se / static_cast<double>(kRuns);
    }
    EXPECT_GT(std::sqrt(rule_sd2), 2.0 * std::sqrt(single_se2)) << "the rule noise must dominate the pricing noise in this setup";
    double m = 0.0;
    for (const auto& r : runs) m += r.low / static_cast<double>(kRuns);
    double q = 0.0;
    for (const auto& r : runs) q += (r.low - m) * (r.low - m);
    const double spread = std::sqrt(q / static_cast<double>(kRuns - 1));
    EXPECT_GT(spread, 0.4 * mean_se);
    EXPECT_LT(spread, 2.5 * mean_se);
    for (std::size_t i = 0; i < kRuns; ++i)
        for (std::size_t j = i + 1; j < kRuns; ++j)
            worst_z = std::max(worst_z, std::abs(runs[i].low - runs[j].low) / std::sqrt(runs[i].low_se * runs[i].low_se + runs[j].low_se * runs[j].low_se));
    EXPECT_LT(worst_z, 4.0);
    std::printf("[ lsm-rule-replicated ] single-rule pricing s.e. %.3f bp, spread of one rule's low %.3f bp, reported total s.e. %.3f bp, s.d. of the %zu run means %.3f bp, "
                "worst pairwise z %.2f\n",
                1e4 * std::sqrt(single_se2) / c.bermudan.notional, 1e4 * std::sqrt(rule_sd2) / c.bermudan.notional, 1e4 * mean_se / c.bermudan.notional, kRuns,
                1e4 * spread / c.bermudan.notional, worst_z);
}

// Reproducible and independent of the thread count (the seeds are a pure function of (seed, rule, role)); a different seed changes the result.
TEST(LsmRuleReplicated, BitIdenticalForOneThreadAndAllThreadsAndInputValidation) {
    mc::LsmReplicatedResult res[2];
    for (int i = 0; i < 2; ++i) {
        const auto c = replicated_case(i == 0 ? 1 : 0);
        res[i] = mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(3, 1u << 9, 1u << 10, 7));
    }
    EXPECT_TRUE(same_bits(res[0].low, res[1].low));
    EXPECT_TRUE(same_bits(res[0].low_se, res[1].low_se));
    for (std::size_t i = 0; i < 3; ++i) EXPECT_TRUE(same_bits(res[0].lows[i], res[1].lows[i]));
    const auto c = replicated_case();
    const auto other = mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(3, 1u << 9, 1u << 10, 8));
    EXPECT_FALSE(same_bits(other.low, res[0].low));

    EXPECT_THROW((void)mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(1, 256, 256, 1)), std::invalid_argument);
    EXPECT_THROW((void)mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(0, 256, 256, 1)), std::invalid_argument);
    EXPECT_THROW((void)mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(2, 0, 256, 1)), std::invalid_argument);
    EXPECT_THROW((void)mc::lsm_price_rule_replicated(c.bermudan, c.generator, replicated_options(2, 256, 0, 1)), std::invalid_argument);
    auto bad = replicated_options(2, 256, 256, 1);
    bad.lsm.pricing_replicates = 3; // does not divide 256
    EXPECT_THROW((void)mc::lsm_price_rule_replicated(c.bermudan, c.generator, bad), std::invalid_argument);
    trade::BermudanSwaption broken = c.bermudan;
    broken.notional = -1.0;
    EXPECT_THROW((void)mc::lsm_price_rule_replicated(broken, c.generator, replicated_options(2, 256, 256, 1)), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 8 (LSM part): input validation
// ---------------------------------------------------------------------------------------------------------------------

TEST(LsmInputs, ValidationNamesTheInput) {
    const auto curve = test::sample_curve();
    const auto b = trade::make_bermudan_nc(6.0, 1.0, 1, 0.04, true); // exercises at 1, 2, 3, 4, 5
    const auto lgm = LgmModel::hull_white(curve, 0.03, 0.0085, b.exercise_times);
    const auto sets = lgm_sets(lgm, b.exercise_times, 256, 256, 4);
    LsmOptions opt;
    opt.pricing_replicates = 4;
    EXPECT_NO_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, opt));

    // an exercise time missing from the path dates (paths on 1, 2, 3 only), also when only one set misses it
    const auto short_sets = lgm_sets(lgm, {1.0, 2.0, 3.0}, 256, 256, 4);
    EXPECT_THROW((void)mc::lsm_price(b, short_sets.regression, short_sets.pricing, opt), std::invalid_argument);
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, short_sets.pricing, opt), std::invalid_argument);
    // other dates in the sets are ignored
    const auto extra = lgm_sets(lgm, {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 5.5}, 256, 256, 4);
    EXPECT_NO_THROW((void)mc::lsm_price(b, extra.regression, extra.pricing, opt));
    // mismatched path sets: other dates, the same number of dates with another value
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, extra.pricing, opt), std::invalid_argument);
    const auto shifted = lgm_sets(lgm, {1.0, 2.0, 3.0, 4.0, 5.1}, 256, 256, 4);
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, shifted.pricing, opt), std::invalid_argument);
    // basis: degree < 1, cross term without the short rate, bad tenor
    LsmOptions bad = opt;
    bad.basis.degree = 0;
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, bad), std::invalid_argument);
    bad = opt;
    bad.basis.cross_term = true;
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, bad), std::invalid_argument);
    bad = opt;
    bad.basis.short_rate = true;
    bad.basis.short_rate_tenor = 0.0;
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, bad), std::invalid_argument);
    EXPECT_THROW((void)mc::fit_continuation(LsmBasis{0, false, false, false, 0.25}, std::vector<double>{1.0, 2.0}, {}, {}, std::vector<double>{1.0, 2.0}, 1),
                 std::invalid_argument);
    // replicates, threshold, swaption, span sizes
    bad = opt;
    bad.pricing_replicates = 3; // does not divide 256
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, bad), std::invalid_argument);
    bad = opt;
    bad.regression_replicates = 0;
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, bad), std::invalid_argument);
    bad = opt;
    bad.min_itm_per_basis = 0;
    EXPECT_THROW((void)mc::lsm_price(b, sets.regression, sets.pricing, bad), std::invalid_argument);
    trade::BermudanSwaption broken = b;
    broken.notional = -1.0;
    EXPECT_THROW((void)mc::lsm_price(broken, sets.regression, sets.pricing, opt), std::invalid_argument);
    EXPECT_THROW((void)mc::fit_continuation(LsmBasis::one_factor(), std::vector<double>{1.0, 2.0, 3.0}, {}, {}, std::vector<double>{1.0, 2.0}, 1), std::invalid_argument);
    EXPECT_THROW((void)mc::fit_continuation(LsmBasis::two_factor(), std::vector<double>{1.0, 2.0}, {}, {}, std::vector<double>{1.0, 2.0}, 1), std::invalid_argument);
}
