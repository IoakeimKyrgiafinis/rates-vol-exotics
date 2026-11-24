// Phase 4, section 1: path generators with restart (acceptance 4 and the branch part of 8).
#include "rvx/mc/path_generator.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/lgm.hpp"

#include "cheyette_test_support.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

using namespace rvx;
using mc::CheyetteGenerator;
using mc::CheyettePaths;
using mc::CheyetteSimOptions;
using mc::LgmGenerator;
using mc::LgmPaths;
using mc::LgmSimOptions;
using mc::RngKind;
using model::CheyetteModel;
using model::LgmModel;

namespace {

LgmGenerator pseudo_lgm_generator() {
    LgmSimOptions o;
    o.rng = RngKind::Pseudo;
    return LgmGenerator(LgmModel::hull_white(test::sample_curve(), 0.03, 0.0085, {1.0, 2.0, 3.0, 5.0, 7.0, 10.0}), o);
}

CheyetteGenerator pseudo_cheyette_generator(double b, double spy = 24.0) {
    CheyetteSimOptions o;
    o.rng = RngKind::Pseudo;
    o.steps_per_year = spy;
    return CheyetteGenerator(CheyetteModel(test::sample_curve(), test::cheyette_params(b)), o);
}

bool same_values(std::span<const double> a, std::span<const double> b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return false;
    return true;
}

} // namespace

// Acceptance 4 (LGM): the exact branch reproduces N(x_k, zeta(t_j) - zeta(t_k)) and the relative deflated bond N(t_k) / N(t_j) P(t_j, T) is a martingale from t_k.
TEST(LgmGenerator, BranchReproducesTheConditionalLawAndDeflatedBondsAreMartingales) {
    const auto gen = pseudo_lgm_generator();
    const auto outer = gen.simulate({1.0, 2.0, 3.0, 5.0}, 64, 3);
    const auto& lp = dynamic_cast<const LgmPaths&>(*outer);
    const std::size_t k = 1, p = 9;
    const double tk = outer->dates()[k], xk = lp.x(k)[p];
    const std::vector<double> dates = {3.0, 5.0, 8.0, 10.0};
    const std::size_t n = 1u << 16;
    const auto inner = gen.branch(*outer, k, p, dates, n, 21);
    ASSERT_EQ(inner->n_paths(), n);
    ASSERT_EQ(inner->dates(), dates);
    const auto& ip = dynamic_cast<const LgmPaths&>(*inner);
    const double T = 12.0;
    for (std::size_t j = 0; j < dates.size(); ++j) {
        const auto x = ip.x(j);
        test::Stats s;
        for (double v : x) s.add(v);
        const double target_var = gen.model().zeta(dates[j]) - gen.model().zeta(tk);
        // mean: s.e. = sd / sqrt(n); variance of a Gaussian sample: s.e. = var sqrt(2 / (n - 1))
        EXPECT_NEAR(s.mean(), xk, 4.0 * s.se()) << "t " << dates[j];
        EXPECT_NEAR(s.var(), target_var, 4.0 * target_var * std::sqrt(2.0 / static_cast<double>(n - 1))) << "t " << dates[j];

        std::vector<double> pz(n);
        inner->zcb(j, std::vector<double>{T}, pz);
        const auto inv = inner->inv_numeraire(j);
        test::Stats d;
        for (std::size_t i = 0; i < n; ++i) d.add(inv[i] * pz[i]);
        EXPECT_NEAR(d.mean(), gen.model().zcb(tk, T, xk), 4.0 * d.se()) << "t " << dates[j];
    }
}

// Acceptance 4 (Cheyette): E[inv_numeraire(j) P(t_j, T)] = P(t_k, T | state of the outer path at t_k) from t_k, within 4 standard errors plus the Euler bias
// allowance 1.5e-4 (12 / steps per year) relative (the allowance of the Phase 3 martingale test, it applies to the restarted scheme as well).
TEST(CheyetteGenerator, BranchedDeflatedBondIsAMartingaleFromTheBranchDate) {
    const std::vector<double> outer_dates = {1.0, 2.0, 3.0, 5.0};
    const std::vector<double> dates = {3.0, 5.0, 6.0};
    const double T = 10.0, spy = 24.0;
    const std::size_t n = 1u << 13, k = 1, p = 5;
    for (double b : {0.0, 10.0}) {
        const auto gen = pseudo_cheyette_generator(b, spy);
        const auto outer = gen.simulate(outer_dates, 64, 5);
        const auto& cp = dynamic_cast<const CheyettePaths&>(*outer);
        const model::CheyetteY y{cp.y11(k)[p], cp.y12(k)[p], cp.y22(k)[p]};
        const double target = gen.model().zcb(outer->dates()[k], T, cp.x1(k)[p], cp.x2(k)[p], y);
        const auto inner = gen.branch(*outer, k, p, dates, n, 77);
        ASSERT_EQ(inner->n_paths(), n);
        for (std::size_t j = 0; j < dates.size(); ++j) {
            std::vector<double> pz(n);
            inner->zcb(j, std::vector<double>{T}, pz);
            const auto inv = inner->inv_numeraire(j);
            test::Stats d;
            for (std::size_t i = 0; i < n; ++i) d.add(inv[i] * pz[i]);
            EXPECT_NEAR(d.mean(), target, 4.0 * d.se() + 1.5e-4 * (12.0 / spy) * target) << "b " << b << " t " << dates[j];
        }
    }
}

// The inner paths are a pure function of (seed, k, p): repeated calls agree bit for bit, another p, k or seed gives other paths, and simulate() wraps the
// model simulator.
TEST(PathGenerator, BranchIsDeterministicInSeedKAndPAndSimulateWrapsTheSimulator) {
    const auto lg = pseudo_lgm_generator();
    const auto outer = lg.simulate({1.0, 2.0, 3.0}, 16, 3);
    const auto a = lg.branch(*outer, 0, 4, {2.0, 3.0}, 64, 9);
    const auto b = lg.branch(*outer, 0, 4, {2.0, 3.0}, 64, 9);
    const auto c = lg.branch(*outer, 0, 5, {2.0, 3.0}, 64, 9);
    const auto d = lg.branch(*outer, 0, 4, {2.0, 3.0}, 64, 10);
    EXPECT_TRUE(same_values(a->inv_numeraire(1), b->inv_numeraire(1)));
    EXPECT_FALSE(same_values(a->inv_numeraire(1), c->inv_numeraire(1)));
    EXPECT_FALSE(same_values(a->inv_numeraire(1), d->inv_numeraire(1)));
    const auto direct = mc::simulate_lgm(lg.model(), {1.0, 2.0, 3.0}, 16, 3, lg.options());
    EXPECT_TRUE(same_values(outer->inv_numeraire(2), direct.inv_numeraire(2)));

    const auto cg = pseudo_cheyette_generator(5.0);
    const auto couter = cg.simulate({1.0, 2.0, 3.0}, 16, 3);
    const auto ca = cg.branch(*couter, 1, 4, {3.0}, 32, 9);
    const auto cb = cg.branch(*couter, 1, 4, {3.0}, 32, 9);
    const auto cc = cg.branch(*couter, 1, 5, {3.0}, 32, 9);
    EXPECT_TRUE(same_values(ca->inv_numeraire(0), cb->inv_numeraire(0)));
    EXPECT_FALSE(same_values(ca->inv_numeraire(0), cc->inv_numeraire(0)));
    const auto cdirect = mc::simulate_cheyette(cg.model(), {1.0, 2.0, 3.0}, 16, 3, cg.options());
    EXPECT_TRUE(same_values(couter->inv_numeraire(2), cdirect.inv_numeraire(2)));
}

// Acceptance 8 (branching): wrong path type, bad indices, n_inner == 0, dates empty / non-finite / not increasing / not after t_k.
TEST(PathGenerator, BranchInputValidation) {
    const auto lg = pseudo_lgm_generator();
    const auto cg = pseudo_cheyette_generator(0.0);
    const auto lo = lg.simulate({1.0, 2.0, 3.0}, 8, 1);
    const auto co = cg.simulate({1.0, 2.0, 3.0}, 8, 1);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    // an outer set of the wrong model type
    EXPECT_THROW((void)lg.branch(*co, 0, 0, {2.0}, 4, 1), std::invalid_argument);
    EXPECT_THROW((void)cg.branch(*lo, 0, 0, {2.0}, 4, 1), std::invalid_argument);
    for (const mc::PathGenerator* g : {static_cast<const mc::PathGenerator*>(&lg), static_cast<const mc::PathGenerator*>(&cg)}) {
        const mc::RatePaths& o = g == &lg ? static_cast<const mc::RatePaths&>(*lo) : static_cast<const mc::RatePaths&>(*co);
        EXPECT_NO_THROW((void)g->branch(o, 0, 0, {2.0, 3.0}, 4, 1));
        EXPECT_THROW((void)g->branch(o, 3, 0, {4.0}, 4, 1), std::invalid_argument);          // k out of range
        EXPECT_THROW((void)g->branch(o, 0, 8, {2.0}, 4, 1), std::invalid_argument);          // p out of range
        EXPECT_THROW((void)g->branch(o, 0, 0, {2.0}, 0, 1), std::invalid_argument);          // n_inner == 0
        EXPECT_THROW((void)g->branch(o, 0, 0, {}, 4, 1), std::invalid_argument);             // no dates
        EXPECT_THROW((void)g->branch(o, 1, 0, {2.0}, 4, 1), std::invalid_argument);          // date == t_k
        EXPECT_THROW((void)g->branch(o, 1, 0, {1.5}, 4, 1), std::invalid_argument);          // date before t_k
        EXPECT_THROW((void)g->branch(o, 0, 0, {3.0, 2.5}, 4, 1), std::invalid_argument);     // not increasing
        EXPECT_THROW((void)g->branch(o, 0, 0, {2.0, 2.0}, 4, 1), std::invalid_argument);     // repeated date
        EXPECT_THROW((void)g->branch(o, 0, 0, {2.0, nan}, 4, 1), std::invalid_argument);     // non-finite
    }
}
