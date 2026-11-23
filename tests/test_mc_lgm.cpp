#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/mc/path_model.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/trade/swaption.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

using namespace rvx;
using mc::LgmSimOptions;
using mc::RngKind;
using model::LgmModel;
using trade::EuropeanSwaption;
using trade::FixedLeg;

namespace {

struct Estimate {
    double mean{}, se{};
};

// iid sample: mean and standard error
Estimate iid_estimate(const std::vector<double>& v) {
    test::Stats s;
    for (double x : v) s.add(x);
    return {s.mean(), s.se()};
}

// randomised QMC: the sample is R contiguous groups with independent digital shifts; each group mean is an unbiased estimate
Estimate group_estimate(const std::vector<double>& v, std::size_t groups) {
    const std::size_t g = v.size() / groups;
    test::Stats s;
    for (std::size_t r = 0; r < groups; ++r) {
        double sum = 0.0;
        for (std::size_t i = 0; i < g; ++i) sum += v[r * g + i];
        s.add(sum / static_cast<double>(g));
    }
    return {s.mean(), s.se()};
}

// Deflated payoff on every path of the swaption exercised at date index k, built only from the RatePaths interface.
std::vector<double> deflated_swaption_payoff(const mc::RatePaths& paths, std::size_t k, const EuropeanSwaption& sw) {
    const auto dates = sw.leg.fixed_leg_dates();
    const auto tau = sw.leg.fixed_leg_accruals();
    const std::size_t np = paths.n_paths();
    std::vector<double> p(dates.size() * np);
    paths.zcb(k, dates, p);
    const auto inv_n = paths.inv_numeraire(k);
    std::vector<double> out(np);
    for (std::size_t i = 0; i < np; ++i) {
        double annuity = 0.0;
        for (std::size_t j = 0; j < dates.size(); ++j) annuity += tau[j] * p[j * np + i];
        const double payer_value = 1.0 - p[(dates.size() - 1) * np + i] - sw.strike * annuity; // P(t_k, t_k) = 1
        out[i] = inv_n[i] * std::max(sw.payer ? payer_value : -payer_value, 0.0);
    }
    return out;
}

LgmModel sample_model(double kappa = 0.03) {
    return LgmModel(test::sample_curve(), kappa, {0.5, 1.0, 2.0, 3.5, 5.0, 7.0}, {0.4e-4, 1.0e-4, 2.6e-4, 5.5e-4, 8.0e-4, 1.1e-3});
}

const std::vector<double> kDates = {0.5, 1.0, 2.0, 3.5, 5.0, 7.0};

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 6 and the simulator part of 1
// ---------------------------------------------------------------------------------------------------------------------

TEST(LgmSimulator, StateVarianceMatchesZetaPseudo) {
    const LgmModel m = sample_model();
    const std::size_t n = 200000;
    LgmSimOptions o;
    o.rng = RngKind::Pseudo;
    const auto paths = mc::simulate_lgm(m, kDates, n, 12345, o);
    for (std::size_t k = 0; k < kDates.size(); ++k) {
        const double zeta = m.zeta(kDates[k]);
        test::Stats s;
        for (double x : paths.x(k)) s.add(x);
        // Var of the sample variance of a normal sample is 2 zeta^2 / (n - 1); of the mean zeta / n; 4 standard errors as in the spec
        EXPECT_NEAR(s.var(), zeta, 4.0 * zeta * std::sqrt(2.0 / static_cast<double>(n - 1))) << "date " << kDates[k];
        EXPECT_NEAR(s.mean(), 0.0, 4.0 * std::sqrt(zeta / static_cast<double>(n))) << "date " << kDates[k];
    }
    // increments of a driftless martingale are independent: correlation of x(t_k) and x(t_{k+1}) - x(t_k) is ~ 0 (4 / sqrt(n))
    for (std::size_t k = 0; k + 1 < kDates.size(); ++k) {
        double sxy = 0.0;
        const auto a = paths.x(k), b = paths.x(k + 1);
        for (std::size_t i = 0; i < n; ++i) sxy += a[i] * (b[i] - a[i]);
        const double cov = sxy / static_cast<double>(n);
        const double sa = std::sqrt(m.zeta(kDates[k])), sinc = std::sqrt(m.zeta(kDates[k + 1]) - m.zeta(kDates[k]));
        EXPECT_NEAR(cov, 0.0, 4.0 * sa * sinc / std::sqrt(static_cast<double>(n))) << "date " << kDates[k];
    }
}

TEST(LgmSimulator, StateVarianceMatchesZetaSobol) {
    const LgmModel m = sample_model();
    const std::size_t groups = 16, per = 16384;
    LgmSimOptions o;
    o.rng = RngKind::Sobol;
    o.rqmc_replicates = groups;
    const auto paths = mc::simulate_lgm(m, kDates, groups * per, 777, o);
    EXPECT_EQ(paths.n_replicates(), groups);
    for (std::size_t k = 0; k < kDates.size(); ++k) {
        const double zeta = m.zeta(kDates[k]);
        std::vector<double> sq(groups * per);
        const auto x = paths.x(k);
        for (std::size_t i = 0; i < sq.size(); ++i) sq[i] = x[i] * x[i]; // E[x^2] = zeta
        const auto e = group_estimate(sq, groups);
        EXPECT_NEAR(e.mean, zeta, 4.0 * e.se) << "date " << kDates[k];
        const auto m1 = group_estimate(std::vector<double>(x.begin(), x.end()), groups);
        EXPECT_NEAR(m1.mean, 0.0, 4.0 * m1.se) << "date " << kDates[k];
    }
}

TEST(LgmSimulator, DeflatedBondIsAMartingaleOnThePaths) {
    const LgmModel m = sample_model(0.05);
    const auto& curve = m.curve();
    for (const RngKind rng : {RngKind::Pseudo, RngKind::Sobol}) {
        LgmSimOptions o;
        o.rng = rng;
        const std::size_t groups = rng == RngKind::Sobol ? 16 : 1;
        o.rqmc_replicates = groups;
        const std::size_t n = rng == RngKind::Sobol ? 16 * 8192 : 200000;
        const auto paths = mc::simulate_lgm(m, kDates, n, 99, o);
        for (std::size_t k : {std::size_t{0}, std::size_t{3}, std::size_t{5}}) {
            const std::vector<double> mats = {kDates[k], kDates[k] + 1.0, 10.0, 25.0};
            std::vector<double> p(mats.size() * n);
            paths.zcb(k, mats, p);
            const auto inv_n = paths.inv_numeraire(k);
            for (std::size_t j = 0; j < mats.size(); ++j) {
                std::vector<double> y(n);
                for (std::size_t i = 0; i < n; ++i) y[i] = p[j * n + i] * inv_n[i];
                const auto e = rng == RngKind::Sobol ? group_estimate(y, groups) : iid_estimate(y);
                // E[P(t, T) / N(t)] = D(T): within 4 standard errors (pseudo: iid; Sobol: across the 16 shifted replicates)
                EXPECT_NEAR(e.mean, curve.df(mats[j]), 4.0 * e.se) << "rng " << (rng == RngKind::Sobol ? "sobol" : "pseudo") << " date " << kDates[k] << " T " << mats[j];
            }
            // P(t_k, t_k) = 1 on every path
            for (std::size_t i = 0; i < n; ++i) ASSERT_DOUBLE_EQ(p[i], 1.0);
        }
    }
}

TEST(LgmSimulator, EuropeanSwaptionMonteCarloMatchesClosedForm) {
    const LgmModel m = sample_model(0.03);
    const auto& curve = m.curve();
    const double atm = trade::leg_par_rate(curve, FixedLeg{5.0, 10.0, 1}).forward;
    for (const RngKind rng : {RngKind::Pseudo, RngKind::Sobol}) {
        LgmSimOptions o;
        o.rng = rng;
        const std::size_t groups = rng == RngKind::Sobol ? 16 : 1;
        o.rqmc_replicates = groups;
        const std::size_t n = rng == RngKind::Sobol ? 16 * 16384 : 400000;
        const auto paths = mc::simulate_lgm(m, kDates, n, 4242, o);
        const std::size_t k = 4; // t = 5.0
        ASSERT_EQ(paths.dates()[k], 5.0);
        for (bool payer : {true, false}) {
            for (double dK : {-0.01, 0.0, 0.01}) {
                const EuropeanSwaption sw{5.0, {5.0, 10.0, 1}, atm + dK, payer, 1.0};
                const auto y = deflated_swaption_payoff(paths, k, sw);
                const auto e = rng == RngKind::Sobol ? group_estimate(y, groups) : iid_estimate(y);
                const double closed = model::lgm_european_price(m, sw);
                EXPECT_NEAR(e.mean, closed, 4.0 * e.se) << "rng " << (rng == RngKind::Sobol ? "sobol" : "pseudo") << (payer ? " payer" : " receiver") << " dK " << dK;
                // the estimate is informative: standard error well below 1% of the price
                EXPECT_LT(e.se, 0.01 * closed);
            }
        }
    }
}

TEST(LgmSimulator, BitIdenticalForAnyThreadCount) {
    const LgmModel m = sample_model();
    struct Cfg {
        RngKind rng;
        bool antithetic;
        std::size_t reps;
        std::size_t n_paths, block;
    };
    for (const Cfg c : {Cfg{RngKind::Pseudo, false, 1, 5003, 256}, Cfg{RngKind::Pseudo, true, 1, 5002, 128}, Cfg{RngKind::Sobol, false, 1, 5003, 256},
                        Cfg{RngKind::Sobol, true, 4, 5000, 100}, Cfg{RngKind::Sobol, false, 3, 6003, 64}}) {
        LgmSimOptions o;
        o.rng = c.rng;
        o.antithetic = c.antithetic;
        o.rqmc_replicates = c.reps;
        o.block_size = c.block;
        o.n_threads = 1;
        const auto one = mc::simulate_lgm(m, kDates, c.n_paths, 31, o);
        for (int threads : {0, 2, 3, 7}) {
            o.n_threads = threads;
            const auto many = mc::simulate_lgm(m, kDates, c.n_paths, 31, o);
            for (std::size_t k = 0; k < kDates.size(); ++k) {
                // bitwise equality (exact == on doubles is intended: the blocks are seeded per block, never per thread)
                EXPECT_TRUE(std::equal(one.x(k).begin(), one.x(k).end(), many.x(k).begin())) << "threads " << threads << " date " << k;
                EXPECT_TRUE(std::equal(one.inv_numeraire(k).begin(), one.inv_numeraire(k).end(), many.inv_numeraire(k).begin()))
                    << "threads " << threads << " date " << k;
            }
        }
    }
}

TEST(LgmSimulator, SeedsAntitheticsAndFlatSegments) {
    const LgmModel m = sample_model();
    LgmSimOptions o;
    o.rng = RngKind::Pseudo;
    const auto a = mc::simulate_lgm(m, kDates, 1000, 1, o), b = mc::simulate_lgm(m, kDates, 1000, 1, o), c = mc::simulate_lgm(m, kDates, 1000, 2, o);
    EXPECT_TRUE(std::equal(a.x(3).begin(), a.x(3).end(), b.x(3).begin()));
    EXPECT_FALSE(std::equal(a.x(3).begin(), a.x(3).end(), c.x(3).begin()));
    o.rng = RngKind::Sobol;
    const auto s1 = mc::simulate_lgm(m, kDates, 1000, 1, o), s2 = mc::simulate_lgm(m, kDates, 1000, 2, o);
    EXPECT_FALSE(std::equal(s1.x(3).begin(), s1.x(3).end(), s2.x(3).begin()));

    // antithetic pairs are exact mirror images, and the pair mean of an odd functional vanishes
    LgmSimOptions anti;
    anti.antithetic = true;
    for (const RngKind rng : {RngKind::Pseudo, RngKind::Sobol}) {
        anti.rng = rng;
        const auto p = mc::simulate_lgm(m, kDates, 1000, 5, anti);
        for (std::size_t k = 0; k < kDates.size(); ++k)
            for (std::size_t i = 0; i < 1000; i += 2) ASSERT_EQ(p.x(k)[i + 1], -p.x(k)[i]);
    }

    // a flat zeta segment (no variance between 2 and 3) leaves the state unchanged; zero model: x = 0 and 1 / N = D(t)
    const LgmModel flat(test::sample_curve(), 0.03, {1.0, 2.0, 3.0, 4.0}, {1e-4, 2e-4, 2e-4, 5e-4});
    const auto f = mc::simulate_lgm(flat, {1.0, 2.0, 3.0, 4.0}, 200, 7);
    for (std::size_t i = 0; i < 200; ++i) EXPECT_EQ(f.x(2)[i], f.x(1)[i]);
    const LgmModel none(test::sample_curve(), 0.03, {}, {});
    const auto z = mc::simulate_lgm(none, {1.0, 5.0}, 64, 7);
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(z.x(1)[i], 0.0);
        EXPECT_DOUBLE_EQ(z.inv_numeraire(1)[i], none.curve().df(5.0));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 7 (simulator part)
// ---------------------------------------------------------------------------------------------------------------------

TEST(LgmSimulator, InputValidation) {
    const LgmModel m = sample_model();
    EXPECT_THROW((void)mc::simulate_lgm(m, {}, 100, 1), std::invalid_argument);
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0, 1.0}, 100, 1), std::invalid_argument);
    EXPECT_THROW((void)mc::simulate_lgm(m, {2.0, 1.0}, 100, 1), std::invalid_argument);
    EXPECT_THROW((void)mc::simulate_lgm(m, {0.0, 1.0}, 100, 1), std::invalid_argument);
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0, std::numeric_limits<double>::quiet_NaN()}, 100, 1), std::invalid_argument);
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 0, 1), std::invalid_argument);
    LgmSimOptions o;
    o.block_size = 0;
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 100, 1, o), std::invalid_argument);
    o = {};
    o.antithetic = true;
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 101, 1, o), std::invalid_argument);
    o.block_size = 255;
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 100, 1, o), std::invalid_argument);
    o = {};
    o.n_threads = -1;
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 100, 1, o), std::invalid_argument);
    o = {};
    o.rqmc_replicates = 0;
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 100, 1, o), std::invalid_argument);
    o = {};
    o.rqmc_replicates = 7; // does not divide 100
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 100, 1, o), std::invalid_argument);
    o = {};
    o.rng = RngKind::Pseudo;
    o.rqmc_replicates = 2; // replicates need Sobol
    EXPECT_THROW((void)mc::simulate_lgm(m, {1.0}, 100, 1, o), std::invalid_argument);
}

TEST(LgmSimulator, ZcbArgumentChecks) {
    const LgmModel m = sample_model();
    const auto paths = mc::simulate_lgm(m, kDates, 64, 3);
    std::vector<double> out(2 * 64);
    EXPECT_NO_THROW(paths.zcb(2, std::vector<double>{2.0, 9.0}, out));
    EXPECT_THROW(paths.zcb(2, std::vector<double>{1.5, 9.0}, out), std::invalid_argument);                         // maturity before t_k
    EXPECT_THROW(paths.zcb(2, std::vector<double>{2.0, std::numeric_limits<double>::quiet_NaN()}, out), std::invalid_argument);
    EXPECT_THROW(paths.zcb(2, std::vector<double>{2.0, 9.0, 10.0}, out), std::invalid_argument);                  // out too small
    EXPECT_THROW(paths.zcb(kDates.size(), std::vector<double>{2.0}, out), std::invalid_argument);                 // k out of range
    EXPECT_THROW((void)paths.inv_numeraire(kDates.size()), std::invalid_argument);
    EXPECT_THROW((void)paths.x(kDates.size()), std::invalid_argument);
    // through the interface
    const mc::RatePaths& iface = paths;
    EXPECT_EQ(iface.n_paths(), 64u);
    EXPECT_EQ(iface.dates(), kDates);
    EXPECT_EQ(iface.inv_numeraire(0).size(), 64u);
}
