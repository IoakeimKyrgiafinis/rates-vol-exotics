// Phase 3 acceptance 1 (MC part: sample covariance), 2b (G2++ limit by MC), 3 (martingale), 4 (simulator properties) and 5 (approximate
// swaption vs the model's own MC). Sizes are chosen so the file runs in a few seconds even single-threaded.
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/mc/path_model.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/model/g2pp.hpp"
#include "rvx/trade/swaption.hpp"

#include "cheyette_test_support.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;
using mc::CheyetteSimOptions;
using mc::RngKind;
using model::CheyetteModel;
using model::CheyetteParams;
using test::Estimate;
using test::group_estimate;
using test::iid_estimate;
using trade::EuropeanSwaption;
using trade::FixedLeg;

namespace {

constexpr std::size_t kReplicates = 8;

CheyetteSimOptions sobol_options(double spy, std::size_t reps = kReplicates) {
    CheyetteSimOptions o;
    o.rng = RngKind::Sobol;
    o.rqmc_replicates = reps;
    o.steps_per_year = spy;
    return o;
}

// Exact moments of the Euler scheme for b = 0 and constant lambda (x_{n+1} = (1 - kappa dt) x_n + dt y_bar(t_n) 1 + sigma sqrt(dt) Z with Z
// independent of x_n, y_n = y_bar(t_n) exactly): E[x] and Cov[x] after `steps` steps of length dt. This is the deterministic discretisation
// bias reference: the MC must match it within sampling error, and it differs from the continuous-time (s, y_bar) by O(dt).
struct Moments {
    double m[2]{};
    double c11{}, c12{}, c22{};
};
Moments euler_moments(const CheyetteModel& model, double lambda, double dt, int steps) {
    const auto& p = model.params();
    const double k[2] = {p.kappa1, p.kappa2};
    const double a11 = lambda * lambda, a12 = lambda * lambda * p.c * p.rho, a22 = lambda * lambda * p.c * p.c;
    Moments s;
    for (int n = 0; n < steps; ++n) {
        const auto y = model.y_bar(n * dt);
        const double f1 = 1.0 - k[0] * dt, f2 = 1.0 - k[1] * dt;
        const double m0 = f1 * s.m[0] + dt * (y.y11 + y.y12), m1 = f2 * s.m[1] + dt * (y.y12 + y.y22);
        const double c11 = f1 * f1 * s.c11 + dt * a11, c12 = f1 * f2 * s.c12 + dt * a12, c22 = f2 * f2 * s.c22 + dt * a22;
        s.m[0] = m0;
        s.m[1] = m1;
        s.c11 = c11;
        s.c12 = c12;
        s.c22 = c22;
    }
    return s;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 1 (MC part)
// ---------------------------------------------------------------------------------------------------------------------

TEST(CheyetteSimulator, GaussianMomentsMatchTheEulerSchemeAndConvergeToYBar) {
    // b = 0, constant lambda: Cov[x(t)] = y_bar(t) and E[x(t)] = s(t) in continuous time (acceptance 1). The Euler scheme has its own exact
    // moments (euler_moments); (a) the MC sample moments must match THOSE within 4 standard errors (8 shifted Sobol replicates), so no
    // discretisation allowance is needed there, and (b) the Euler moments approach the continuous ones with O(dt): the bias halves
    // when steps_per_year doubles (ratio in [1.8, 2.2]) and stays below a stated bound (see below).
    const double lambda = 0.0085;
    const CheyetteParams p = test::cheyette_const_params(lambda);
    const CheyetteModel m(test::sample_curve(), p);
    const std::vector<double> dates = {1.0, 3.0};

    // (b) deterministic bias study
    double prev_mean = 0.0, prev_cov = 0.0;
    for (double spy : {12.0, 24.0, 48.0, 96.0}) {
        const double dt = 1.0 / spy;
        double err_mean = 0.0, err_cov = 0.0;
        for (double t : dates) {
            const auto e = euler_moments(m, lambda, dt, static_cast<int>(std::lround(t * spy)));
            const auto y = m.y_bar(t);
            const auto s = test::cheyette_mean_shift(p, lambda, t);
            err_mean = std::max({err_mean, std::abs(e.m[0] / s[0] - 1.0), std::abs(e.m[1] / s[1] - 1.0)});
            err_cov = std::max({err_cov, std::abs(e.c11 / y.y11 - 1.0), std::abs(e.c12 / y.y12 - 1.0), std::abs(e.c22 / y.y22 - 1.0)});
        }
        // Bounds, from the scheme: the mean drifts with the lagged y_n, relative error ~ -dt / t (observed 1.03 dt / t, worst at t = 1, the first date);
        // the covariance entries carry the OU-Euler bias ~ kappa dt / 2 per factor and 2x that with the correlated start (observed <= 0.78 kappa_2 dt).
        EXPECT_LT(err_mean, 1.1 * dt / dates.front()) << "spy " << spy;
        EXPECT_LT(err_cov, p.kappa2 * dt) << "spy " << spy;
        if (prev_mean > 0.0) {
            for (const double ratio : {prev_mean / err_mean, prev_cov / err_cov}) {
                EXPECT_GT(ratio, 1.8) << "spy " << spy; // first order: halving dt halves the bias
                EXPECT_LT(ratio, 2.2) << "spy " << spy;
            }
        }
        std::printf("[ euler  ] steps/year %3.0f: max relative bias vs the continuous model: E[x] %.3e, Cov[x] %.3e\n", spy, err_mean, err_cov);
        prev_mean = err_mean;
        prev_cov = err_cov;
    }

    // (a) MC vs the exact Euler moments
    const double spy = 24.0;
    const std::size_t n = 8 * 8192;
    const auto paths = mc::simulate_cheyette(m, dates, n, 777, sobol_options(spy));
    for (std::size_t k = 0; k < dates.size(); ++k) {
        const auto e = euler_moments(m, lambda, 1.0 / spy, static_cast<int>(std::lround(dates[k] * spy)));
        const auto x1 = paths.x1(k), x2 = paths.x2(k);
        std::vector<double> v0(n), v1(n), v00(n), v01(n), v11(n);
        for (std::size_t i = 0; i < n; ++i) {
            v0[i] = x1[i];
            v1[i] = x2[i];
            v00[i] = x1[i] * x1[i];
            v01[i] = x1[i] * x2[i];
            v11[i] = x2[i] * x2[i];
        }
        const struct {
            const std::vector<double>& v;
            double expect;
            const char* name;
        } items[] = {{v0, e.m[0], "E[x1]"},
                     {v1, e.m[1], "E[x2]"},
                     {v00, e.c11 + e.m[0] * e.m[0], "E[x1^2]"},
                     {v01, e.c12 + e.m[0] * e.m[1], "E[x1 x2]"},
                     {v11, e.c22 + e.m[1] * e.m[1], "E[x2^2]"}};
        for (const auto& it : items) {
            const auto est = group_estimate(it.v, kReplicates);
            EXPECT_NEAR(est.mean, it.expect, 4.0 * est.se) << it.name << " at t = " << dates[k];
        }
        // y is deterministic for phi = 1: every path carries y_bar(t) (to rounding)
        const auto y = m.y_bar(dates[k]);
        for (std::size_t i = 0; i < n; i += 997) {
            EXPECT_NEAR(paths.y11(k)[i] / y.y11, 1.0, 1e-12);
            EXPECT_NEAR(paths.y12(k)[i] / y.y12, 1.0, 1e-12);
            EXPECT_NEAR(paths.y22(k)[i] / y.y22, 1.0, 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 2b
// ---------------------------------------------------------------------------------------------------------------------

TEST(CheyetteSimulator, MonteCarloSwaptionsMatchG2ppClosedFormInTheGaussianLimit) {
    // b = 0, constant lambda: Cheyette MC European swaptions equal the G2++ closed form (strikes >= 40 bp from ATM: Phase 2's oracle note) within
    // 4 standard errors (8 shifted Sobol replicates) plus the Euler discretisation bias. The bias is measured with 12 and 96 steps per
    // year) and must shrink (the mean absolute relative gap over the four strikes falls from 12 to 96 steps per year); the allowance is
    // B(spy) = 0.4% * (12 / spy) of the price (observed worst relative gap 0.3% at 12 / year, shrinking: see the printed lines).
    const double lambda = 0.0085;
    const CheyetteParams p = test::cheyette_const_params(lambda);
    const auto curve = test::sample_curve();
    const CheyetteModel m(curve, p);
    const model::G2pp g2(curve, {p.kappa1, p.kappa2, lambda, p.c * lambda, p.rho});
    const std::vector<double> dates = {2.0};
    const std::size_t n = 8 * 16384;
    const double fwd = trade::leg_par_rate(curve, FixedLeg{2.0, 7.0, 1}).forward;
    double mean_rel[2] = {0, 0}, worst_se_rel = 0.0;
    int idx = 0;
    for (double spy : {12.0, 96.0}) {
        const auto paths = mc::simulate_cheyette(m, dates, n, 2024, sobol_options(spy));
        for (double dK : {-0.01, -0.004, 0.004, 0.01}) {
            const bool payer = dK > 0;
            const EuropeanSwaption sw{2.0, {2.0, 7.0, 1}, fwd + dK, payer, 1.0}; // out-of-the-money side
            const Estimate e = group_estimate(test::deflated_swaption_payoff(paths, 0, sw), kReplicates);
            const double closed = g2.swaption(model::SwaptionSpec::regular(2.0, 5.0, fwd + dK, payer));
            EXPECT_NEAR(e.mean, closed, 4.0 * e.se + 0.004 * (12.0 / spy) * closed) << "spy " << spy << " dK " << dK;
            mean_rel[idx] += 0.25 * std::abs(e.mean - closed) / closed;
            worst_se_rel = std::max(worst_se_rel, e.se / closed);
        }
        ++idx;
    }
    std::printf("[ g2pp   ] mean relative |MC - G2++| over strikes: %.3e (12/y), %.3e (96/y); worst MC s.e. %.2e relative\n", mean_rel[0], mean_rel[1], worst_se_rel);

    EXPECT_LT(mean_rel[1], mean_rel[0]);
    EXPECT_LT(worst_se_rel, 0.005);
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 3
// ---------------------------------------------------------------------------------------------------------------------

TEST(CheyetteSimulator, DeflatedBondIsAMartingaleWithShrinkingBias) {
    // E[inv_numeraire(t) P(t, T)] = P(0, T) for b in {-10, 0, 10, 25}: Sobol (s.e. across 8 shifts) at 12 and 24 steps per year, pseudo (iid s.e.) at 24; within
    // 4 standard errors plus the Euler bias allowance B(spy) = 1.5e-4 * (12 / spy) relative (first order scheme; observed worst 6.3e-5 at 12 / year,
    // 3.5e-5 at 24). The worst Sobol bias over all cells shrinks when steps per year double.
    const auto curve = test::sample_curve();
    const std::vector<double> dates = {1.0, 3.0, 6.0};
    const std::vector<double> mats = {15.0, 9.0, 8.0};
    double worst_bias_sobol[2] = {0, 0};
    for (double b : {-10.0, 0.0, 10.0, 25.0}) {
        const CheyetteModel m(curve, test::cheyette_params(b));
        struct Run {
            RngKind rng;
            double spy;
            int idx;
        };
        for (const Run run : {Run{RngKind::Sobol, 12.0, 0}, Run{RngKind::Sobol, 24.0, 1}, Run{RngKind::Pseudo, 24.0, -1}}) {
            CheyetteSimOptions o;
            o.rng = run.rng;
            o.steps_per_year = run.spy;
            o.rqmc_replicates = run.rng == RngKind::Sobol ? kReplicates : 1;
            const std::size_t n = run.rng == RngKind::Sobol ? kReplicates * 4096 : 30000;
            const auto paths = mc::simulate_cheyette(m, dates, n, 99, o);
            for (std::size_t k = 0; k < dates.size(); ++k) {
                const std::vector<double> mt = {dates[k], dates[k] + 1.0, mats[k]};
                std::vector<double> pz(mt.size() * n);
                paths.zcb(k, mt, pz);
                const auto inv_n = paths.inv_numeraire(k);
                for (std::size_t j = 0; j < mt.size(); ++j) {
                    std::vector<double> y(n);
                    for (std::size_t i = 0; i < n; ++i) y[i] = pz[j * n + i] * inv_n[i];
                    const auto e = run.rng == RngKind::Sobol ? group_estimate(y, kReplicates) : iid_estimate(y);
                    const double target = curve.df(mt[j]);
                    EXPECT_NEAR(e.mean, target, 4.0 * e.se + 1.5e-4 * (12.0 / run.spy) * target)
                        << "b " << b << (run.rng == RngKind::Sobol ? " sobol" : " pseudo") << " spy " << run.spy << " t " << dates[k] << " T " << mt[j];
                    if (run.idx >= 0) worst_bias_sobol[run.idx] = std::max(worst_bias_sobol[run.idx], std::abs(e.mean / target - 1.0));
                }
            }
        }
    }
    std::printf("[ martin ] worst |E[deflated bond]/P(0,T) - 1| (Sobol): %.3e at 12 steps/year, %.3e at 24\n", worst_bias_sobol[0], worst_bias_sobol[1]);
    EXPECT_LT(worst_bias_sobol[1], worst_bias_sobol[0]);
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 4
// ---------------------------------------------------------------------------------------------------------------------

namespace {
bool same_bytes(std::span<const double> a, std::span<const double> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}
} // namespace

TEST(CheyetteSimulator, BitIdenticalForAnyThreadCountAndSobolReplicatesGiveAStandardError) {
    const CheyetteModel m(test::sample_curve(), test::cheyette_params(15.0));
    const std::vector<double> dates = {0.5, 1.0, 2.5};
    struct Cfg {
        RngKind rng;
        bool antithetic;
        std::size_t reps, n_paths, block;
    };
    for (const Cfg c : {Cfg{RngKind::Pseudo, false, 1, 3003, 256}, Cfg{RngKind::Pseudo, true, 1, 3002, 128}, Cfg{RngKind::Sobol, false, 1, 3003, 256},
                        Cfg{RngKind::Sobol, true, 4, 3000, 100}, Cfg{RngKind::Sobol, false, 3, 3003, 64}}) {
        CheyetteSimOptions o;
        o.rng = c.rng;
        o.antithetic = c.antithetic;
        o.rqmc_replicates = c.reps;
        o.block_size = c.block;
        o.n_threads = 1;
        const auto one = mc::simulate_cheyette(m, dates, c.n_paths, 31, o);
        for (int threads : {0, 2, 3, 7}) {
            o.n_threads = threads;
            const auto many = mc::simulate_cheyette(m, dates, c.n_paths, 31, o);
            for (std::size_t k = 0; k < dates.size(); ++k) {
                EXPECT_TRUE(same_bytes(one.x1(k), many.x1(k)) && same_bytes(one.x2(k), many.x2(k)) && same_bytes(one.y11(k), many.y11(k)) &&
                            same_bytes(one.y12(k), many.y12(k)) && same_bytes(one.y22(k), many.y22(k)) && same_bytes(one.inv_numeraire(k), many.inv_numeraire(k)))
                    << "threads " << threads << " date " << k;
            }
            EXPECT_EQ(one.phi_floor_hits(), many.phi_floor_hits());
        }
    }
    // a different seed changes the paths; the same seed reproduces them
    CheyetteSimOptions o;
    const auto a = mc::simulate_cheyette(m, dates, 500, 1, o), b = mc::simulate_cheyette(m, dates, 500, 1, o), d = mc::simulate_cheyette(m, dates, 500, 2, o);
    EXPECT_TRUE(same_bytes(a.x1(2), b.x1(2)));
    EXPECT_FALSE(same_bytes(a.x1(2), d.x1(2)));

    // Sobol replicates give a standard error that shrinks with the number of points per replicate (no s.e. is claimed for one replicate)
    const EuropeanSwaption sw{2.5, {2.5, 7.5, 1}, trade::leg_par_rate(m.curve(), FixedLeg{2.5, 7.5, 1}).forward, true, 1.0};
    double se_small = 0.0, se_big = 0.0;
    for (std::size_t per : {std::size_t{1024}, std::size_t{8192}}) {
        const auto paths = mc::simulate_cheyette(m, dates, 8 * per, 5, sobol_options(24.0));
        EXPECT_EQ(paths.n_replicates(), kReplicates);
        const auto e = group_estimate(test::deflated_swaption_payoff(paths, 2, sw), kReplicates);
        EXPECT_GT(e.se, 0.0);
        (per == 1024 ? se_small : se_big) = e.se;
    }
    EXPECT_LT(se_big, se_small);
}

TEST(CheyetteSimulator, YStaysSymmetricPsdAndTheFloorCountIsReported) {
    // dates = every step of the 24 / year grid up to 2 years, so the PSD check sees EVERY step on EVERY path. y is stored as (y11, y12, y22), hence
    // symmetric by construction; the smallest eigenvalue (a + c) / 2 - sqrt(((a - c) / 2)^2 + b^2) must be >= -1e-14 (the update is a sum of PSD
    // matrices: Schur product of sigma sigma^T with the Gram matrix of exp(-kappa s)). The floor count is recomputed from the stored states.
    std::vector<double> dates;
    for (int j = 1; j <= 48; ++j) dates.push_back(j / 24.0);
    for (double b : {0.0, 25.0, 150.0}) { // b = 150: phi hits the floor when x1 + x2 < -0.0063, a 1 - 2 sd event
        const CheyetteModel m(test::sample_curve(), test::cheyette_params(b));
        CheyetteSimOptions o;
        o.rng = RngKind::Pseudo;
        o.steps_per_year = 24.0;
        const std::size_t n = 4000;
        const auto paths = mc::simulate_cheyette(m, dates, n, 8, o);
        EXPECT_EQ(paths.n_steps(), 48u); // knots at 1, 2 are on the grid already
        double min_eig = 1e300;
        std::size_t hits = 0;
        const double phi_min = m.params().phi_min;
        for (std::size_t k = 0; k < dates.size(); ++k) {
            for (std::size_t i = 0; i < n; ++i) {
                const double a = paths.y11(k)[i], c = paths.y22(k)[i], d = paths.y12(k)[i];
                min_eig = std::min(min_eig, 0.5 * (a + c) - std::sqrt(0.25 * (a - c) * (a - c) + d * d));
                if (k + 1 < dates.size()) hits += (1.0 + b * (paths.x1(k)[i] + paths.x2(k)[i]) < phi_min) ? 1 : 0; // left point of step k + 1
            }
        }
        EXPECT_GE(min_eig, -1e-14) << "b " << b;
        EXPECT_EQ(paths.phi_floor_hits(), hits) << "b " << b;
        std::printf("[ psd    ] b %4.0f: min eigenvalue of y over %zu path-steps %.3e, phi floor active in %zu of them\n", b, n * dates.size(), min_eig, hits);
        if (b == 0.0) EXPECT_EQ(hits, 0u);
        if (b == 150.0) EXPECT_GT(hits, 0u);
    }
}

TEST(CheyetteSimulator, InputValidationAndZcbArgumentChecks) {
    const CheyetteModel m(test::sample_curve(), test::cheyette_params(5.0));
    auto bad = [&](auto&& f, const char* what) {
        try {
            f();
            FAIL() << what;
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(what), std::string::npos) << e.what();
        }
    };
    CheyetteSimOptions o;
    bad([&] { (void)mc::simulate_cheyette(m, {}, 10, 1, o); }, "dates must not be empty");
    bad([&] { (void)mc::simulate_cheyette(m, {0.0, 1.0}, 10, 1, o); }, "dates[0]");
    bad([&] { (void)mc::simulate_cheyette(m, {-1.0}, 10, 1, o); }, "dates[0]");
    bad([&] { (void)mc::simulate_cheyette(m, {1.0, 1.0}, 10, 1, o); }, "strictly increasing");
    bad([&] { (void)mc::simulate_cheyette(m, {2.0, 1.0}, 10, 1, o); }, "strictly increasing");
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 0, 1, o); }, "n_paths");
    o.block_size = 0;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 10, 1, o); }, "block_size");
    o = {};
    o.antithetic = true;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 11, 1, o); }, "antithetic");
    o = {};
    o.n_threads = -1;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 10, 1, o); }, "n_threads");
    o = {};
    o.rqmc_replicates = 0;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 10, 1, o); }, "rqmc_replicates");
    o = {};
    o.rqmc_replicates = 3;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 10, 1, o); }, "multiple of rqmc_replicates");
    o.rng = RngKind::Pseudo;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 9, 1, o); }, "Sobol");
    o = {};
    o.steps_per_year = 0.0;
    bad([&] { (void)mc::simulate_cheyette(m, {1.0}, 10, 1, o); }, "steps_per_year");

    const auto paths = mc::simulate_cheyette(m, {0.5, 1.0}, 64, 3, CheyetteSimOptions{});
    std::vector<double> out(64);
    const std::vector<double> before = {0.9};
    bad([&] { paths.zcb(1, before, out); }, "maturities[0]");
    bad([&] { paths.zcb(2, std::vector<double>{2.0}, out); }, "date index");
    bad([&] { paths.zcb(0, std::vector<double>{2.0, 3.0}, out); }, "out must have");
    bad([&] { (void)paths.inv_numeraire(2); }, "date index");
    bad([&] { (void)paths.x1(5); }, "date index");
    // P(t_k, t_k) = 1 on every path
    paths.zcb(1, std::vector<double>{1.0}, out);
    for (double v : out) EXPECT_DOUBLE_EQ(v, 1.0);
    // the RatePaths view
    const mc::RatePaths& view = paths;
    EXPECT_EQ(view.n_paths(), 64u);
    EXPECT_EQ(view.dates().size(), 2u);
}

// ---------------------------------------------------------------------------------------------------------------------
// Acceptance 5
// ---------------------------------------------------------------------------------------------------------------------

TEST(CheyetteSwaptionApproximation, MatchesMonteCarloOfTheModelItself) {
    // Approximate formula (cheyette_swaption.hpp, with the annuity-measure centring of step 3b) vs the model's own MC (Sobol, 8 shifts x 4096 paths, 24 steps / year;
    // OTM side: payer at and above the forward, receiver below) for b in {-10, 10, 25}, expiries {1, 5, 10}, tenors {5, 10}, offsets {-200, -100, 0, 100, 200} bp.
    // Spec bound: |approx vol - MC vol| < max(4 s.e., 1.0 bp) for |offset| <= 100 bp (measured worst 0.95 bp: b = 25, 10y10y, -100 bp; the uncentred formula
    // reached 2.6 bp). At +-200 bp: max(4 s.e., 1.1 bp); the measured worst gap over the cells with s.e. <= 0.2 bp is 1.00 bp (b = 25: 5y10y at +200 and
    // 10y10y at -200; 0.99 bp for b = -10, 5y10y at -200), the 1y cells have s.e. 0.5 - 1.7 bp at +-200 bp and are covered by the 4 s.e. term. The residual is the second-order
    // part of the skew (curve-induced smile slope ~0.3 bp per 100 bp as in the G2++ comparison, plus O(b^2 lambda^2) terms). The MC itself is validated above
    // (G2++ limit, martingale); the discretisation bias of the 24-step MC vol is < 0.1 bp (step doubling 24 -> 96 changes the cells below by <= 0.1 bp).
    // The whole gap table is printed.
    const auto curve = test::sample_curve();
    const std::vector<double> expiries = {1.0, 5.0, 10.0};
    double worst100 = 0.0, worst200 = 0.0, worst200_precise = 0.0;
    for (double b : {-10.0, 10.0, 25.0}) {
        CheyetteParams p = test::cheyette_params(b);
        p.lambdas = {0.0085, 0.0090, 0.0092, 0.0092, 0.0088, 0.0082}; // vols ~ 65 - 80 bp at all expiries so that +-200 bp is not 4+ sd out
        const CheyetteModel m(curve, p);
        const auto paths = mc::simulate_cheyette(m, expiries, kReplicates * 4096, 12345, sobol_options(24.0));
        for (std::size_t k = 0; k < expiries.size(); ++k) {
            for (double tenor : {5.0, 10.0}) {
                const FixedLeg leg{expiries[k], expiries[k] + tenor, 1};
                const model::CheyetteSwaptionApprox ap(m, leg);
                std::string row;
                for (double off : {-200.0, -100.0, 0.0, 100.0, 200.0}) {
                    const double K = ap.forward() + 1e-4 * off;
                    const bool payer = off >= 0.0;
                    const EuropeanSwaption sw{expiries[k], leg, K, payer, 1.0};
                    const Estimate e = group_estimate(test::deflated_swaption_payoff(paths, k, sw), kReplicates);
                    ASSERT_GT(e.mean, 0.0);
                    const auto mcv = test::implied_vol_estimate(e, ap.forward(), K, expiries[k], ap.annuity(), payer);
                    const double gap_bp = 1e4 * (ap.implied_vol(K) - mcv.vol);
                    const double se_bp = 1e4 * mcv.se;
                    char cell[48];
                    std::snprintf(cell, sizeof cell, " %+.0f:%+.2f(%.2f)", off, gap_bp, se_bp);
                    row += cell;
                    if (std::abs(off) <= 100.0) {
                        worst100 = std::max(worst100, std::abs(gap_bp));
                        EXPECT_LT(std::abs(gap_bp), std::max(4.0 * se_bp, 1.0)) << "b " << b << " expiry " << expiries[k] << " tenor " << tenor << " offset " << off << " (s.e. " << se_bp << " bp)";
                    } else {
                        worst200 = std::max(worst200, std::abs(gap_bp));
                        if (se_bp <= 0.2) worst200_precise = std::max(worst200_precise, std::abs(gap_bp));
                        EXPECT_LT(std::abs(gap_bp), std::max(4.0 * se_bp, 1.1)) << "b " << b << " expiry " << expiries[k] << " tenor " << tenor << " offset " << off << " (s.e. " << se_bp << " bp)";
                    }
                }
                std::printf("[ approx ] b %+3.0f expiry %2.0f tenor %2.0f: offset:gap_bp(se_bp)%s\n", b, expiries[k], tenor, row.c_str());
            }
        }
    }
    std::printf("[ approx ] worst |approx - MC| vol gap: %.2f bp for |offset| <= 100, %.2f bp at 200 (%.2f bp over cells with s.e. <= 0.2 bp)\n", worst100, worst200, worst200_precise);
}

TEST(CheyetteSwaptionApproximation, CentringMatchesTheAnnuityMeasureMeanOfTheState) {
    // mu(T_e) = E^A[x1 + x2] of the centring (step 3b) against the Gaussian model's own annuity-measure mean from MC: E^A[X] = E[inv_numeraire(T_e) A(T_e) X] / A(0)
    // (A(T_e) the annuity of the leg at the expiry), b = 0 (so the paths are exactly Gaussian), 10y expiry on 10y and 5y tenors, Sobol 8 x 4096 paths. The
    // formula freezes the annuity weights at (0, y_bar), the MC does not: the test allows 4 s.e. plus 5% of |mu| (observed gap printed).
    const auto curve = test::sample_curve();
    CheyetteParams p = test::cheyette_params(0.0);
    p.lambdas = {0.0085, 0.0090, 0.0092, 0.0092, 0.0088, 0.0082};
    const CheyetteModel m(curve, p);
    const std::vector<double> dates = {10.0};
    const auto paths = mc::simulate_cheyette(m, dates, kReplicates * 4096, 4321, sobol_options(24.0));
    for (double tenor : {5.0, 10.0}) {
        const FixedLeg leg{10.0, 10.0 + tenor, 1};
        const auto pay = leg.fixed_leg_dates();
        const auto tau = leg.fixed_leg_accruals();
        const std::size_t n = paths.n_paths();
        std::vector<double> pz(pay.size() * n);
        paths.zcb(0, pay, pz);
        const auto inv_n = paths.inv_numeraire(0), x1 = paths.x1(0), x2 = paths.x2(0);
        test::Stats ratio; // one ratio estimate per replicate group
        const std::size_t g = n / kReplicates;
        for (std::size_t r = 0; r < kReplicates; ++r) {
            double num = 0.0, den = 0.0;
            for (std::size_t i = r * g; i < (r + 1) * g; ++i) {
                double a = 0.0;
                for (std::size_t j = 0; j < pay.size(); ++j) a += tau[j] * pz[j * n + i];
                num += inv_n[i] * a * (x1[i] + x2[i]);
                den += inv_n[i] * a;
            }
            ratio.add(num / den);
        }
        const model::CheyetteSwaptionApprox ap(m, leg);
        std::printf("[ centre ] tenor %2.0f: MC E^A[x1 + x2] = %.2f +- %.2f bp, formula mu(T_e) = %.2f bp\n", tenor, 1e4 * ratio.mean(), 1e4 * ratio.se(), 1e4 * ap.centring_mu());
        EXPECT_NEAR(ap.centring_mu(), ratio.mean(), 4.0 * ratio.se() + 0.05 * std::abs(ap.centring_mu())) << "tenor " << tenor;
        EXPECT_LT(ap.centring_mu(), -1e-3); // the annuity-measure mean is clearly below zero at 10y (about -14 bp or lower)
    }
}
