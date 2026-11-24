// Phase 5: Cheyette risk by Longstaff-Schwartz with common random numbers and a frozen exercise rule (acceptance 8).
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/risk/pricer.hpp"
#include "rvx/risk/risk_engine.hpp"

#include "cheyette_test_support.hpp"
#include "risk_test_support.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>

using namespace rvx;

namespace {

constexpr double kBp = 1e-4;

risk::RiskOptions parallel_dv01_only() {
    risk::RiskOptions o;
    o.gamma = false;
    o.bucketed_dv01 = false;
    o.parallel_vega = false;
    o.bucketed_vega = false;
    o.sabr_params = false;
    o.dynamics_deltas = false;
    o.held_zeta = false;
    return o;
}

} // namespace

// 1-factor Gaussian Cheyette (b = 0, c = 0, kappa_1 = 0.03, lambda = 85 bp, parameters fixed: nothing is recalibrated) on a 10nc2 ATM payer. The model is Hull-White,
// whose Bermudan is the LGM grid with zeta(t) = sigma^2 (exp(2 kappa t) - 1) / (2 kappa) at the exercise dates; with zeta HELD on the bumped curve (LgmModel::hull_white
// on each bumped curve) the grid gives the DV01 of the same model without Monte Carlo. The Cheyette DV01 is a central +-1 bp difference of low prices that share the Sobol
// pricing paths (same digital shifts and Brownian-bridge dimensions: common random numbers) and the exercise rule frozen on the base scenario (2^17 regression paths).
//
// Tolerance on |DV01_cheyette - DV01_grid|: 4 s.e. of the DV01 (formed replicate by replicate, so the CRN cancellation is in it) + 1.5 % of the DV01 for the bias.
// The bias is multiplicative in the price (the same relative error in V(+1 bp) and V(-1 bp)), so it cancels to first order in the difference and survives only as
// that relative error times the DV01. Measured by step doubling against the grid (steps per year 4 / 12 / 48, pricing 2^15 and 2^18 paths, two seeds each; the
// regression set, 2^17 paths, is the same): Euler / numeraire-trapezoid bias of the PRICE +0.13 .. +0.15 % at 4 steps (2^18 paths, s.e. 0.03 - 0.05 %), +0.04 .. +0.07 % at
// 12, below 0.02 % at 48 (it falls like 1 / steps); of the DV01 nothing beyond the noise: with 2^18 paths |difference| <= 0.5 % at 4 steps (s.e. 1 - 2 %), <= 1.3 % at 12 and
// 48 steps. The frozen rule's suboptimality away from the base scenario is second order in the bump (1 bp) and invisible at this noise. The CRN s.e. of the DV01 is
// 2.6 - 4.6 % of its value over the six runs above with 2^15 pricing paths (seeds and step counts differ; 1 - 2 % with 2^18), 3.6 % for the seeds below, which is what the 5 %
// check relies on (deterministic seeds).
TEST(RiskCheyette, FrozenRuleParallelDv01MatchesTheHeldZetaLgmGridWithCrnNoiseControl) {
    const auto& st = test::fixture_state();
    const double kappa = 0.03, lambda = 0.0085;
    const auto bm = test::bermudan_nc(st.curve(), 10.0, 2.0, 0.0, true);

    model::CheyetteParams p = test::cheyette_params(0.0);
    p.kappa1 = kappa;
    p.c = 0.0;
    p.knots = {30.0};
    p.lambdas = {lambda};

    const auto grid_price = [&](const risk::MarketState& s) {
        return model::lgm_bermudan_price(model::LgmModel::hull_white(s.curve(), kappa, lambda, bm.exercise_times), bm).price;
    };
    const double g0 = grid_price(st), gp = grid_price(st.bumped_parallel(+kBp)), gm = grid_price(st.bumped_parallel(-kBp));
    const double grid_dv01 = (gp - gm) / 2.0;

    risk::CheyettePricerOptions co;
    co.fixed_params = p;
    co.basis = mc::LsmBasis::one_factor(); // one state variable: the swap rate
    co.steps_per_year = 4.0;
    const auto pricer = std::make_shared<risk::CheyetteBermudanPricer>(st, co);
    const auto t0 = std::chrono::steady_clock::now();
    const risk::TradeRisk r = risk::RiskEngine(parallel_dv01_only()).risk(risk::BookEntry{"10nc2", bm, 1.0, pricer}, st);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const double diff = r.dv01_parallel - grid_dv01;
    std::printf("[ risk-cheyette ] 10nc2 ATM payer, 1F Gaussian Cheyette (4 steps/y, rule 2^17, pricing 8 x 2^12 CRN): price %.1f (s.e. %.1f) vs grid %.1f (%+.3f%%); "
                "DV01 %.2f (s.e. %.2f = %.1f%%) vs held-zeta grid DV01 %.2f, difference %+.2f (%.2f s.e., %+.2f%% of DV01); %.2f s\n",
                r.price, r.price_se, g0, 100.0 * (r.price / g0 - 1.0), r.dv01_parallel, r.dv01_parallel_se, 100.0 * r.dv01_parallel_se / r.dv01_parallel, grid_dv01, diff,
                diff / r.dv01_parallel_se, 100.0 * diff / grid_dv01, secs);
    EXPECT_LT(r.dv01_parallel_se, 0.05 * std::abs(r.dv01_parallel)); // the noise control works
    EXPECT_NEAR(r.dv01_parallel, grid_dv01, 4.0 * r.dv01_parallel_se + 0.015 * std::abs(grid_dv01));
    // CRN against independent noise: the DV01's s.e. is far below what two independent prices of this s.e. would give, sqrt(se_+^2 + se_-^2) / 2 = price_se / sqrt(2)
    EXPECT_LT(r.dv01_parallel_se, 0.5 * r.price_se / std::sqrt(2.0));
    // the price itself: frozen rule (low-biased) + Euler + 4 s.e.; looser, only a sanity check of the pricer
    EXPECT_NEAR(r.price, g0, 4.0 * r.price_se + 3e-3 * g0);
}

// With a single pricing replicate there is no spread between replicates: every s.e. is NaN (not 0, which would claim a noise-free result); with two replicates the
// s.e. is finite and positive.
TEST(RiskCheyette, StandardErrorsAreNaNForASingleReplicateAndFiniteForTwo) {
    const auto& st = test::fixture_state();
    const auto bm = test::bermudan_nc(st.curve(), 10.0, 2.0, 0.0, true);
    model::CheyetteParams p = test::cheyette_params(0.0);
    p.kappa1 = 0.03;
    p.c = 0.0;
    p.knots = {30.0};
    p.lambdas = {0.0085};
    for (const std::size_t reps : {std::size_t{1}, std::size_t{2}}) {
        risk::CheyettePricerOptions co;
        co.fixed_params = p;
        co.basis = mc::LsmBasis::one_factor();
        co.steps_per_year = 4.0;
        co.n_regression = 1u << 13;
        co.n_pricing = 1u << 10;
        co.pricing_replicates = reps;
        const auto pricer = std::make_shared<risk::CheyetteBermudanPricer>(st, co);
        risk::RiskOptions o = parallel_dv01_only();
        o.gamma = true;
        o.parallel_vega = true;
        const risk::TradeRisk r = risk::RiskEngine(o).risk(risk::BookEntry{"10nc2", bm, 1.0, pricer}, st);
        if (reps == 1) {
            EXPECT_TRUE(std::isnan(r.dv01_parallel_se));
            EXPECT_TRUE(std::isnan(r.gamma_se));
            EXPECT_TRUE(std::isnan(r.vega_parallel_se));
            EXPECT_TRUE(std::isnan(r.price_se));
            EXPECT_TRUE(std::isfinite(r.dv01_parallel));
        } else {
            EXPECT_TRUE(std::isfinite(r.dv01_parallel_se) && r.dv01_parallel_se > 0.0);
            EXPECT_TRUE(std::isfinite(r.price_se) && r.price_se > 0.0);
        }
    }
}
