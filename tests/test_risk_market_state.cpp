// Phase 5: market state, scenarios and smile dynamics (acceptance 3, market-state parts of acceptance 10).
#include "rvx/model/bachelier.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/risk/pricer.hpp"

#include "risk_test_support.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <string>

using namespace rvx;
using risk::SmileDynamics;

#define EXPECT_INVALID(expr) EXPECT_THROW(static_cast<void>(expr), std::invalid_argument)

namespace {

constexpr double kBp = 1e-4;

// Curve built independently of MarketState: the sample par quotes + dy (all pillars), bootstrapped here.
curve::DiscountCurve bumped_curve(double dy) {
    auto par = test::sample_par();
    for (double& y : par.par_yields) y += dy;
    return curve::bootstrap_par_curve(par.tenors, par.par_yields, 2);
}

// Central difference per 1 bp of f(state bumped by -h / +h) with MarketState::bumped_parallel under `d`.
double state_delta(const risk::MarketState& base, SmileDynamics d, const trade::EuropeanSwaption& e, double h = kBp) {
    const risk::SabrEuropeanPricer pricer;
    const risk::MarketState b = base.with_dynamics(d);
    return (pricer.price(e, b.bumped_parallel(+h)) - pricer.price(e, b.bumped_parallel(-h))) / (2.0 * h) * kBp;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 3a: StickyAtm delta of an ATM European against an independent computation from bumped curves
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// The independent value: par quotes + dy -> own bootstrap -> forward and annuity of the leg -> alpha re-solved so that the ATM vol of the cell is kept
// (sabr_atm_alpha) -> sabr_normal_vol at the fixed strike -> Bachelier. Its derivative is then also written in closed form,
//   dV/dy = N [ dA/dy sigma sqrt(T) phi(0) + A Phi(0) dF/dy + A sqrt(T) phi(0) dsigma/dy ],  dsigma/dy = (d sigma(F, K; alpha(F)) / dF) dF/dy,
// with dF/dy, dA/dy from curves bumped by +-1e-6 and the vol slope from a +-1e-7 difference of sabr_normal_vol (all central, error <~ 1e-11 relative).
// The engine's delta is a central difference with 1 bp: its truncation error is h^2 V''' / 6 relative to V', about (1 bp / 100 bp)^2 / 6 ~ 2e-5 of the
// curvature scale of V in y, which is why the closed form is compared at 1e-5 relative, while the direct bumped-curve valuation (same central 1 bp
// difference) agrees to 1e-9.
TEST(RiskDynamics, StickyAtmDeltaOfAnAtmEuropeanMatchesIndependentCurveBumps) {
    const auto& base = test::fixture_state();
    const std::size_t ci = 3, cj = 3; // 5y x 10y cell
    const auto& cell = base.cube().cell(ci, cj);
    ASSERT_EQ(cell.expiry, 5.0);
    ASSERT_EQ(cell.tenor, 10.0);
    const auto e = test::european(base.curve(), 5.0, 10.0, 0.0, true, 1.0);
    const double T = e.expiry, K = e.strike, atm0 = base.cube().cell_atm_vol(ci, cj);
    ASSERT_NEAR(K, cell.forward, 1e-14);

    const auto value = [&](double dy) {
        const auto c = bumped_curve(dy);
        const auto fa = vol::swap_forward_annuity(c, 5.0, 10.0);
        vol::SabrParams p = cell.params;
        p.alpha = vol::sabr_atm_alpha(fa.forward, T, atm0, p.beta, p.rho, p.nu, p.shift);
        return model::bachelier_price(fa.forward, K, T, vol::sabr_normal_vol(fa.forward, K, T, p), fa.annuity, true);
    };
    const double direct = (value(+kBp) - value(-kBp)) / 2.0;
    const double engine = state_delta(base, SmileDynamics::StickyAtm, e);
    EXPECT_NEAR(engine, direct, 1e-9 * std::abs(direct));

    const double h = 1e-6;
    const auto fa_up = vol::swap_forward_annuity(bumped_curve(+h), 5.0, 10.0), fa_dn = vol::swap_forward_annuity(bumped_curve(-h), 5.0, 10.0);
    const auto fa0 = vol::swap_forward_annuity(base.curve(), 5.0, 10.0);
    const double dF = (fa_up.forward - fa_dn.forward) / (2.0 * h), dA = (fa_up.annuity - fa_dn.annuity) / (2.0 * h);
    const auto sigma_of_F = [&](double F) {
        vol::SabrParams p = cell.params;
        p.alpha = vol::sabr_atm_alpha(F, T, atm0, p.beta, p.rho, p.nu, p.shift);
        return vol::sabr_normal_vol(F, K, T, p);
    };
    const double dsig_dF = (sigma_of_F(fa0.forward + 1e-7) - sigma_of_F(fa0.forward - 1e-7)) / 2e-7;
    const double phi0 = 1.0 / std::sqrt(2.0 * std::numbers::pi);
    const double sigma = atm0, sqrtT = std::sqrt(T);
    const double closed = dA * sigma * sqrtT * phi0 + fa0.annuity * 0.5 * dF + fa0.annuity * sqrtT * phi0 * dsig_dF * dF;
    EXPECT_NEAR(engine, closed * kBp, 1e-5 * std::abs(closed * kBp));
    // the smile moving with the forward matters: a fixed-vol Bachelier delta (no dsigma term) is off by the skew term
    const double fixed_vol = (dA * sigma * sqrtT * phi0 + fa0.annuity * 0.5 * dF) * kBp;
    EXPECT_GT(std::abs(engine - fixed_vol), 1e-3 * std::abs(engine));
    std::printf("[ risk-dyn ] StickyAtm ATM 5y10y delta/bp: engine %.8f, direct bumped curves %.8f, closed form %.8f, fixed-vol Bachelier %.8f\n", engine, direct,
                closed * kBp, fixed_vol);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 3b: SabrBackbone - StickyAtm = vega x d sigma_ATM / dF along the backbone
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// Needs beta > 0 (for beta = 0 the ATM vol does not depend on F and the two dynamics coincide: tested at the end on the fixture). An ATM European at the node
// 5y x 5y of the synthetic beta = 0.5 cube. With g(F) = sigma(F, K = F_0; alpha_0) - sigma(F, K; alpha_s(F)) (alpha_s keeps the ATM vol), g(F_0) = 0 and
// g'(F_0) = d sigma_ATM(F; alpha_0) / dF, so the price difference of the two dynamics has the exact derivative N A sqrt(T) phi(0) g'(F_0) dF/dy. The engine
// difference is a central 1 bp difference of both: relative truncation error of the DIFFERENCE ~ (1 bp / F)^2 / 6 ~ 1e-6 (F = 4.5%), below the 1e-5 asked for.
TEST(RiskDynamics, SabrBackboneMinusStickyAtmIsVegaTimesBackboneSlope) {
    const auto base = test::beta_half_state();
    const std::size_t ci = 1, cj = 1; // 5y x 5y
    const auto& cell = base.cube().cell(ci, cj);
    ASSERT_EQ(cell.expiry, 5.0);
    ASSERT_EQ(cell.tenor, 5.0);
    const auto e = test::european(base.curve(), 5.0, 5.0, 0.0, true, 1.0);
    const double T = e.expiry;

    const double d_atm = state_delta(base, SmileDynamics::StickyAtm, e);
    const double d_back = state_delta(base, SmileDynamics::SabrBackbone, e);
    const auto diff_at = [&](double hb) {
        return state_delta(base, SmileDynamics::SabrBackbone, e, hb) - state_delta(base, SmileDynamics::StickyAtm, e, hb);
    };

    const double h = 1e-6;
    const auto fa_up = vol::swap_forward_annuity(bumped_curve(+h), 5.0, 5.0), fa_dn = vol::swap_forward_annuity(bumped_curve(-h), 5.0, 5.0);
    const auto fa0 = vol::swap_forward_annuity(base.curve(), 5.0, 5.0);
    const double dF = (fa_up.forward - fa_dn.forward) / (2.0 * h);
    const auto atm_of_F = [&](double F) { return vol::sabr_normal_vol(F, F, T, cell.params); }; // alpha_0 fixed
    const double dsig_dF = (atm_of_F(fa0.forward + 1e-7) - atm_of_F(fa0.forward - 1e-7)) / 2e-7;
    const double expected = fa0.annuity * std::sqrt(T) / std::sqrt(2.0 * std::numbers::pi) * dsig_dF * dF * kBp;
    // measured: the 1 bp difference is off by 1.3e-5 relative, 0.5 bp by 3e-6, 0.25 bp by 8e-7 (error ~ h^2): the identity holds to 1e-5 once h <= 0.5 bp, and the
    // engine's 1 bp central difference carries the O(h^2) truncation (asserted at 3e-5 and shown to fall by ~4 per halving)
    const double e1 = std::abs(diff_at(1.0 * kBp) - expected) / std::abs(expected), e05 = std::abs(diff_at(0.5 * kBp) - expected) / std::abs(expected),
                 e025 = std::abs(diff_at(0.25 * kBp) - expected) / std::abs(expected);
    std::printf("[ risk-dyn ] backbone identity relative error: h = 1 bp %.2e, 0.5 bp %.2e, 0.25 bp %.2e\n", e1, e05, e025);
    EXPECT_LT(e1, 3e-5);
    EXPECT_LT(e05, 1e-5);
    EXPECT_LT(e025, 1e-5);
    EXPECT_NEAR(e1 / e05, 4.0, 0.5);
    EXPECT_GT(std::abs(expected), 1e-4 * std::abs(d_atm)); // a visible effect, not a null test
    std::printf("[ risk-dyn ] beta 0.5, ATM 5y5y: delta StickyAtm %.8f, SabrBackbone %.8f, difference %.8e, vega x backbone slope %.8e (d sigma_ATM/dF %.4f)\n", d_atm,
                d_back, d_back - d_atm, expected, dsig_dF);

    // the backbone keeps alpha, StickyAtm keeps the ATM vol
    const auto bb = base.with_dynamics(SmileDynamics::SabrBackbone).bumped_parallel(+kBp);
    const auto sa = base.bumped_parallel(+kBp);
    for (std::size_t i = 0; i < base.cube().expiries().size(); ++i)
        for (std::size_t j = 0; j < base.cube().tenors().size(); ++j) {
            EXPECT_EQ(bb.cube().cell(i, j).params.alpha, base.cube().cell(i, j).params.alpha);
            EXPECT_NE(bb.cube().cell_atm_vol(i, j), base.cube().cell_atm_vol(i, j));
            EXPECT_NEAR(sa.cube().cell_atm_vol(i, j), base.cube().cell_atm_vol(i, j), 1e-14 * base.cube().cell_atm_vol(i, j));
            EXPECT_NE(sa.cube().cell(i, j).forward, base.cube().cell(i, j).forward);
        }

    // beta = 0: the ATM vol is independent of F, the two dynamics coincide (to the alpha round trip)
    const auto& fx = test::fixture_state();
    const auto ef = test::european(fx.curve(), 5.0, 10.0, 0.0, true, 1.0);
    const double a0 = state_delta(fx, SmileDynamics::StickyAtm, ef), b0 = state_delta(fx, SmileDynamics::SabrBackbone, ef);
    EXPECT_NEAR(a0, b0, 1e-10 * std::abs(a0));
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 3c: StickyStrike keeps the vol at the base absolute strikes
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// A +1 bp parallel bump under StickyStrike: the cube's vol at the OLD at-the-money strike F_old (and at F_old +- 100 bp) equals the base vol there up to the
// refit error of the SABR fit to the kept vols (reported: the refit sees the base smile evaluated around a forward that moved by 1 bp, which a SABR smile of the
// new forward reproduces up to a small second-order residual, ~0.007 bp). StickyAtm moves the vol at F_old by about skew x 1 bp (0.02 - 0.06 bp here).
TEST(RiskDynamics, StickyStrikeReproducesTheBaseVolAtTheOldStrikes) {
    for (int which = 0; which < 2; ++which) {
        const auto base = which == 0 ? test::fixture_state() : test::beta_half_state();
        const auto sk = base.with_dynamics(SmileDynamics::StickyStrike).bumped_parallel(+kBp);
        const auto sa = base.bumped_parallel(+kBp);
        const auto& rep = sk.rebase_report();
        ASSERT_EQ(rep.cells.size(), base.cube().expiries().size() * base.cube().tenors().size());
        EXPECT_EQ(rep.n_failed(), 0u);
        EXPECT_TRUE(rep.ok()) << "not converged: " << rep.n_not_converged();
        double worst_sk = 0.0, worst_sk_atm = 0.0, worst_sa = 0.0;
        for (std::size_t i = 0; i < base.cube().expiries().size(); ++i)
            for (std::size_t j = 0; j < base.cube().tenors().size(); ++j) {
                const double e = base.cube().expiries()[i], t = base.cube().tenors()[j];
                const double F0 = base.cube().forward(e, t);
                for (double off : {-100.0, 0.0, 100.0}) {
                    const double K = F0 + kBp * off;
                    const double v0 = base.cube().normal_vol(e, t, K);
                    const double d_sk = std::abs(sk.cube().normal_vol(e, t, K) - v0) / kBp;
                    worst_sk = std::max(worst_sk, d_sk);
                    if (off == 0.0) {
                        worst_sk_atm = std::max(worst_sk_atm, d_sk);
                        worst_sa = std::max(worst_sa, std::abs(sa.cube().normal_vol(e, t, K) - v0) / kBp);
                    }
                }
            }
        std::printf("[ risk-dyn ] %s cube, +1 bp: StickyStrike worst |vol change| at F_old %.5f bp, at F_old and F_old +- 100 bp %.5f bp (refit RMSE %.5f bp, "
                    "worst quote error %.5f bp); StickyAtm at F_old: %.5f bp\n",
                    which == 0 ? "fixture" : "beta 0.5", worst_sk_atm, worst_sk, rep.rmse_bp(), rep.max_abs_err_bp(), worst_sa);
        EXPECT_LT(worst_sk, 0.01);               // bp: of the order of the refit error
        EXPECT_LT(worst_sk_atm, 1e-3);           // bp at the old ATM strike itself (measured 1.3e-4: the SABR refit residual)
        EXPECT_LT(worst_sk_atm, 0.02 * worst_sa); // against the smile moving with the forward (a skew x 1 bp effect, measured 0.2 - 0.6 % of it)
        EXPECT_LT(rep.rmse_bp(), 0.01);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 10 (market state): validation and honest reporting
// ---------------------------------------------------------------------------------------------------------------------------------------------------

TEST(RiskMarketState, ValidationNamesTheInput) {
    const auto& s = test::fixture_state();
    EXPECT_INVALID(s.bumped_pillar(s.n_pillars(), kBp));
    EXPECT_INVALID(s.bumped_pillar(0, std::nan("")));
    EXPECT_INVALID(s.bumped_parallel(INFINITY));
    EXPECT_INVALID(s.bumped_atm_vol(99, 0, kBp));
    EXPECT_INVALID(s.bumped_atm_vol(0, 4, kBp));
    EXPECT_INVALID(s.bumped_rho(6, 0, 0.01));
    EXPECT_INVALID(s.bumped_nu(0, 99, 0.01));
    EXPECT_INVALID(s.bumped_atm_vol(0, 0, -1.0)); // ATM vol would go negative
    EXPECT_INVALID(s.bumped_rho(0, 0, 2.0));      // |rho| >= 1
    EXPECT_INVALID(s.bumped_parallel(-0.1));      // negative rates are rejected by the bootstrap
    try {
        static_cast<void>(s.bumped_pillar(99, kBp));
        FAIL() << "no throw";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("pillar index 99"), std::string::npos) << e.what();
    }
    try {
        static_cast<void>(s.bumped_atm_vol(7, 1, kBp));
        FAIL() << "no throw";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("unknown cell (7, 1)"), std::string::npos) << e.what();
    }
    // constructor: mismatched / empty par quotes
    auto par = test::sample_par();
    auto cells = test::calibrate_fixture(test::sample_curve());
    auto bad = par;
    bad.par_yields.pop_back();
    EXPECT_INVALID(risk::MarketState(bad, cells));
    EXPECT_INVALID(risk::MarketState(market::ParCurveQuotes{}, cells));
    // rebase options
    risk::RebaseOptions o;
    o.strike_offsets_bp = {};
    EXPECT_INVALID(risk::rebase_cube(s.cube(), s.curve(), SmileDynamics::StickyStrike, o));
    o.strike_offsets_bp = {0.0, -50.0, 50.0};
    EXPECT_INVALID(risk::rebase_cube(s.cube(), s.curve(), SmileDynamics::StickyStrike, o));
}

TEST(RiskMarketState, ZeroBumpAndBumpBookkeeping) {
    const auto& s = test::fixture_state();
    EXPECT_EQ(s.dynamics(), SmileDynamics::StickyAtm);
    EXPECT_EQ(s.n_pillars(), s.par().tenors.size());
    // the curve is the bootstrap of the par quotes
    const auto c = bumped_curve(0.0);
    for (double t : {0.5, 2.0, 7.3, 25.0}) EXPECT_NEAR(s.curve().df(t), c.df(t), 1e-15);
    // a pillar bump changes only that par quote; the base state is untouched
    ASSERT_EQ(s.par().tenors[8], 5.0);
    const auto b = s.bumped_pillar(8, kBp);
    EXPECT_EQ(b.par().par_yields[8], s.par().par_yields[8] + kBp);
    EXPECT_EQ(b.par().par_yields[7], s.par().par_yields[7]);
    EXPECT_LT(b.curve().df(5.0), s.curve().df(5.0)); // a higher 5y par yield lowers the 5y discount factor
    // a zero bump reproduces the cube's vols (every dynamics)
    for (auto d : {SmileDynamics::StickyAtm, SmileDynamics::SabrBackbone, SmileDynamics::StickyStrike}) {
        const auto z = s.with_dynamics(d).bumped_parallel(0.0);
        for (double K : {0.03, 0.045, 0.06}) EXPECT_NEAR(z.cube().normal_vol(5.0, 10.0, K), s.cube().normal_vol(5.0, 10.0, K), 1e-12);
    }
}

TEST(RiskMarketState, StickyStrikeRefitFailureIsReportedNotHidden) {
    const auto base = test::fixture_state().with_dynamics(SmileDynamics::StickyStrike);
    // (a) too few strikes for an AtmExact fit (one offset + the ATM anchor): every refit throws, the report says so, the cells fall back to StickyAtm
    risk::MarketStateOptions few;
    few.rebase.strike_offsets_bp = {0.0};
    const risk::MarketState one(test::sample_par(), test::calibrate_fixture(test::sample_curve()), SmileDynamics::StickyStrike, 1, few);
    const auto failed = one.bumped_parallel(kBp);
    EXPECT_EQ(failed.rebase_report().n_failed(), 24u);
    EXPECT_FALSE(failed.rebase_report().ok());
    EXPECT_FALSE(failed.rebase_report().cells.front().message.empty());
    const auto atm = test::fixture_state().bumped_parallel(kBp); // the cells fall back to their StickyAtm values
    for (double K : {0.04, 0.05}) EXPECT_NEAR(failed.cube().normal_vol(5.0, 10.0, K), atm.cube().normal_vol(5.0, 10.0, K), 1e-12);

    // (b) a refit that stops short is a status, not a failure
    risk::MarketStateOptions slow;
    slow.rebase.sabr.max_iter = 1;
    const risk::MarketState sl(test::sample_par(), test::calibrate_fixture(test::sample_curve()), SmileDynamics::StickyStrike, 1, slow);
    const auto& r2 = sl.bumped_parallel(kBp).rebase_report();
    EXPECT_EQ(r2.n_failed(), 0u);
    EXPECT_GT(r2.n_not_converged(), 0u);
    EXPECT_FALSE(r2.ok());

    // (c) the normal case is clean and reports a small refit error
    const auto& r3 = base.bumped_parallel(kBp).rebase_report();
    EXPECT_TRUE(r3.ok());
    EXPECT_LT(r3.rmse_bp(), 0.01);
    // the base state has no refit report
    EXPECT_TRUE(base.rebase_report().cells.empty());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Phase 7: the coupon frequency of the par quotes (the real SOFR curve is annual) is applied by every bootstrap of the market state, bumps included
// ---------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

constexpr double kProbeTimes[] = {0.3, 1.0, 2.5, 7.0, 10.0, 25.0};

// The sample pillars (1/12 .. 6m money market, 1, 2, 3, 5, 7, 10, 20, 30y) all lie on the annual coupon grid.
market::ParCurveQuotes annual_sample_par() {
    auto par = test::sample_par();
    par.coupon_freq = 1;
    return par;
}

// Independent of MarketState: par quotes + per-pillar bumps, bootstrapped here with the given frequency.
curve::DiscountCurve bootstrap_bumped(const market::ParCurveQuotes& par, int freq, double parallel = 0.0, std::size_t pillar = SIZE_MAX, double h = 0.0) {
    auto y = par.par_yields;
    if (parallel != 0.0)
        for (double& v : y) v += parallel;
    if (pillar != SIZE_MAX) y[pillar] += h;
    return curve::bootstrap_par_curve(par.tenors, y, freq);
}

void expect_same_curve(const curve::DiscountCurve& a, const curve::DiscountCurve& b) {
    for (const double t : kProbeTimes) EXPECT_TRUE(test::same_bits(a.df(t), b.df(t))) << "t = " << t << ": " << a.df(t) << " vs " << b.df(t);
}

} // namespace

TEST(RiskCouponFreq, DefaultStaysSemiAnnualAndBitIdentical) {
    const risk::MarketState s(test::sample_par(), test::beta_half_cells(test::sample_curve()));
    EXPECT_EQ(s.par().coupon_freq, 2);
    EXPECT_EQ(s.options().coupon_freq, 2);
    expect_same_curve(s.curve(), curve::bootstrap_par_curve(test::sample_par().tenors, test::sample_par().par_yields, 2));
    expect_same_curve(s.bumped_parallel(kBp).curve(), bumped_curve(kBp));
    expect_same_curve(s.bumped_pillar(5, -2 * kBp).curve(), bootstrap_bumped(test::sample_par(), 2, 0.0, 5, -2 * kBp));
}

TEST(RiskCouponFreq, AnnualQuotesAreBootstrappedAnnuallyInEveryScenario) {
    const auto par = annual_sample_par();
    const auto curve1 = curve::bootstrap_par_curve(par.tenors, par.par_yields, 1);
    const auto cells = test::beta_half_cells(curve1);
    for (const SmileDynamics d : {SmileDynamics::StickyAtm, SmileDynamics::SabrBackbone, SmileDynamics::StickyStrike}) {
        const risk::MarketState s(par, cells, d);
        const std::string tag = risk::to_string(d);
        EXPECT_EQ(s.par().coupon_freq, 1) << tag;
        EXPECT_EQ(s.options().coupon_freq, 1) << tag;
        expect_same_curve(s.curve(), curve1);
        // the frequency matters: the semi-annual bootstrap of the same quotes is a different curve (ln DF at 10y differs by more than 1e-6)
        const auto curve2 = curve::bootstrap_par_curve(par.tenors, par.par_yields, 2);
        EXPECT_GT(std::abs(std::log(curve1.df(10.0) / curve2.df(10.0))), 1e-6) << tag;

        // bumped scenarios: the bumped par quotes are bootstrapped with the same frequency (bit-identical to the independent bootstrap)
        const risk::MarketState up = s.bumped_parallel(kBp);
        expect_same_curve(up.curve(), bootstrap_bumped(par, 1, kBp));
        EXPECT_GT(std::abs(std::log(up.curve().df(10.0) / bootstrap_bumped(par, 2, kBp).df(10.0))), 1e-6) << tag;
        EXPECT_EQ(up.par().coupon_freq, 1) << tag;
        const risk::MarketState pil = s.bumped_pillar(7, -2 * kBp);
        expect_same_curve(pil.curve(), bootstrap_bumped(par, 1, 0.0, 7, -2 * kBp));
        // the cube was rebased on the new annual curve: every cell carries the forward of that curve
        for (std::size_t i = 0; i < up.cube().expiries().size(); ++i)
            for (std::size_t j = 0; j < up.cube().tenors().size(); ++j) {
                const auto& c = up.cube().cell(i, j);
                EXPECT_NEAR(c.forward, vol::swap_forward_annuity(up.curve(), c.expiry, c.tenor).forward, 1e-14) << tag << " cell " << i << "," << j;
            }
        // scenarios of scenarios keep the frequency; vol scenarios leave the curve alone
        expect_same_curve(up.bumped_pillar(3, kBp).curve(), [&] {
            auto p = par;
            for (double& y : p.par_yields) y += kBp;
            return bootstrap_bumped(p, 1, 0.0, 3, kBp);
        }());
        expect_same_curve(s.bumped_atm_vol(1, 1, kBp).curve(), curve1);
        expect_same_curve(s.with_dynamics(SmileDynamics::StickyAtm).bumped_all_nu(0.01).curve(), curve1);
    }
}

TEST(RiskCouponFreq, OptionsFieldStillWorksAndContradictionsThrow) {
    const auto par1 = annual_sample_par();
    const auto curve1 = curve::bootstrap_par_curve(par1.tenors, par1.par_yields, 1);
    const auto cells = test::beta_half_cells(curve1);
    // the older way (the binding's): default quotes + MarketStateOptions::coupon_freq = 1 gives the same annual market
    market::ParCurveQuotes plain = test::sample_par();
    ASSERT_EQ(plain.coupon_freq, 2);
    risk::MarketStateOptions o1;
    o1.coupon_freq = 1;
    const risk::MarketState via_options(plain, cells, SmileDynamics::StickyAtm, 1, o1);
    EXPECT_EQ(via_options.par().coupon_freq, 1);
    expect_same_curve(via_options.curve(), curve1);
    expect_same_curve(via_options.bumped_parallel(kBp).curve(), bootstrap_bumped(par1, 1, kBp));
    // both set to the same value is fine
    const risk::MarketState both(par1, cells, SmileDynamics::StickyAtm, 1, o1);
    expect_same_curve(both.curve(), curve1);
    // two different non-default frequencies are a contradiction; the message names both knobs
    risk::MarketStateOptions o4;
    o4.coupon_freq = 4;
    try {
        const risk::MarketState bad(par1, cells, SmileDynamics::StickyAtm, 1, o4);
        ADD_FAILURE() << "no throw";
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("par.coupon_freq"), std::string::npos) << msg;
        EXPECT_NE(msg.find("options.coupon_freq"), std::string::npos) << msg;
    }
    // an unusable frequency is rejected by the bootstrap
    auto zero = plain;
    zero.coupon_freq = 0;
    EXPECT_INVALID(risk::MarketState(zero, cells));
}
