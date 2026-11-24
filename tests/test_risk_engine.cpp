// Phase 5: the bump-and-revalue risk engine (acceptance 1, 2, 4, 5, 6, 7, 9 and the engine parts of 10).
#include "rvx/model/bachelier.hpp"
#include "rvx/risk/risk_engine.hpp"

#include "risk_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <string>

using namespace rvx;
using risk::Book;
using risk::BookEntry;
using risk::RiskEngine;
using risk::RiskOptions;
using risk::TradeRisk;

namespace {

constexpr double kBp = 1e-4;

// Engine options with everything off except what a test needs.
RiskOptions only(bool dv01_buckets, bool vega_buckets, bool sabr = false) {
    RiskOptions o;
    o.gamma = false;
    o.bucketed_dv01 = dv01_buckets;
    o.parallel_vega = vega_buckets;
    o.bucketed_vega = vega_buckets;
    o.sabr_params = sabr;
    o.dynamics_deltas = false;
    o.held_zeta = false;
    return o;
}

BookEntry entry(const std::string& id, risk::Trade t, double q, std::shared_ptr<const risk::BookPricer> p) { return {id, std::move(t), q, std::move(p)}; }

const auto kSabr = std::make_shared<risk::SabrEuropeanPricer>();
const auto kLgm = std::make_shared<risk::LgmBermudanPricer>();

double annuity_vega_per_bp(const trade::EuropeanSwaption& e) { // N A sqrt(T) phi(0) x 1 bp: dV/dsigma of an ATM European
    const auto lp = trade::leg_par_rate(test::fixture_state().curve(), e.leg);
    return e.notional * lp.annuity * std::sqrt(e.expiry) / std::sqrt(2.0 * std::numbers::pi) * kBp;
}

// The three-position book used for additivity, determinism and held-calibration tests (two LGM Bermudans, one SABR European; mixed signs).
const Book& mixed_book() {
    static const Book b = [] {
        const auto& c = test::fixture_state().curve();
        return Book{entry("E 5y10y payer ATM", test::european(c, 5.0, 10.0, 0.0, true), -2.0, kSabr),
                    entry("B 10nc2 payer ATM", test::bermudan_nc(c, 10.0, 2.0, 0.0, true), +1.5, kLgm),
                    entry("B 10nc5 receiver ATM-50", test::bermudan_nc(c, 10.0, 5.0, -0.005, false), +0.5, kLgm)};
    }();
    return b;
}

// Cells of the cube with a non-zero interpolation weight at (expiry, tenor): independent of the cube's own weights.
void axis_nodes(const std::vector<double>& x, double v, std::vector<std::size_t>& out) {
    if (v <= x.front()) out = {0};
    else if (v >= x.back()) out = {x.size() - 1};
    else {
        std::size_t hi = 0;
        while (x[hi] <= v) ++hi; // x[hi - 1] <= v < x[hi]
        out = {hi - 1};
        if (v != x[hi - 1]) out.push_back(hi);
    }
}

std::vector<bool> strip_stencil(const vol::SabrCube& cube, const trade::BermudanSwaption& b) {
    std::vector<bool> in(cube.expiries().size() * cube.tenors().size(), false);
    for (double t : b.exercise_times) {
        std::vector<std::size_t> is, js;
        axis_nodes(cube.expiries(), t, is);
        axis_nodes(cube.tenors(), b.end - t, js);
        for (auto i : is)
            for (auto j : js) in[i * cube.tenors().size() + j] = true;
    }
    return in;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 1: bucketed vega of an ATM European
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// At a grid node (5y x 10y), StickyAtm, rho and nu unchanged: V = N A sqrt(T/2 pi) sigma_ATM is linear in the cell's ATM vol, so the central difference is exact
// up to rounding (~1e-14 relative; 1e-8 asked for) and every other cell has weight 0, so its two bumped prices are bit-identical to the base price.
// Off a node (3y x 7y: expiry weight 1/3 on 5y, tenor weight 2/5 on 10y) the ATM vol of the query is the bilinear blend of the node ATM vols (the cube reproduces
// the ATM quote at every query), so each bucket is weight x the node-equivalent vega (1e-6 asked for; same rounding level).
TEST(RiskEngine, BucketedVegaOfAnAtmEuropeanSitsInItsCellOrOnTheBilinearWeights) {
    const auto& st = test::fixture_state();
    const RiskEngine eng(only(false, true));
    {
        const auto e = test::european(st.curve(), 5.0, 10.0, 0.0, true);
        const TradeRisk r = eng.risk(entry("e", e, 1.0, kSabr), st);
        const double expected = annuity_vega_per_bp(e);
        ASSERT_EQ(r.vega.size(), 24u);
        for (std::size_t i = 0; i < 6; ++i)
            for (std::size_t j = 0; j < 4; ++j) {
                const double v = r.vega[i * 4 + j];
                if (i == 3 && j == 3) EXPECT_NEAR(v, expected, 1e-8 * expected);
                else EXPECT_EQ(v, 0.0) << "cell " << i << "," << j;
            }
        EXPECT_NEAR(r.vega_parallel, expected, 1e-8 * expected);
    }
    {
        const auto e = test::european(st.curve(), 3.0, 7.0, 0.0, true);
        const TradeRisk r = eng.risk(entry("e", e, 1.0, kSabr), st);
        const double node_eq = annuity_vega_per_bp(e), wi = (3.0 - 2.0) / (5.0 - 2.0), wj = (7.0 - 5.0) / (10.0 - 5.0);
        // expiries {0.5, 1, 2, 5, 10, 20}: 2y = index 2, 5y = 3; tenors {1, 2, 5, 10}: 5y = 2, 10y = 3
        const double w[4] = {(1 - wi) * (1 - wj), (1 - wi) * wj, wi * (1 - wj), wi * wj};
        const std::size_t idx[4] = {2 * 4 + 2, 2 * 4 + 3, 3 * 4 + 2, 3 * 4 + 3};
        double sum = 0.0;
        for (std::size_t c = 0; c < 24; ++c) {
            double expect = 0.0;
            for (int k = 0; k < 4; ++k)
                if (idx[k] == c) expect = w[k] * node_eq;
            EXPECT_NEAR(r.vega[c], expect, 1e-6 * node_eq) << "cell " << c;
            sum += r.vega[c];
        }
        EXPECT_NEAR(sum, node_eq, 1e-6 * node_eq);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 2: rho / nu risk against an independent finite difference of the SABR formula
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// 5y x 5y node (indices 3, 2), payer 100 bp out of the money. The independent value re-solves alpha with sabr_atm_alpha to keep the cell's ATM vol and evaluates
// sabr_normal_vol at the strike, then Bachelier with the curve forward and annuity; the same central +-0.01 difference as the engine, so the two agree to rounding
// (asked: 1e-6). Rho and nu risk are visible (not a null test) and sit only in this cell (other cells have weight 0).
TEST(RiskEngine, RhoAndNuRiskMatchAnIndependentFiniteDifferenceOfTheSabrFormula) {
    const auto& st = test::fixture_state();
    const std::size_t ci = 3, cj = 2;
    const auto& cell = st.cube().cell(ci, cj);
    ASSERT_EQ(cell.expiry, 5.0);
    ASSERT_EQ(cell.tenor, 5.0);
    for (const bool payer : {true, false}) {
        const auto e = test::european(st.curve(), 5.0, 5.0, payer ? 0.01 : -0.01, payer);
        const TradeRisk r = RiskEngine(only(false, false, true)).risk(entry("e", e, 1.0, kSabr), st);
        const auto fa = vol::swap_forward_annuity(st.curve(), 5.0, 5.0);
        const double atm = st.cube().cell_atm_vol(ci, cj);
        const auto value = [&](double drho, double dnu) {
            vol::SabrParams p = cell.params;
            p.rho += drho;
            p.nu += dnu;
            p.alpha = vol::sabr_atm_alpha(fa.forward, 5.0, atm, p.beta, p.rho, p.nu, p.shift);
            return e.notional * model::bachelier_price(fa.forward, e.strike, 5.0, vol::sabr_normal_vol(fa.forward, e.strike, 5.0, p), fa.annuity, payer);
        };
        const double rho_fd = (value(+0.01, 0.0) - value(-0.01, 0.0)) / 2.0, nu_fd = (value(0.0, +0.01) - value(0.0, -0.01)) / 2.0;
        ASSERT_EQ(r.rho_risk.size(), 24u);
        EXPECT_NEAR(r.rho_risk[ci * 4 + cj], rho_fd, 1e-6 * std::abs(rho_fd));
        EXPECT_NEAR(r.nu_risk[ci * 4 + cj], nu_fd, 1e-6 * std::abs(nu_fd));
        EXPECT_GT(std::abs(rho_fd), 1e-5 * e.notional * 0.01);
        EXPECT_GT(std::abs(nu_fd), 1e-5 * e.notional * 0.01);
        for (std::size_t c = 0; c < 24; ++c)
            if (c != ci * 4 + cj) {
                EXPECT_EQ(r.rho_risk[c], 0.0);
                EXPECT_EQ(r.nu_risk[c], 0.0);
            }
        std::printf("[ risk ] %s 5y5y ATM%+d bp: rho risk %.2f (fd %.2f), nu risk %.2f (fd %.2f) per 0.01\n", payer ? "payer" : "receiver", payer ? 100 : -100,
                    r.rho_risk[ci * 4 + cj], rho_fd, r.nu_risk[ci * 4 + cj], nu_fd);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 4: an LGM European calibrated to itself has the risk of the SABR cube price
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// The LGM European is calibrated to the cube vol at its strike (zeta(expiry) by Brent to 1e-14 relative in price), so its price IS the cube price in every
// scenario; DV01 and vega then differ only by that solve tolerance divided by the bump (1e-14 x V / (2 h) ~ 1e-11 relative to DV01): 1e-6 asked for, applied
// per bucket relative to the largest bucket of the vector.
TEST(RiskEngine, LgmEuropeanHasTheSabrEuropeanDv01AndVega) {
    const auto& st = test::fixture_state();
    const auto lgm_eur = std::make_shared<risk::LgmBermudanPricer>();
    for (const auto& e : {test::european(st.curve(), 5.0, 10.0, 0.005, true), test::european(st.curve(), 3.0, 7.0, -0.003, false)}) {
        const RiskEngine eng(only(true, true));
        const TradeRisk a = eng.risk(entry("sabr", e, 1.0, kSabr), st), b = eng.risk(entry("lgm", e, 1.0, lgm_eur), st);
        const auto close = [](const std::vector<double>& x, const std::vector<double>& y) {
            double m = 0.0;
            for (double v : y) m = std::max(m, std::abs(v));
            ASSERT_EQ(x.size(), y.size());
            for (std::size_t k = 0; k < x.size(); ++k) EXPECT_NEAR(x[k], y[k], 1e-6 * m) << k;
        };
        EXPECT_NEAR(b.price, a.price, 1e-10 * a.price);
        EXPECT_NEAR(b.dv01_parallel, a.dv01_parallel, 1e-6 * std::abs(a.dv01_parallel));
        EXPECT_NEAR(b.vega_parallel, a.vega_parallel, 1e-6 * std::abs(a.vega_parallel));
        close(b.dv01, a.dv01);
        close(b.vega, a.vega);
        std::printf("[ risk ] %s: DV01 %.4f (lgm %.4f), vega %.4f (lgm %.4f)\n", risk::describe(risk::Trade(e)).c_str(), a.dv01_parallel, b.dv01_parallel, a.vega_parallel,
                    b.vega_parallel);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 5: additivity, and the book is the quantity-weighted sum
// ---------------------------------------------------------------------------------------------------------------------------------------------------

namespace {
const risk::RiskReport& mixed_report() {
    static const risk::RiskReport r = RiskEngine().risk(mixed_book(), test::fixture_state()); // all blocks, all threads
    return r;
}
} // namespace

// Sum of bucket DV01 minus parallel DV01. Both are central differences of smooth functions of the pillars, so even-order terms cancel and the difference is third
// order; the bound asked for is the (looser) second-order one of one-sided differences, 0.5 |gamma| h n_pillars with gamma the engine's parallel gamma per bp^2,
// h = 1 bp. For vega the same with the parallel vol gamma computed here from +-1 bp parallel ATM vol bumps and n_cells = 24; an ATM European has zero vol gamma,
// so a rounding floor (1e-8 of the parallel vega) is added.
TEST(RiskEngine, BucketsAddUpToTheParallelWithinTheSecondOrderBound) {
    const auto& rep = mixed_report();
    const auto& st = test::fixture_state();
    for (std::size_t k = 0; k < rep.trades.size(); ++k) {
        const TradeRisk& t = rep.trades[k];
        const auto& be = mixed_book()[k];
        const double dv01_bound = 0.5 * std::abs(t.gamma) * 1.0 * static_cast<double>(t.dv01.size());
        EXPECT_LE(std::abs(t.dv01_sum_minus_parallel), dv01_bound) << t.id;
        const double v0 = be.pricer->price(be.trade, st), vp = be.pricer->price(be.trade, st.bumped_all_atm_vol(+kBp)),
                     vm = be.pricer->price(be.trade, st.bumped_all_atm_vol(-kBp));
        const double vega_gamma = vp - 2.0 * v0 + vm; // per bp^2
        const double vega_bound = 0.5 * std::abs(vega_gamma) * 1.0 * 24.0 + 1e-8 * std::abs(t.vega_parallel);
        EXPECT_LE(std::abs(t.vega_sum_minus_parallel), vega_bound) << t.id;
        EXPECT_EQ(t.dv01_sum_minus_parallel, t.dv01_bucket_sum - t.dv01_parallel);
        std::printf("[ risk ] %-26s DV01 sum - parallel %+.4e (bound %.3e, DV01 %.2f, gamma %.3f); vega sum - parallel %+.4e (bound %.3e, vol gamma %.3e)\n", t.id.c_str(),
                    t.dv01_sum_minus_parallel, dv01_bound, t.dv01_parallel, t.gamma, t.vega_sum_minus_parallel, vega_bound, vega_gamma);
    }
}

TEST(RiskEngine, BookRiskIsTheQuantityWeightedSumOfTradeRisk) {
    const auto& rep = mixed_report();
    const auto& bk = rep.book;
    ASSERT_EQ(rep.trades.size(), 3u);
    // summation order = trade order, each term q x value; the scale of a sum is sum |q x value| so near-cancelling entries get a fair tolerance (1e-13: rounding)
    const auto check = [&](double got, double TradeRisk::*f, const char* what) {
        double s = 0.0, scale = 0.0;
        for (const auto& t : rep.trades) {
            s += t.quantity * (t.*f);
            scale += std::abs(t.quantity * (t.*f));
        }
        EXPECT_NEAR(got, s, 1e-13 * scale) << what;
    };
    check(bk.price, &TradeRisk::price, "price");
    check(bk.dv01_parallel, &TradeRisk::dv01_parallel, "dv01_parallel");
    check(bk.gamma, &TradeRisk::gamma, "gamma");
    check(bk.vega_parallel, &TradeRisk::vega_parallel, "vega_parallel");
    check(bk.dv01_bucket_sum, &TradeRisk::dv01_bucket_sum, "dv01_bucket_sum");
    check(bk.vega_bucket_sum, &TradeRisk::vega_bucket_sum, "vega_bucket_sum");
    check(bk.dv01_sum_minus_parallel, &TradeRisk::dv01_sum_minus_parallel, "dv01_sum_minus_parallel");
    check(bk.vega_sum_minus_parallel, &TradeRisk::vega_sum_minus_parallel, "vega_sum_minus_parallel");
    check(bk.rho_sum, &TradeRisk::rho_sum, "rho_sum");
    check(bk.nu_sum, &TradeRisk::nu_sum, "nu_sum");
    check(bk.dv01_parallel_held, &TradeRisk::dv01_parallel_held, "dv01_parallel_held");
    const auto vec = [&](const std::vector<double>& got, std::vector<double> TradeRisk::*f, const char* what) {
        ASSERT_EQ(got.size(), (rep.trades[0].*f).size()) << what;
        for (std::size_t k = 0; k < got.size(); ++k) {
            double s = 0.0, scale = 0.0;
            for (const auto& t : rep.trades) {
                s += t.quantity * (t.*f)[k];
                scale += std::abs(t.quantity * (t.*f)[k]);
            }
            EXPECT_NEAR(got[k], s, 1e-13 * scale) << what << " " << k;
        }
    };
    vec(bk.dv01, &TradeRisk::dv01, "dv01");
    vec(bk.vega, &TradeRisk::vega, "vega");
    vec(bk.rho_risk, &TradeRisk::rho_risk, "rho");
    vec(bk.nu_risk, &TradeRisk::nu_risk, "nu");
    vec(bk.dv01_held, &TradeRisk::dv01_held, "dv01_held");
    for (std::size_t d = 0; d < bk.dynamics_delta.size(); ++d) {
        double s = 0.0, scale = 0.0;
        for (const auto& t : rep.trades) {
            s += t.quantity * t.dynamics_delta[d].delta;
            scale += std::abs(t.quantity * t.dynamics_delta[d].delta);
        }
        EXPECT_NEAR(bk.dynamics_delta[d].delta, s, 1e-13 * scale) << d;
    }
    // the book's DV01 is the sum of its trades' DV01s: a repeated position doubles it exactly
    const Book twice = {mixed_book()[0], mixed_book()[0]};
    const auto r2 = RiskEngine(only(false, false)).risk(twice, test::fixture_state());
    EXPECT_NEAR(r2.book.dv01_parallel, 2.0 * r2.trades[0].quantity * r2.trades[0].dv01_parallel, 1e-14 * std::abs(r2.book.dv01_parallel));
}

// Held calibration: only the LGM Bermudans have one; their held DV01 differs from the recalibrated one (the calibration chain), the SABR European reports its own.
TEST(RiskEngine, HeldCalibrationDv01IsReportedForLgmBermudansOnly) {
    const auto& rep = mixed_report();
    EXPECT_FALSE(rep.trades[0].has_held);
    EXPECT_EQ(rep.trades[0].dv01_parallel_held, rep.trades[0].dv01_parallel);
    for (int k : {1, 2}) {
        const auto& t = rep.trades[static_cast<std::size_t>(k)];
        EXPECT_TRUE(t.has_held) << t.id;
        EXPECT_EQ(t.dv01_held.size(), t.dv01.size());
        EXPECT_GT(std::abs(t.dv01_parallel - t.dv01_parallel_held), 1e-3 * std::abs(t.dv01_parallel)) << t.id;
        // sum of held buckets ~ held parallel (same second-order structure)
        EXPECT_NEAR(t.dv01_bucket_sum_held, t.dv01_parallel_held, 1e-3 * std::abs(t.dv01_parallel_held)) << t.id;
        std::printf("[ risk ] %-26s DV01 recalibrated %.2f, zeta held %.2f\n", t.id.c_str(), t.dv01_parallel, t.dv01_parallel_held);
    }
    // the held-zeta pricer has no vega: zeta does not respond to the cube
    const auto held = kLgm->held_variant(test::fixture_state());
    ASSERT_TRUE(held != nullptr);
    const auto& b = std::get<trade::BermudanSwaption>(mixed_book()[1].trade);
    EXPECT_EQ(held->price(b, test::fixture_state().bumped_all_atm_vol(+kBp)), held->price(b, test::fixture_state()));
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 6: central differences are O(h^2)
// ---------------------------------------------------------------------------------------------------------------------------------------------------

// 10nc2 payer ATM on the LGM grid; the parallel DV01 with h = 8, 4, 2 bp and the parallel vega with h = 8, 4, 2 bp. For a central difference D(h) = D + c h^2 + O(h^4),
// (D(8) - D(4)) / (D(4) - D(2)) = 4 (1 + O(h^2)): measured 4.000 (DV01) and 4.025 (vega), asserted in [3.8, 4.2].
TEST(RiskEngine, HalvingTheBumpChangesDv01AndVegaByOrderHSquared) {
    const auto& st = test::fixture_state();
    const auto b = test::bermudan_nc(st.curve(), 10.0, 2.0, 0.0, true);
    double dv01[3], vega[3];
    const double hs[3] = {8.0, 4.0, 2.0};
    for (int k = 0; k < 3; ++k) {
        RiskOptions o = only(false, false);
        o.parallel_vega = true;
        o.bumps.curve = hs[k] * kBp;
        o.bumps.vol = hs[k] * kBp;
        const TradeRisk r = RiskEngine(o).risk(entry("b", b, 1.0, kLgm), st);
        dv01[k] = r.dv01_parallel;
        vega[k] = r.vega_parallel;
    }
    const double r_dv01 = (dv01[0] - dv01[1]) / (dv01[1] - dv01[2]), r_vega = (vega[0] - vega[1]) / (vega[1] - vega[2]);
    std::printf("[ risk ] 10nc2 payer: DV01(8, 4, 2 bp) = %.4f, %.4f, %.4f, ratio %.3f; vega = %.4f, %.4f, %.4f, ratio %.3f\n", dv01[0], dv01[1], dv01[2], r_dv01, vega[0],
                vega[1], vega[2], r_vega);
    EXPECT_GT(r_dv01, 3.8);
    EXPECT_LT(r_dv01, 4.2);
    EXPECT_GT(r_vega, 3.8);
    EXPECT_LT(r_vega, 4.2);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 7: LGM Bermudan vega lives on the co-terminal strip
// ---------------------------------------------------------------------------------------------------------------------------------------------------

TEST(RiskEngine, BermudanVegaLivesOnTheCoterminalStripStencil) {
    const auto& st = test::fixture_state();
    for (const auto& b : {test::bermudan_nc(st.curve(), 10.0, 2.0, 0.0, true), test::bermudan_nc(st.curve(), 20.0, 5.0, 0.0, false)}) {
        const TradeRisk r = RiskEngine(only(false, true)).risk(entry("b", b, 1.0, kLgm), st);
        const auto in = strip_stencil(st.cube(), b);
        double inside = 0.0, outside = 0.0;
        std::size_t n_in = 0;
        for (std::size_t c = 0; c < in.size(); ++c) {
            if (in[c]) {
                inside += r.vega[c];
                ++n_in;
                EXPECT_NE(r.vega[c], 0.0) << "cell " << c;
            } else {
                outside = std::max(outside, std::abs(r.vega[c]));
                EXPECT_LT(std::abs(r.vega[c]), 1e-10 * b.notional) << "cell " << c; // the bound asked for
            }
        }
        EXPECT_EQ(outside, 0.0); // exact: a cell with interpolation weight 0 leaves the calibrated model, hence the price, bit-identical
        EXPECT_LT(n_in, in.size());
        EXPECT_NEAR(inside, r.vega_parallel, 1e-3 * std::abs(r.vega_parallel));
        std::printf("[ risk ] %s: %zu of %zu cells in the stencil, vega inside %.2f, parallel %.2f, largest outside %.3e\n", risk::describe(risk::Trade(b)).c_str(), n_in, in.size(),
                    inside, r.vega_parallel, outside);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 9: bit-identical for any thread count
// ---------------------------------------------------------------------------------------------------------------------------------------------------

TEST(RiskEngine, ReportsAreBitIdenticalForOneThreadAndAllThreads) {
    const auto& st = test::fixture_state();
    RiskOptions one;
    one.parallel = false;
    RiskOptions three;
    three.n_threads = 3;
    const auto r1 = RiskEngine(one).risk(mixed_book(), st);
    const auto r3 = RiskEngine(three).risk(mixed_book(), st);
    const auto& rn = mixed_report(); // default options: all threads
    ASSERT_EQ(r1.trades.size(), rn.trades.size());
    for (std::size_t k = 0; k < r1.trades.size(); ++k) {
        EXPECT_TRUE(test::same_bits(r1.trades[k], rn.trades[k])) << r1.trades[k].id << " (1 thread vs all)";
        EXPECT_TRUE(test::same_bits(r3.trades[k], rn.trades[k])) << r1.trades[k].id << " (3 threads vs all)";
    }
    EXPECT_TRUE(test::same_bits(r1.book, rn.book));
    EXPECT_TRUE(test::same_bits(r3.book, rn.book));
    EXPECT_EQ(r1.strike_refit.n_cells, rn.strike_refit.n_cells);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Acceptance 10 (engine): validation, zero and negative quantities, outputs
// ---------------------------------------------------------------------------------------------------------------------------------------------------

TEST(RiskEngine, ValidationNamesTheInput) {
    const auto& st = test::fixture_state();
    for (int f = 0; f < 5; ++f)
        for (double bad : {0.0, -1e-4, std::nan("")}) {
            RiskOptions o;
            double* fields[] = {&o.bumps.curve, &o.bumps.gamma, &o.bumps.vol, &o.bumps.rho, &o.bumps.nu};
            *fields[f] = bad;
            EXPECT_THROW(RiskEngine{o}, std::invalid_argument) << "bump field " << f << " = " << bad;
        }
    RiskOptions neg;
    neg.n_threads = -1;
    EXPECT_THROW(RiskEngine{neg}, std::invalid_argument);

    const RiskEngine eng(only(false, false));
    const auto e = test::european(st.curve(), 5.0, 10.0, 0.0, true);
    const auto b = test::bermudan_nc(st.curve(), 10.0, 2.0, 0.0, true);
    EXPECT_THROW(static_cast<void>(eng.risk(Book{entry("null pricer", e, 1.0, nullptr)}, st)), std::invalid_argument);
    try { // a Bermudan cannot be priced from the cube alone; the message names the trade
        (void)eng.risk(Book{entry("the bermudan", b, 1.0, kSabr)}, st);
        FAIL() << "no throw";
    } catch (const std::invalid_argument& ex) {
        EXPECT_NE(std::string(ex.what()).find("the bermudan"), std::string::npos) << ex.what();
    }
    auto zero_notional = e;
    zero_notional.notional = 0.0;
    EXPECT_THROW(static_cast<void>(eng.risk(Book{entry("n0", zero_notional, 1.0, kSabr)}, st)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(eng.risk(Book{entry("q", e, std::nan(""), kSabr)}, st)), std::invalid_argument);
}

TEST(RiskEngine, ZeroAndNegativeQuantitiesAndTheEmptyBook) {
    const auto& st = test::fixture_state();
    const auto e1 = test::european(st.curve(), 5.0, 10.0, 0.0, true), e2 = test::european(st.curve(), 2.0, 5.0, 0.004, false);
    const RiskEngine eng(only(true, true, true));
    const auto solo = eng.risk(Book{entry("e2", e2, 1.0, kSabr)}, st);
    const auto with_zero = eng.risk(Book{entry("e1", e1, 0.0, kSabr), entry("e2", e2, 1.0, kSabr)}, st);
    EXPECT_EQ(with_zero.trades[0].quantity, 0.0);
    EXPECT_GT(std::abs(with_zero.trades[0].dv01_parallel), 0.0); // the zero position still has its own per-unit risk
    EXPECT_EQ(with_zero.book.price, solo.book.price);
    EXPECT_EQ(with_zero.book.dv01_parallel, solo.book.dv01_parallel);
    for (std::size_t k = 0; k < solo.book.vega.size(); ++k) EXPECT_EQ(with_zero.book.vega[k], solo.book.vega[k]);
    // a short position has the opposite risk
    const auto shortp = eng.risk(Book{entry("e2", e2, -1.0, kSabr)}, st);
    EXPECT_EQ(shortp.book.dv01_parallel, -solo.book.dv01_parallel);
    EXPECT_EQ(shortp.book.price, -solo.book.price);
    // an empty book is a valid, empty report
    const auto empty = eng.risk(Book{}, st);
    EXPECT_TRUE(empty.trades.empty());
    EXPECT_EQ(empty.book.price, 0.0);
    EXPECT_EQ(empty.book.expiries.size(), 6u);
}

TEST(RiskEngine, CsvOutputsHaveOneRowPerTradePillarAndCell) {
    const auto& rep = mixed_report();
    const auto dir = std::filesystem::temp_directory_path() / "rvx_risk_csv_test";
    std::filesystem::remove_all(dir);
    risk::write_risk_csvs(rep, dir.string());
    const auto lines = [&](const char* name) {
        std::ifstream f(dir / name);
        std::string l;
        std::size_t n = 0;
        while (std::getline(f, l)) ++n;
        return n;
    };
    const std::size_t n_rows = rep.trades.size() + 1; // trades and BOOK
    EXPECT_EQ(lines("risk_dv01.csv"), 2 + n_rows * 13); // a comment line (the DV01 convention) and the header
    EXPECT_EQ(lines("risk_vega.csv"), 1 + n_rows * 24);
    EXPECT_EQ(lines("risk_sabr.csv"), 1 + n_rows * 24);
    EXPECT_EQ(lines("risk_summary.csv"), 1 + n_rows);
    std::filesystem::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Cells at the edge of the SABR domain: one-sided rho / nu risk instead of an aborted run
// ---------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

// beta_half cells with cell (0,0) at rho = -0.995 and cell (1,1) at nu = 0.005 (alpha re-solved to keep the ATM vol): a central +-0.01 bump leaves the domain
// at (0,0) for rho (-1.005) and at (1,1) for nu (-0.005).
risk::MarketState edge_state() {
    auto cells = test::beta_half_cells(test::sample_curve());
    const auto edit = [&](std::size_t k, double rho, double nu) {
        auto& c = cells[k];
        const double atm = vol::sabr_normal_vol(c.forward, c.forward, c.expiry, c.params);
        c.params.rho = rho;
        c.params.nu = nu;
        c.params.alpha = vol::sabr_atm_alpha(c.forward, c.expiry, atm, c.params.beta, rho, nu, c.params.shift);
    };
    edit(0, -0.995, cells[0].params.nu);
    edit(4, cells[4].params.rho, 0.005);
    return risk::MarketState(test::sample_par(), cells, risk::SmileDynamics::StickyAtm);
}

} // namespace

TEST(RiskEngine, ExtremeSabrCellsGetOneSidedRhoAndNuRiskInsteadOfAbortingTheRun) {
    const risk::MarketState edge = edge_state(), ref = test::beta_half_state();
    const RiskOptions o = only(false, false, true);
    // 5y10y payer +50 bp touches only cell (1,2); 1y2y payer +50 bp sits on cell (0,0), the rho = -0.995 cell
    const auto e510 = test::european(edge.curve(), 5.0, 10.0, 0.005, true);
    const auto e12 = test::european(edge.curve(), 1.0, 2.0, 0.005, true);

    TradeRisk r;
    ASSERT_NO_THROW(r = RiskEngine(o).risk(entry("5y10y", e510, 1.0, kSabr), edge));
    const TradeRisk q = RiskEngine(o).risk(entry("5y10y", e510, 1.0, kSabr), ref);
    ASSERT_EQ(r.rho_risk.size(), 9u);
    ASSERT_EQ(r.rho_bump.size(), 9u);
    ASSERT_EQ(r.nu_bump.size(), 9u);
    EXPECT_EQ(r.rho_bump[0], risk::SabrBumpKind::Forward);
    EXPECT_EQ(r.nu_bump[4], risk::SabrBumpKind::Forward);
    for (std::size_t k = 0; k < 9; ++k) {
        if (k != 0) EXPECT_EQ(r.rho_bump[k], risk::SabrBumpKind::Central) << k;
        if (k != 4) EXPECT_EQ(r.nu_bump[k], risk::SabrBumpKind::Central) << k;
        EXPECT_TRUE(std::isfinite(r.rho_risk[k]) && std::isfinite(r.nu_risk[k])) << k;
        // cells the trade does not touch carry exactly 0; cell (1,2), unaffected by the edits, matches the unmodified cube
        if (k != 5) {
            EXPECT_EQ(r.rho_risk[k], 0.0) << k;
            EXPECT_EQ(r.nu_risk[k], 0.0) << k;
        }
    }
    EXPECT_NE(r.rho_risk[5], 0.0);
    EXPECT_NE(r.nu_risk[5], 0.0);
    EXPECT_EQ(r.rho_risk[5], q.rho_risk[5]);
    EXPECT_EQ(r.nu_risk[5], q.nu_risk[5]);
    EXPECT_EQ(r.rho_sum, q.rho_sum);
    for (const auto k : q.rho_bump) EXPECT_EQ(k, risk::SabrBumpKind::Central);

    // cell (0,0) really is differenced forward: (V(rho + h) - V(rho)) / h x 0.01, V from the independent pricer on the bumped state
    const TradeRisk r12 = RiskEngine(o).risk(entry("1y2y", e12, 1.0, kSabr), edge);
    ASSERT_EQ(r12.rho_bump[0], risk::SabrBumpKind::Forward);
    const double v0 = kSabr->price(e12, edge), vu = kSabr->price(e12, edge.bumped_rho(0, 0, +0.01));
    EXPECT_NE(vu, v0);
    EXPECT_NEAR(r12.rho_risk[0], (vu - v0) / 0.01 * 0.01, 1e-9 * std::abs(vu - v0));
    // nu of cell (1,1) forward, on a trade that sits on it (2y... the 5y x 5y cell is (1,1): expiry 5, tenor 5)
    const auto e55 = test::european(edge.curve(), 5.0, 5.0, 0.005, true);
    const TradeRisk r55 = RiskEngine(o).risk(entry("5y5y", e55, 1.0, kSabr), edge);
    ASSERT_EQ(r55.nu_bump[4], risk::SabrBumpKind::Forward);
    const double w0 = kSabr->price(e55, edge), wu = kSabr->price(e55, edge.bumped_nu(1, 1, +0.01));
    EXPECT_NEAR(r55.nu_risk[4], (wu - w0) / 0.01 * 0.01, 1e-9 * std::abs(wu - w0));

    // the CSV carries the kind
    const auto dir = std::filesystem::temp_directory_path() / "rvx_risk_edge_csv_test";
    std::filesystem::remove_all(dir);
    risk::RiskReport rep;
    rep.options = o;
    rep.trades.push_back(r);
    rep.book = r;
    risk::write_risk_csvs(rep, dir.string());
    std::ifstream f(dir / "risk_sabr.csv");
    std::string header, row;
    std::getline(f, header);
    EXPECT_NE(header.find("rho_bump,nu_bump"), std::string::npos);
    std::getline(f, row);
    EXPECT_NE(row.find("forward"), std::string::npos); // first cell (0,0): rho forward
    f.close();
    std::filesystem::remove_all(dir);
}

TEST(RiskEngine, ASabrCellWithNoFeasibleSideIsSkippedWithNaNAndFlagged) {
    const auto& st = test::beta_half_state();
    risk::RiskOptions o = only(false, false, true);
    o.bumps.rho = 2.5; // wider than the rho domain: no cell can be bumped to either side
    const auto e = test::european(st.curve(), 5.0, 10.0, 0.005, true);
    TradeRisk r;
    ASSERT_NO_THROW(r = RiskEngine(o).risk(entry("e", e, 1.0, kSabr), st));
    ASSERT_EQ(r.rho_bump.size(), 9u);
    for (std::size_t k = 0; k < 9; ++k) {
        EXPECT_EQ(r.rho_bump[k], risk::SabrBumpKind::Skipped);
        EXPECT_TRUE(std::isnan(r.rho_risk[k]));
        EXPECT_EQ(r.nu_bump[k], risk::SabrBumpKind::Central);
        EXPECT_TRUE(std::isfinite(r.nu_risk[k]));
    }
    EXPECT_EQ(r.rho_sum, 0.0); // skipped cells are left out of the sum
    EXPECT_STREQ(risk::to_string(risk::SabrBumpKind::Skipped), "skipped");
}
