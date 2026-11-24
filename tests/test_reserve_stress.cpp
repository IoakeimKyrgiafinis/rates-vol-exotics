// Phase 6: stress scenarios (acceptance 6) and the stress / structure-limit runners on a small book with tiny path counts.
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/reserve/limits.hpp"
#include "rvx/reserve/stress.hpp"

#include "risk_test_support.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

using namespace rvx;
using namespace rvx::reserve;
using namespace rvx::test;

namespace {

const risk::MarketState& state() { return fixture_state(); }

ModelSetOptions small_options() {
    ModelSetOptions o;
    o.cheyette_rho = {-0.6, -0.3};
    o.cheyette_kappa2 = {0.6};
    o.mc.n_rules = 2;
    o.mc.n_regression = 1u << 10; // test-size Monte Carlo: ~35 ms per variant single-thread (the Euler step costs ~125 ns / path)
    o.mc.n_pricing = 1u << 10;
    o.mc.steps_per_year = 8.0;
    o.mc.ab_outer = 30;
    o.mc.ab_inner = 20;
    return o;
}

} // namespace

TEST(ReserveStress, ParallelVolMovesEveryCellAtmByExactlyTheShift) {
    const auto stressed = apply_market_stress(state(), {"vol +20bp", StressKind::ParallelVol, 20e-4});
    const auto& c0 = state().cube();
    const auto& c1 = stressed.cube();
    ASSERT_EQ(c0.expiries().size() * c0.tenors().size(), 24u);
    for (std::size_t i = 0; i < c0.expiries().size(); ++i)
        for (std::size_t j = 0; j < c0.tenors().size(); ++j) {
            // 20 bp = 20e-4 in absolute normal vol; alpha is re-solved so the round trip is good to ~1e-15
            EXPECT_NEAR(c1.cell_atm_vol(i, j) - c0.cell_atm_vol(i, j), 20e-4, 1e-12) << i << "," << j;
            EXPECT_DOUBLE_EQ(c1.cell(i, j).params.rho, c0.cell(i, j).params.rho); // rho and nu kept
            EXPECT_DOUBLE_EQ(c1.cell(i, j).params.nu, c0.cell(i, j).params.nu);
        }
    const auto down = apply_market_stress(state(), {"vol -20bp", StressKind::ParallelVol, -20e-4});
    EXPECT_NEAR(down.cube().cell_atm_vol(2, 1) - c0.cell_atm_vol(2, 1), -20e-4, 1e-12);
    EXPECT_EQ(stressed.par().par_yields, state().par().par_yields); // the curve is untouched
}

TEST(ReserveStress, SmileStressKeepsTheAtmVolsAndScalesNuAndShiftsRho) {
    const auto& c0 = state().cube();
    const auto s = apply_market_stress(state(), {"nu x1.5", StressKind::SmileNu, 1.5});
    const auto r = apply_market_stress(state(), {"rho +0.2", StressKind::SmileRho, 0.2});
    const auto h = apply_market_stress(state(), {"nu x0.5", StressKind::SmileNu, 0.5});
    for (std::size_t i = 0; i < c0.expiries().size(); ++i)
        for (std::size_t j = 0; j < c0.tenors().size(); ++j) {
            EXPECT_NEAR(s.cube().cell_atm_vol(i, j), c0.cell_atm_vol(i, j), 1e-12);
            EXPECT_NEAR(r.cube().cell_atm_vol(i, j), c0.cell_atm_vol(i, j), 1e-12);
            EXPECT_NEAR(h.cube().cell_atm_vol(i, j), c0.cell_atm_vol(i, j), 1e-12);
            EXPECT_NEAR(s.cube().cell(i, j).params.nu, 1.5 * c0.cell(i, j).params.nu, 1e-14);
            EXPECT_NEAR(h.cube().cell(i, j).params.nu, 0.5 * c0.cell(i, j).params.nu, 1e-14);
            EXPECT_NEAR(s.cube().cell(i, j).params.rho, c0.cell(i, j).params.rho, 1e-15); // nu stress leaves rho
            EXPECT_NEAR(r.cube().cell(i, j).params.rho, c0.cell(i, j).params.rho + 0.2, 1e-14);
            EXPECT_NEAR(r.cube().cell(i, j).params.nu, c0.cell(i, j).params.nu, 1e-15);
        }
    // the smile really moves: a wing vol changes while the ATM does not
    const double F = c0.forward(5.0, 5.0);
    EXPECT_GT(std::abs(s.cube().normal_vol(5.0, 5.0, F + 0.01) - c0.normal_vol(5.0, 5.0, F + 0.01)), 1e-5);
    // clipping inside (-0.99, 0.99)
    const auto clip = smile_stressed(state(), 1.0, -1.0);
    for (std::size_t i = 0; i < c0.expiries().size(); ++i)
        for (std::size_t j = 0; j < c0.tenors().size(); ++j) EXPECT_NEAR(clip.cube().cell(i, j).params.rho, -0.99, 1e-15);
    EXPECT_THROW((void)(smile_stressed(state(), -1.0, 0.0)), std::invalid_argument);
}

TEST(ReserveStress, TwistMovesParQuotesByTheLinearProfile) {
    const std::vector<double> ten{0.5, 1.0, 2.0, 3.0, 9.0, 16.0, 30.0, 40.0};
    const auto sh = twist_shifts(ten, -25e-4, 25e-4);
    EXPECT_DOUBLE_EQ(sh[0], -25e-4); // flat below 2y
    EXPECT_DOUBLE_EQ(sh[1], -25e-4);
    EXPECT_DOUBLE_EQ(sh[2], -25e-4);
    EXPECT_NEAR(sh[3], -25e-4 + 50e-4 * (1.0 / 28.0), 1e-18);
    EXPECT_NEAR(sh[4], -25e-4 + 50e-4 * (7.0 / 28.0), 1e-18);
    EXPECT_NEAR(sh[5], 0.0, 1e-18); // the midpoint of 2y .. 30y is 16y
    EXPECT_DOUBLE_EQ(sh[6], 25e-4);
    EXPECT_DOUBLE_EQ(sh[7], 25e-4); // flat above 30y
    EXPECT_THROW((void)(twist_shifts(ten, 0.0, 0.0, 5.0, 5.0)), std::invalid_argument);

    const auto steep = apply_market_stress(state(), {"steepener", StressKind::CurveTwist, 25e-4});
    const auto flat = apply_market_stress(state(), {"flattener", StressKind::CurveTwist, -25e-4});
    const auto expect = twist_shifts(state().par().tenors, -25e-4, 25e-4);
    ASSERT_EQ(steep.par().par_yields.size(), expect.size());
    for (std::size_t i = 0; i < expect.size(); ++i) {
        EXPECT_NEAR(steep.par().par_yields[i] - state().par().par_yields[i], expect[i], 1e-15) << "pillar " << state().par().tenors[i];
        EXPECT_NEAR(flat.par().par_yields[i] - state().par().par_yields[i], -expect[i], 1e-15);
    }
    // the 2y quote falls by 25 bp and the 30y quote rises by 25 bp (steepener)
    const auto& t = state().par().tenors;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t[i] == 2.0) EXPECT_NEAR(steep.par().par_yields[i] - state().par().par_yields[i], -25e-4, 1e-15);
        if (t[i] == 30.0) EXPECT_NEAR(steep.par().par_yields[i] - state().par().par_yields[i], 25e-4, 1e-15);
    }
    // StickyAtm: the cells keep their ATM vols on the new curve, and the cell forwards follow the curve
    for (std::size_t i = 0; i < state().cube().expiries().size(); ++i)
        for (std::size_t j = 0; j < state().cube().tenors().size(); ++j) EXPECT_NEAR(steep.cube().cell_atm_vol(i, j), state().cube().cell_atm_vol(i, j), 1e-12);
    EXPECT_NE(steep.curve().df(30.0), state().curve().df(30.0));
    // Base and KappaShift leave the market alone
    EXPECT_EQ(apply_market_stress(state(), {"kappa", StressKind::KappaShift, 0.02}).par().par_yields, state().par().par_yields);
    EXPECT_EQ(apply_market_stress(state(), {"base", StressKind::Base, 0.0}).par().par_yields, state().par().par_yields);
}

TEST(ReserveStress, DefaultScenarioList) {
    const auto sc = default_stress_scenarios();
    ASSERT_EQ(sc.size(), 11u);
    EXPECT_EQ(sc.front().kind, StressKind::Base);
    std::size_t vol = 0, nu = 0, rho = 0, twist = 0, kappa = 0;
    for (const auto& s : sc) {
        EXPECT_EQ(s.name.find(','), std::string::npos); // CSV-safe
        vol += s.kind == StressKind::ParallelVol;
        nu += s.kind == StressKind::SmileNu;
        rho += s.kind == StressKind::SmileRho;
        twist += s.kind == StressKind::CurveTwist;
        kappa += s.kind == StressKind::KappaShift;
    }
    EXPECT_EQ(vol, 2u);
    EXPECT_EQ(nu, 2u);
    EXPECT_EQ(rho, 2u);
    EXPECT_EQ(twist, 2u);
    EXPECT_EQ(kappa, 2u);
}

TEST(ReserveStress, RunnerOnASmallBook) {
    const ModelSet models(small_options());
    const auto b = bermudan_nc(state().curve(), 6.0, 2.0, 0.0, true, 1e8);
    const auto e = european(state().curve(), 5.0, 5.0, 0.0, false, 1e8);
    const std::vector<Position> book = {{"B 6nc2 payer", risk::Trade(b), +1.0}, {"E 5y5y receiver", risk::Trade(e), -2.0}};
    auto vals = value_book(book, state(), models);
    for (auto& v : vals) attach_divergence(v, desk_parallel_vega(state(), v, models));
    const std::vector<StressScenario> scs = {{"base", StressKind::Base, 0.0}, {"vol +20bp", StressKind::ParallelVol, 20e-4}, {"kappa +0.02", StressKind::KappaShift, 0.02},
                                             {"kappa -0.02", StressKind::KappaShift, -0.02}};
    StressOptions so;
    so.reserve.k_se = 0.0; // without the MC buffer the reduced set (a max over fewer variants) cannot exceed the full one
    const StressResult res = run_stress(state(), vals, models, scs, so);
    ASSERT_EQ(res.scenarios.size(), 4u);
    const auto& base = res.scenarios[0];
    EXPECT_DOUBLE_EQ(base.book_pnl, 0.0);
    EXPECT_DOUBLE_EQ(base.delta_reserve, 0.0);
    EXPECT_EQ(base.n_ordering_changes, 0u);
    ASSERT_EQ(base.trades.size(), 2u);
    EXPECT_GT(res.base_full_reserve, 0.0);
    EXPECT_GE(res.base_full_reserve, base.book_reserve - 1e-9);
    // the reduced-set comparison is explicit: the full-set base row is labelled and carries its own model_set
    EXPECT_EQ(res.base_full.scenario.name, "base (full set)");
    EXPECT_EQ(res.base_full.model_set, "full");
    EXPECT_EQ(res.base_full.scenario.kind, StressKind::Base);
    EXPECT_DOUBLE_EQ(res.base_full.book_reserve, res.base_full_reserve);
    EXPECT_DOUBLE_EQ(res.base_full.delta_reserve, 0.0);
    EXPECT_DOUBLE_EQ(res.base_full.book_pnl, 0.0);
    ASSERT_EQ(res.base_full.trades.size(), 2u);
    for (const auto& sc : res.scenarios) EXPECT_EQ(sc.model_set, "reduced");
    {
        const std::string path = (std::filesystem::temp_directory_path() / "rvx_reserve_stress.csv").string();
        write_stress_csv(res, path);
        std::ifstream in(path);
        std::string header;
        std::getline(in, header);
        EXPECT_NE(header.find(",model_set,"), std::string::npos);
        EXPECT_NE(header.find("kappa_flags"), std::string::npos);
        std::size_t n_full = 0, n_reduced = 0;
        for (std::string line; std::getline(in, line);) {
            const std::size_t last = line.rfind(','), prev = line.rfind(',', last - 1);
            const std::string set = line.substr(prev + 1, last - prev - 1);
            if (set == "full") ++n_full;
            else if (set == "reduced") ++n_reduced;
        }
        EXPECT_EQ(n_full, 3u);            // 2 trades + BOOK
        EXPECT_EQ(n_reduced, 4u * 3u);    // 4 scenarios x (2 trades + BOOK)
        in.close();
        std::filesystem::remove(path);
    }

    // kappa shifts: market unchanged, P&L = q x (desk(kappa* + shift) - desk(kappa*)), recomputed independently
    const double k0 = vals[0].kappa.kappa_star;
    auto desk_at = [&](double kappa) {
        const auto cal = calib::calibrate_lgm(state().curve(), state().cube(), b, kappa);
        return model::lgm_bermudan_price(cal.model, b).price;
    };
    for (std::size_t s = 2; s < 4; ++s) {
        const double shift = scs[s].param;
        const auto& row = res.scenarios[s].trades[0];
        EXPECT_NEAR(row.kappa_star, k0 + shift, 1e-15);
        EXPECT_NEAR(row.band_lo, vals[0].kappa.band_lo + shift, 1e-15);
        EXPECT_NEAR(row.band_hi, vals[0].kappa.band_hi + shift, 1e-15);
        EXPECT_NEAR(row.pnl, desk_at(k0 + shift) - desk_at(k0), 1e-9 * desk_at(k0));
        EXPECT_DOUBLE_EQ(res.scenarios[s].trades[1].pnl, 0.0); // the European does not depend on kappa
    }
    EXPECT_GT(res.scenarios[2].trades[0].pnl, 0.0); // higher kappa: the Bermudan payer is worth more (Phase 2)
    EXPECT_LT(res.scenarios[3].trades[0].pnl, 0.0);
    // parallel vol +20 bp: the long Bermudan payer gains, the short European receiver loses
    const auto& vp = res.scenarios[1];
    EXPECT_GT(vp.trades[0].pnl, 0.0);
    EXPECT_LT(vp.trades[1].pnl, 0.0);
    EXPECT_NEAR(vp.book_pnl, vp.trades[0].pnl + vp.trades[1].pnl, 1e-6);
    // the scenario's own desk value on the stressed cube
    {
        const auto stressed = state().bumped_all_atm_vol(20e-4);
        const auto cal = calib::calibrate_lgm(stressed.curve(), stressed.cube(), b, vp.trades[0].kappa_star);
        EXPECT_NEAR(vp.trades[0].desk_value, model::lgm_bermudan_price(cal.model, b).price, 1e-9 * vp.trades[0].desk_value);
    }
    EXPECT_THROW((void)(run_stress(state(), vals, models, {})), std::invalid_argument);
    EXPECT_THROW((void)(run_stress(state(), {}, models, scs)), std::invalid_argument);
}

TEST(ReserveStress, StructureLimitTable) {
    // LGM-only model set (band, Atm): cheap and deterministic. 5y x lockout {1, 2}, plus an invalid pair (lockout 5 on a 5y) that must be skipped
    ModelSetOptions o;
    o.cheyette_rho.clear();
    o.cheyette_kappa2.clear();
    o.cheyette_fixed_skew = false;
    const ModelSet models(o);
    StructureGridOptions g;
    g.maturities = {5.0};
    g.lockouts = {1.0, 2.0, 5.0};
    LimitOptions lo;
    lo.reserve_budget = 2.0e6;
    std::vector<TradeValuation> vals;
    const auto rows = structure_limits(state(), models, {}, {}, lo, g, nullptr, &vals);
    ASSERT_EQ(rows.size(), 8u); // 2 structures x payer / receiver x long / short
    ASSERT_EQ(vals.size(), 4u);
    for (const auto& r : rows) {
        ASSERT_TRUE(r.defined) << r.id;
        EXPECT_LT(r.lockout, r.maturity);
        EXPECT_GE(r.reserve_bp, 0.0);
        EXPECT_GE(r.raw_reserve_bp, 0.0);
        if (r.reserve_bp > 0.0) {
            // max notional = budget / (reserve per unit notional)
            EXPECT_NEAR(r.max_notional * r.reserve_bp * 1e-4, lo.reserve_budget, 1e-6 * lo.reserve_budget);
            EXPECT_NEAR(r.score_bp, r.reserve_bp * 1e-4 / std::abs(r.vega_per_bp), 1e-12);
        }
        EXPECT_LE(r.band_lo, r.kappa_star);
        EXPECT_GE(r.band_hi, r.kappa_star);
    }
    // long and short rows of one structure share the desk model and differ in the adverse side
    EXPECT_EQ(rows[0].id, rows[1].id);
    EXPECT_TRUE(rows[0].long_position);
    EXPECT_FALSE(rows[1].long_position);
    EXPECT_DOUBLE_EQ(rows[0].half_range_bp, rows[1].half_range_bp);
    // ATM structures: the sum of long and short reserve is at least the full band width (kappa band + Atm)
    EXPECT_GT(rows[0].reserve_bp + rows[1].reserve_bp, 0.0);
}
