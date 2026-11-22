#include "rvx/vol/sabr_cube.hpp"
#include "rvx/vol/sabr.hpp"
#include "sabr_test_support.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace rvx;
using namespace rvx::vol;

namespace {

double rel(double a, double b) { return std::abs(a - b) / std::abs(b); }

struct Fixture {
    curve::DiscountCurve curve = test::sample_curve();
    std::vector<SabrCubeCell> cells = test::calibrate_fixture(curve);
    SabrCube cube{curve, cells};
};

} // namespace

TEST(SabrCube, SwapForwardAndAnnuityMatchManualSums) {
    const auto curve = test::sample_curve();
    // annual fixed leg 2y x 5y: payments at 3..7, accrual 1
    const auto fa = swap_forward_annuity(curve, 2.0, 5.0);
    double ann = 0.0;
    for (int k = 3; k <= 7; ++k) ann += curve.df(k);
    EXPECT_NEAR(fa.annuity, ann, 1e-14);
    EXPECT_NEAR(fa.forward, (curve.df(2.0) - curve.df(7.0)) / ann, 1e-15);
    // tenor 2.5 with an annual leg: payments at expiry + 1, +2 (accrual 1) and a final stub of 0.5 at expiry + 2.5
    const auto st = swap_forward_annuity(curve, 1.0, 2.5);
    EXPECT_NEAR(st.annuity, curve.df(2.0) + curve.df(3.0) + 0.5 * curve.df(3.5), 1e-14);
    // semi-annual leg, tenor 1: payments at +0.5, +1 with accrual 0.5
    const auto sa = swap_forward_annuity(curve, 3.0, 1.0, 2);
    EXPECT_NEAR(sa.annuity, 0.5 * (curve.df(3.5) + curve.df(4.0)), 1e-14);
    EXPECT_THROW((void)swap_forward_annuity(curve, -1.0, 5.0), std::invalid_argument);
    EXPECT_THROW((void)swap_forward_annuity(curve, 1.0, 0.0), std::invalid_argument);
    EXPECT_THROW((void)swap_forward_annuity(curve, 1.0, 5.0, 0), std::invalid_argument);
}

TEST(SabrCube, ReproducesEveryCalibratedCellAtTheNodes) {
    Fixture fx;
    ASSERT_EQ(fx.cube.expiries().size(), 6u);
    ASSERT_EQ(fx.cube.tenors().size(), 4u);
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            const auto& c = fx.cube.cell(i, j);
            EXPECT_EQ(c.expiry, fx.cube.expiries()[i]);
            EXPECT_EQ(c.tenor, fx.cube.tenors()[j]);
            EXPECT_EQ(c.status, calib::CalibrationStatus::Converged);
            // the cube's own forward equals the cell's calibration forward (same curve, same helper)
            EXPECT_EQ(fx.cube.forward(c.expiry, c.tenor), c.forward);
            for (double d : {-300.0, -200.0, -75.0, 0.0, 10.0, 125.0, 250.0}) {
                const double K = c.forward + 1e-4 * d;
                // alpha is re-solved from the node ATM vol: a round trip of ~1e-15 relative, bound 1e-12
                EXPECT_LT(rel(fx.cube.normal_vol(c.expiry, c.tenor, K), sabr_normal_vol(c.forward, K, c.expiry, c.params)), 1e-12)
                    << c.expiry << "y x " << c.tenor << "y d=" << d;
            }
            const auto p = fx.cube.params(c.expiry, c.tenor);
            EXPECT_EQ(p.rho, c.params.rho);
            EXPECT_EQ(p.nu, c.params.nu);
            EXPECT_LT(rel(p.alpha, c.params.alpha), 1e-12);
            EXPECT_LT(rel(fx.cube.atm_vol(c.expiry, c.tenor), fx.cube.cell_atm_vol(i, j)), 1e-15);
        }
    }
}

TEST(SabrCube, AtmVolInterpolatesBilinearlyBetweenNodes) {
    Fixture fx;
    const auto& E = fx.cube.expiries();
    const auto& Tn = fx.cube.tenors();
    auto node_atm = [&](std::size_t i, std::size_t j) {
        const auto& c = fx.cells[i * Tn.size() + j];
        return sabr_normal_vol(c.forward, c.forward, c.expiry, c.params); // independent of the cube's own table
    };
    for (std::size_t i = 0; i + 1 < E.size(); ++i) {
        for (std::size_t j = 0; j + 1 < Tn.size(); ++j) {
            for (double wi : {0.25, 0.5}) {
                for (double wj : {0.3, 0.5}) {
                    const double T = E[i] + wi * (E[i + 1] - E[i]), ten = Tn[j] + wj * (Tn[j + 1] - Tn[j]);
                    const double expected = (1 - wi) * ((1 - wj) * node_atm(i, j) + wj * node_atm(i, j + 1)) +
                                            wi * ((1 - wj) * node_atm(i + 1, j) + wj * node_atm(i + 1, j + 1));
                    EXPECT_LT(rel(fx.cube.atm_vol(T, ten), expected), 1e-14);
                    // the smile evaluated at the query's own forward returns that ATM vol (alpha is re-solved to match it)
                    EXPECT_LT(rel(fx.cube.normal_vol(T, ten, fx.cube.forward(T, ten)), expected), 1e-12) << T << " " << ten;
                    // rho and nu interpolate bilinearly too
                    const auto p = fx.cube.params(T, ten);
                    auto blend = [&](auto get) {
                        return (1 - wi) * ((1 - wj) * get(i, j) + wj * get(i, j + 1)) + wi * ((1 - wj) * get(i + 1, j) + wj * get(i + 1, j + 1));
                    };
                    EXPECT_NEAR(p.rho, blend([&](std::size_t a, std::size_t b) { return fx.cells[a * Tn.size() + b].params.rho; }), 1e-15);
                    EXPECT_NEAR(p.nu, blend([&](std::size_t a, std::size_t b) { return fx.cells[a * Tn.size() + b].params.nu; }), 1e-15);
                }
            }
        }
    }
}

TEST(SabrCube, FlatExtrapolationOutsideTheGrid) {
    Fixture fx;
    // above / below the grid on either axis the parameters (and the ATM vol) are those of the edge
    EXPECT_EQ(fx.cube.atm_vol(40.0, 30.0), fx.cube.cell_atm_vol(5, 3));
    EXPECT_EQ(fx.cube.atm_vol(0.1, 0.25), fx.cube.cell_atm_vol(0, 0));
    EXPECT_EQ(fx.cube.atm_vol(0.1, 30.0), fx.cube.cell_atm_vol(0, 3));
    EXPECT_EQ(fx.cube.params(40.0, 30.0).rho, fx.cube.cell(5, 3).params.rho);
    EXPECT_EQ(fx.cube.params(0.1, 0.25).nu, fx.cube.cell(0, 0).params.nu);
    // a mixed query: outside in tenor, interior in expiry -> linear in expiry along the edge column
    const double T = 3.0; // between 2 and 5
    const double w = (T - 2.0) / 3.0;
    EXPECT_LT(rel(fx.cube.atm_vol(T, 20.0), (1 - w) * fx.cube.cell_atm_vol(2, 3) + w * fx.cube.cell_atm_vol(3, 3)), 1e-14);
    // beyond the grid the smile still uses the query's own T and forward: finite and positive
    const double F = fx.cube.forward(40.0, 12.0);
    EXPECT_GT(fx.cube.normal_vol(40.0, 12.0, F + 0.005), 0.0);
}

TEST(SabrCube, BumpedAtmVolMovesOnlyThatCellsAtmVol) {
    Fixture fx;
    const double h = 1e-4; // 1 bp
    const std::size_t bi = 2, bj = 1;
    const auto bumped = fx.cube.bumped_atm_vol(bi, bj, h);
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            const auto& a = fx.cube.cell(i, j);
            const auto& b = bumped.cell(i, j);
            EXPECT_EQ(a.params.rho, b.params.rho);
            EXPECT_EQ(a.params.nu, b.params.nu);
            EXPECT_EQ(a.forward, b.forward);
            if (i == bi && j == bj) {
                EXPECT_NEAR(bumped.cell_atm_vol(i, j) - fx.cube.cell_atm_vol(i, j), h, 1e-14);
                EXPECT_NEAR(sabr_normal_vol(b.forward, b.forward, b.expiry, b.params) - sabr_normal_vol(a.forward, a.forward, a.expiry, a.params), h, 1e-14);
                EXPECT_NE(a.params.alpha, b.params.alpha); // alpha was re-solved
            } else {
                EXPECT_EQ(a.params.alpha, b.params.alpha); // untouched cells are bit-identical
                EXPECT_EQ(fx.cube.cell_atm_vol(i, j), bumped.cell_atm_vol(i, j));
            }
        }
    }
    // the original cube is unchanged
    EXPECT_EQ(fx.cube.cell(bi, bj).params.alpha, fx.cells[bi * 4 + bj].params.alpha);
    // between nodes the bumped node moves the interpolated ATM vol by its bilinear weight times h (midpoint of the four cells: 1/4)
    const double T = 0.5 * (fx.cube.expiries()[bi] + fx.cube.expiries()[bi + 1]);
    const double ten = 0.5 * (fx.cube.tenors()[bj] + fx.cube.tenors()[bj + 1]);
    EXPECT_NEAR(bumped.atm_vol(T, ten) - fx.cube.atm_vol(T, ten), 0.25 * h, 1e-14);
    // and the node itself moves the ATM vol of the smile by h at the node's own forward
    const auto& c = fx.cube.cell(bi, bj);
    EXPECT_NEAR(bumped.normal_vol(c.expiry, c.tenor, c.forward) - fx.cube.normal_vol(c.expiry, c.tenor, c.forward), h, 1e-13);
    // a node far away is untouched
    EXPECT_EQ(bumped.normal_vol(20.0, 10.0, 0.04), fx.cube.normal_vol(20.0, 10.0, 0.04));
}

TEST(SabrCube, BumpedRhoAndNuKeepTheAtmVol) {
    Fixture fx;
    const std::size_t bi = 3, bj = 2;
    const double h = 0.01;
    const auto& c = fx.cube.cell(bi, bj);
    for (int which = 0; which < 2; ++which) {
        const auto bumped = which == 0 ? fx.cube.bumped_rho(bi, bj, h) : fx.cube.bumped_nu(bi, bj, h);
        const auto& b = bumped.cell(bi, bj);
        if (which == 0) {
            EXPECT_NEAR(b.params.rho, c.params.rho + h, 1e-15);
            EXPECT_EQ(b.params.nu, c.params.nu);
        } else {
            EXPECT_NEAR(b.params.nu, c.params.nu + h, 1e-15);
            EXPECT_EQ(b.params.rho, c.params.rho);
        }
        EXPECT_NE(b.params.alpha, c.params.alpha); // alpha compensates the change in the ATM correction term
        // the ATM vol is kept (rel 1e-14), at the node and through the cube
        EXPECT_LT(rel(bumped.cell_atm_vol(bi, bj), fx.cube.cell_atm_vol(bi, bj)), 1e-14);
        EXPECT_LT(rel(sabr_normal_vol(b.forward, b.forward, b.expiry, b.params), fx.cube.cell_atm_vol(bi, bj)), 1e-13);
        EXPECT_LT(rel(bumped.normal_vol(c.expiry, c.tenor, c.forward), fx.cube.normal_vol(c.expiry, c.tenor, c.forward)), 1e-13);
        // away from the money the smile does change (skew / curvature moved)
        EXPECT_GT(std::abs(bumped.normal_vol(c.expiry, c.tenor, c.forward + 0.02) - fx.cube.normal_vol(c.expiry, c.tenor, c.forward + 0.02)), 1e-7);
        // other cells untouched
        EXPECT_EQ(bumped.cell(0, 0).params.alpha, fx.cube.cell(0, 0).params.alpha);
    }
    EXPECT_THROW((void)fx.cube.bumped_rho(bi, bj, 5.0), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.bumped_nu(bi, bj, -5.0), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.bumped_atm_vol(bi, bj, -1.0), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.bumped_atm_vol(6, 0, 1e-4), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.bumped_rho(0, 4, 1e-4), std::invalid_argument);
}

TEST(SabrCube, ConstructionAndQueryValidation) {
    Fixture fx;
    auto expect_throw = [&](std::vector<SabrCubeCell> cells, const char* needle) {
        try {
            const SabrCube c(fx.curve, std::move(cells));
            ADD_FAILURE() << "no throw, wanted '" << needle << "'";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
        }
    };
    auto missing = fx.cells;
    missing.erase(missing.begin() + 7);
    expect_throw(missing, "missing cell");
    auto dup = fx.cells;
    dup[7] = dup[6];
    expect_throw(dup, "duplicate cell");
    auto mixed_beta = fx.cells;
    mixed_beta[3].params.beta = 0.5;
    expect_throw(mixed_beta, "share beta");
    auto bad_params = fx.cells;
    bad_params[3].params.rho = 1.2;
    expect_throw(bad_params, "rho");
    expect_throw({}, "no cells");
    auto bad_expiry = fx.cells;
    bad_expiry[0].expiry = 0.0;
    expect_throw(bad_expiry, "expiry");
    EXPECT_THROW(SabrCube(curve::DiscountCurve{}, fx.cells), std::invalid_argument);
    EXPECT_THROW(SabrCube(fx.curve, fx.cells, 0), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.normal_vol(0.0, 5.0, 0.03), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.normal_vol(2.0, -1.0, 0.03), std::invalid_argument);
    EXPECT_THROW((void)fx.cube.cell(6, 0), std::invalid_argument);
    // cells may arrive in any order
    auto shuffled = fx.cells;
    std::reverse(shuffled.begin(), shuffled.end());
    const SabrCube rev(fx.curve, shuffled);
    EXPECT_EQ(rev.cell(2, 1).params.alpha, fx.cube.cell(2, 1).params.alpha);
    EXPECT_EQ(rev.normal_vol(3.3, 4.4, 0.04), fx.cube.normal_vol(3.3, 4.4, 0.04));
}
