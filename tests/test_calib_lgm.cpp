#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include "lgm_test_support.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace rvx;
using calib::LgmCalibMode;
using calib::LgmCalibStatus;
using trade::BermudanSwaption;
using trade::EuropeanSwaption;
using trade::FixedLeg;

namespace {

struct Structure {
    const char* name;
    double end, lockout;
};
constexpr Structure kStructures[] = {{"10nc1", 10.0, 1.0}, {"10nc2", 10.0, 2.0}, {"10nc5", 10.0, 5.0}, {"20nc5", 20.0, 5.0}};

} // namespace

TEST(LgmCalibration, EveryCoterminalTargetIsRepriced) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    for (const Structure& st : kStructures) {
        const double atm = trade::leg_par_rate(curve, FixedLeg{st.lockout, st.end, 1}).forward;
        for (double dK : {-0.01, 0.0, 0.01}) {
            for (bool payer : {true, false}) {
                const auto b = trade::make_bermudan_nc(st.end, st.lockout, 1, atm + dK, payer, 4.0);
                for (const LgmCalibMode mode : {LgmCalibMode::StrikeMatched, LgmCalibMode::Atm}) {
                    const auto r = calib::calibrate_lgm(curve, cube, b, 0.03, mode);
                    ASSERT_EQ(r.cells.size(), b.n_exercises());
                    EXPECT_TRUE(r.all_exact()) << st.name << " dK " << dK;
                    double prev_zeta = 0.0;
                    for (std::size_t k = 0; k < b.n_exercises(); ++k) {
                        const auto& c = r.cells[k];
                        const auto sw = b.coterminal(k);
                        // target rebuilt from the Phase 1 API only (cube vol, swap_forward_annuity, Bachelier)
                        const auto fa = vol::swap_forward_annuity(curve, sw.expiry, st.end - sw.expiry);
                        const double K = mode == LgmCalibMode::Atm ? fa.forward : b.strike;
                        const double vol = cube.normal_vol(sw.expiry, st.end - sw.expiry, K);
                        const double target = model::bachelier_price(fa.forward, K, sw.expiry, vol, fa.annuity, payer);
                        EXPECT_EQ(c.status, LgmCalibStatus::Exact);
                        EXPECT_NEAR(c.target_vol, vol, 1e-15) << st.name << " k " << k;
                        EXPECT_NEAR(c.target_price, target, 1e-13 * target) << st.name << " k " << k;
                        EXPECT_NEAR(c.strike, K, 1e-15);
                        // the returned model (zeta from the knots, evaluated through LgmModel) reprices the target: spec 1e-10 relative
                        EXPECT_NEAR(model::lgm_european_price(r.model, EuropeanSwaption{sw.expiry, sw.leg, K, payer, 1.0}), target, 1e-10 * target) << st.name << " dK " << dK << " k " << k;
                        EXPECT_NEAR(c.price_error, 0.0, 1e-10 * target);
                        EXPECT_NEAR(c.model_vol, vol, 1e-9 * vol);
                        EXPECT_GE(c.zeta, prev_zeta);
                        EXPECT_GT(c.alpha, 0.0);
                        EXPECT_TRUE(std::isfinite(c.alpha));
                        prev_zeta = c.zeta;
                    }
                }
            }
        }
    }
}

TEST(LgmCalibration, StrikeMatchedDiffersFromAtmOffTheMoney) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    const double atm = trade::leg_par_rate(curve, FixedLeg{2.0, 10.0, 1}).forward;
    const auto otm = trade::make_bermudan_nc(10.0, 2.0, 1, atm + 0.01, true);
    const auto sm = calib::calibrate_lgm(curve, cube, otm, 0.03, LgmCalibMode::StrikeMatched);
    const auto at = calib::calibrate_lgm(curve, cube, otm, 0.03, LgmCalibMode::Atm);
    bool any_differs = false;
    for (std::size_t k = 0; k < sm.cells.size(); ++k) any_differs = any_differs || std::abs(sm.cells[k].zeta - at.cells[k].zeta) > 1e-3 * at.cells[k].zeta;
    EXPECT_TRUE(any_differs);
    // at the money the two modes coincide (the cube ATM vol is the vol at the forward)
    const auto atm_b = trade::make_bermudan_nc(10.0, 2.0, 1, atm, true);
    const auto sm0 = calib::calibrate_lgm(curve, cube, atm_b, 0.03, LgmCalibMode::StrikeMatched);
    const auto at0 = calib::calibrate_lgm(curve, cube, atm_b, 0.03, LgmCalibMode::Atm);
    // the first exercise is exactly ATM; later exercises are the same swap family but the Bermudan strike is the 2y-forward
    EXPECT_NEAR(sm0.cells[0].zeta, at0.cells[0].zeta, 1e-9 * at0.cells[0].zeta);
}

TEST(LgmCalibration, KappaDoesNotBreakTheRepricing) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    const double atm = trade::leg_par_rate(curve, FixedLeg{2.0, 10.0, 1}).forward;
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, atm, true);
    double prev_last = 0.0;
    for (double kappa : {-0.02, 0.0, 0.01, 0.03, 0.05, 0.10}) {
        const auto r = calib::calibrate_lgm(curve, cube, b, kappa, LgmCalibMode::StrikeMatched);
        EXPECT_TRUE(r.all_exact()) << "kappa " << kappa;
        for (const auto& c : r.cells) EXPECT_NEAR(c.price_error, 0.0, 1e-10 * c.target_price);
        // larger mean reversion needs a larger zeta to produce the same swap vol (the state's effect on far bonds is damped): increasing in kappa
        EXPECT_GT(r.cells.back().zeta, prev_last) << "kappa " << kappa;
        prev_last = r.cells.back().zeta;
    }
}

TEST(LgmCalibration, DecreasingTargetVarianceIsFlooredAndHonest) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    // co-terminal strip 1y, 2y, 3y into 10y with a vol that collapses at 2y: the 2y target needs zeta(2) < zeta(1)
    std::vector<EuropeanSwaption> strip;
    for (double t : {1.0, 2.0, 3.0}) strip.push_back(EuropeanSwaption{t, {t, 10.0, 1}, 0.04, true, 1.0});
    const std::vector<double> vols = {0.0100, 0.0040, 0.0100};
    const auto r = calib::calibrate_lgm_to_vols(curve, strip, vols, 0.03);
    ASSERT_EQ(r.cells.size(), 3u);
    EXPECT_FALSE(r.all_exact());
    ASSERT_EQ(r.violations.size(), 1u);
    EXPECT_EQ(r.violations[0], 1u);
    EXPECT_EQ(r.cells[0].status, LgmCalibStatus::Exact);
    EXPECT_EQ(r.cells[1].status, LgmCalibStatus::Floored);
    EXPECT_EQ(r.cells[2].status, LgmCalibStatus::Exact);
    // floored: zeta_2 = zeta_1, zero local variance on (1, 2], model price above the target by the reported amount
    EXPECT_EQ(r.cells[1].zeta, r.cells[0].zeta);
    EXPECT_EQ(r.cells[1].alpha, 0.0);
    EXPECT_GT(r.cells[1].price_error, 0.0);
    EXPECT_NEAR(r.cells[1].price_error, r.cells[1].model_price - r.cells[1].target_price, 1e-18);
    EXPECT_GT(r.cells[1].model_vol, r.cells[1].target_vol); // the model vol is above the target
    // no NaN anywhere and the third point is repriced exactly
    for (const auto& c : r.cells) {
        EXPECT_TRUE(std::isfinite(c.zeta) && std::isfinite(c.alpha) && std::isfinite(c.model_vol) && std::isfinite(c.price_error));
    }
    EXPECT_NEAR(r.cells[2].price_error, 0.0, 1e-10 * r.cells[2].target_price);
    EXPECT_GE(r.cells[2].zeta, r.cells[1].zeta);
    EXPECT_NO_THROW((void)model::lgm_european_price(r.model, strip[1]));
    EXPECT_NEAR(model::lgm_european_price(r.model, strip[1]), r.cells[1].model_price, 1e-14);
}

TEST(LgmCalibration, RecoversTheZetaOfAKnownModel) {
    const auto curve = test::sample_curve();
    const std::vector<double> knots = {1.0, 2.0, 3.0, 5.0, 7.0, 9.0};
    // increasing, with a very non-uniform local vol (alpha^2 jumps)
    const std::vector<double> zeta = {0.8e-4, 1.9e-4, 3.5e-4, 7.0e-4, 1.1e-3, 1.4e-3};
    for (double kappa : {-0.01, 0.03, 0.12}) {
        const model::LgmModel truth(curve, kappa, knots, zeta);
        for (bool payer : {true, false}) {
            for (double dK : {-0.01, 0.0, 0.015}) {
                std::vector<EuropeanSwaption> strip;
                std::vector<double> vols;
                for (double t : knots) {
                    const FixedLeg leg{t, 10.0, 1};
                    strip.push_back(EuropeanSwaption{t, leg, trade::leg_par_rate(curve, leg).forward + dK, payer, 1.0});
                    vols.push_back(model::lgm_european_implied_vol(truth, strip.back()));
                    ASSERT_TRUE(std::isfinite(vols.back()));
                }
                const auto r = calib::calibrate_lgm_to_vols(curve, strip, vols, kappa);
                EXPECT_TRUE(r.all_exact());
                for (std::size_t k = 0; k < knots.size(); ++k)
                    // 1e-10 relative as in the spec: the implied-vol round trip loses ~1e-14 in price, which maps to <~ 1e-12 in zeta
                    EXPECT_NEAR(r.cells[k].zeta, zeta[k], 1e-10 * zeta[k]) << "kappa " << kappa << " k " << k << " dK " << dK << (payer ? " payer" : " receiver");
            }
        }
    }
}

TEST(LgmCalibration, GeneralStripWithDifferentSwapEnds) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    std::vector<EuropeanSwaption> strip;
    strip.push_back(EuropeanSwaption{1.0, {1.0, 6.0, 1}, 0.040, true, 1.0});
    strip.push_back(EuropeanSwaption{2.0, {2.0, 7.0, 1}, 0.045, true, 1.0});
    strip.push_back(EuropeanSwaption{5.0, {5.0, 15.0, 1}, 0.050, true, 1.0});
    strip.push_back(EuropeanSwaption{7.0, {7.0, 10.0, 1}, 0.050, true, 1.0});
    for (const LgmCalibMode mode : {LgmCalibMode::StrikeMatched, LgmCalibMode::Atm}) {
        const auto r = calib::calibrate_lgm_strip(curve, cube, strip, 0.03, mode);
        EXPECT_TRUE(r.all_exact());
        for (std::size_t k = 0; k < strip.size(); ++k) {
            EXPECT_NEAR(r.cells[k].price_error, 0.0, 1e-10 * r.cells[k].target_price);
            EXPECT_NEAR(r.cells[k].tenor, strip[k].leg.end - strip[k].leg.start, 1e-15);
        }
    }
}

TEST(LgmCalibration, InputValidation) {
    const auto& cube = test::fixture_cube();
    const auto& curve = cube.curve();
    const EuropeanSwaption a{1.0, {1.0, 6.0, 1}, 0.04, true, 1.0}, b{2.0, {2.0, 7.0, 1}, 0.04, true, 1.0};
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{}, std::vector<double>{}, 0.03), std::invalid_argument);
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{b, a}, std::vector<double>{0.01, 0.01}, 0.03), std::invalid_argument);
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a, a}, std::vector<double>{0.01, 0.01}, 0.03), std::invalid_argument);
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a, b}, std::vector<double>{0.01}, 0.03), std::invalid_argument);
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a, b}, std::vector<double>{0.01, -0.01}, 0.03), std::invalid_argument);
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a, b}, std::vector<double>{0.01, std::numeric_limits<double>::quiet_NaN()}, 0.03),
                 std::invalid_argument);
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a, b}, std::vector<double>{0.01, 0.01}, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    // a normal vol of 5000% prices above the largest value the model can reach (the bond P(0, T_e))
    EXPECT_THROW((void)calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a}, std::vector<double>{50.0}, 0.03), std::invalid_argument);
    // zero vol: intrinsic target, zeta = 0, still Exact
    const auto z = calib::calibrate_lgm_to_vols(curve, std::vector<EuropeanSwaption>{a}, std::vector<double>{0.0}, 0.03);
    EXPECT_EQ(z.cells[0].zeta, 0.0);
    EXPECT_TRUE(z.all_exact());
}
