#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

using namespace rvx;
using trade::BermudanSwaption;
using trade::EuropeanSwaption;
using trade::FixedLeg;

TEST(TradeSwaption, FixedLegScheduleAgreesWithSwapForwardAnnuity) {
    const auto curve = test::sample_curve();
    // Regular schedules and short-last-period schedules (tenor not a multiple of the period): same convention as the SABR cube.
    struct Case {
        double start, tenor;
        int freq;
    };
    for (const Case c : {Case{1.0, 5.0, 1}, Case{0.5, 10.0, 1}, Case{2.0, 8.0, 2}, Case{5.0, 3.5, 1}, Case{0.75, 7.25, 2}, Case{10.0, 10.0, 4},
                         Case{1.0, 0.25, 1}}) {
        const FixedLeg leg{c.start, c.start + c.tenor, c.freq};
        const auto ref = vol::swap_forward_annuity(curve, c.start, c.tenor, c.freq);
        const auto got = trade::leg_par_rate(curve, leg);
        // identical arithmetic on identical dates: agreement to rounding, spec asks 1e-15 relative
        EXPECT_NEAR(got.annuity, ref.annuity, 1e-15 * ref.annuity) << c.start << "x" << c.tenor << " freq " << c.freq;
        EXPECT_NEAR(got.forward, ref.forward, 1e-15 * std::abs(ref.forward)) << c.start << "x" << c.tenor << " freq " << c.freq;
    }
}

TEST(TradeSwaption, DatesAndAccruals) {
    const FixedLeg regular{2.0, 5.0, 1};
    EXPECT_EQ(regular.fixed_leg_dates(), (std::vector<double>{3.0, 4.0, 5.0}));
    EXPECT_EQ(regular.fixed_leg_accruals(), (std::vector<double>{1.0, 1.0, 1.0}));
    const FixedLeg semi{1.0, 3.0, 2};
    EXPECT_EQ(semi.fixed_leg_dates().size(), 4u);
    // short last period
    const FixedLeg stub{2.0, 5.5, 1};
    const auto d = stub.fixed_leg_dates();
    const auto tau = stub.fixed_leg_accruals();
    ASSERT_EQ(d.size(), 4u);
    EXPECT_EQ(d.back(), 5.5);
    EXPECT_NEAR(tau.back(), 0.5, 1e-15);
    double sum = 0.0;
    for (double t : tau) sum += t;
    EXPECT_NEAR(sum, 3.5, 1e-14);
}

TEST(TradeSwaption, SwapValueIsAnnuityTimesRateSpread) {
    const auto curve = test::sample_curve();
    const FixedLeg leg{3.0, 8.0, 1};
    const auto par = trade::leg_par_rate(curve, leg);
    for (double K : {0.0, 0.03, par.forward, 0.07}) {
        const double payer = trade::forward_swap_value(curve, leg, K, true);
        const double receiver = trade::forward_swap_value(curve, leg, K, false);
        // 1 - P_n - K A at the forward equals A (F - K) because F A = P_0 - P_n
        EXPECT_NEAR(payer, par.annuity * (par.forward - K), 1e-15);
        EXPECT_EQ(receiver, -payer);
    }
    EXPECT_THROW((void)trade::swap_value(leg, 0.03, true, 1.0, std::vector<double>{0.9, 0.8}), std::invalid_argument);
}

TEST(TradeSwaption, EuropeanValidation) {
    EuropeanSwaption ok{2.0, {2.0, 7.0, 1}, 0.04, true, 1.0};
    EXPECT_NO_THROW(ok.validate());
    EuropeanSwaption bad_expiry = ok;
    bad_expiry.expiry = 1.5; // expiry != leg.start
    EXPECT_THROW(bad_expiry.validate(), std::invalid_argument);
    EuropeanSwaption bad_leg = ok;
    bad_leg.leg.end = 2.0;
    EXPECT_THROW(bad_leg.validate(), std::invalid_argument);
    EuropeanSwaption bad_freq = ok;
    bad_freq.leg.freq = 0;
    EXPECT_THROW(bad_freq.validate(), std::invalid_argument);
    EuropeanSwaption bad_notional = ok;
    bad_notional.notional = 0.0;
    EXPECT_THROW(bad_notional.validate(), std::invalid_argument);
}

TEST(TradeSwaption, BermudanBuilderAndCoterminals) {
    const auto b = trade::make_bermudan_nc(10.0, 2.0, 1, 0.045, false, 5.0);
    ASSERT_EQ(b.n_exercises(), 8u); // 10nc2 annual: 2, 3, ..., 9
    EXPECT_EQ(b.exercise_times.front(), 2.0);
    EXPECT_EQ(b.exercise_times.back(), 9.0);
    EXPECT_EQ(trade::make_bermudan_nc(10.0, 1.0, 1, 0.04, true).n_exercises(), 9u);
    EXPECT_EQ(trade::make_bermudan_nc(10.0, 5.0, 1, 0.04, true).n_exercises(), 5u);
    EXPECT_EQ(trade::make_bermudan_nc(20.0, 5.0, 1, 0.04, true).n_exercises(), 15u);
    EXPECT_EQ(trade::make_bermudan_nc(10.0, 1.0, 2, 0.04, true).n_exercises(), 18u); // semi-annual
    const auto e = b.coterminal(3);
    EXPECT_EQ(e.expiry, 5.0);
    EXPECT_EQ(e.leg.start, 5.0);
    EXPECT_EQ(e.leg.end, 10.0);
    EXPECT_EQ(e.strike, 0.045);
    EXPECT_FALSE(e.payer);
    EXPECT_EQ(e.notional, 5.0);
    EXPECT_NO_THROW(e.validate());
    EXPECT_THROW((void)b.coterminal(8), std::invalid_argument);
}

TEST(TradeSwaption, BermudanValidation) {
    BermudanSwaption b = trade::make_bermudan_nc(10.0, 1.0, 1, 0.04, true);
    EXPECT_NO_THROW(b.validate());

    BermudanSwaption off_schedule = b;
    off_schedule.exercise_times[2] = 3.5; // annual leg dates are 2, 3, 4, ...
    EXPECT_THROW(off_schedule.validate(), std::invalid_argument);

    BermudanSwaption not_increasing = b;
    std::swap(not_increasing.exercise_times[1], not_increasing.exercise_times[2]);
    EXPECT_THROW(not_increasing.validate(), std::invalid_argument);

    BermudanSwaption at_end = b;
    at_end.end = 9.0; // exercise at 9 would enter an empty swap
    EXPECT_THROW(at_end.validate(), std::invalid_argument);

    BermudanSwaption empty = b;
    empty.exercise_times.clear();
    EXPECT_THROW(empty.validate(), std::invalid_argument);

    BermudanSwaption zero_time = b;
    zero_time.exercise_times.front() = 0.0;
    EXPECT_THROW(zero_time.validate(), std::invalid_argument);

    BermudanSwaption bad_freq = b;
    bad_freq.freq = 0;
    EXPECT_THROW(bad_freq.validate(), std::invalid_argument);

    // a single exercise date needs no schedule membership
    BermudanSwaption single = b;
    single.exercise_times = {4.0};
    EXPECT_NO_THROW(single.validate());
    EXPECT_THROW((void)trade::make_bermudan_nc(10.0, 10.0, 1, 0.04, true), std::invalid_argument);
    EXPECT_THROW((void)trade::make_bermudan_nc(10.0, 0.0, 1, 0.04, true), std::invalid_argument);
}
