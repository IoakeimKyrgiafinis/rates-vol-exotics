#pragma once
#include "rvx/curve/discount_curve.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace rvx::trade {

// Fixed leg of a (forward-starting) swap: payments T_1..T_n, accrual tau_i = T_i - T_{i-1}, T_0 = start.
//
// Schedule convention = the one of vol::swap_forward_annuity (which the SABR cube uses for its forward and annuity):
// payments on start + i / freq, the last period shortened to end at `end` when end - start is not a multiple of the
// period (a period that would end within 1e-9 of `end` ends there). For a tenor that is a multiple of 1 / freq (every
// demo / test trade) this is the regular schedule with no stub.
struct FixedLeg {
    double start{};
    double end{};
    int freq{1}; // payments per year

    // Throws std::invalid_argument for non-finite or negative start, end <= start or freq < 1.
    void validate() const;
    [[nodiscard]] std::vector<double> fixed_leg_dates() const;    // T_1..T_n (T_n == end)
    [[nodiscard]] std::vector<double> fixed_leg_accruals() const; // tau_1..tau_n
};

// Forward swap rate and annuity of a leg from the time-0 curve (single curve):
//   A = sum tau_i P(0, T_i),  S = (P(0, T_0) - P(0, T_n)) / A.
// Agrees with vol::swap_forward_annuity(curve, start, end - start, freq) to rounding.
struct LegParRate {
    double forward{};
    double annuity{};
};
[[nodiscard]] LegParRate leg_par_rate(const curve::DiscountCurve& curve, const FixedLeg& leg);

// Value per unit notional of the swap that starts at T_0 and pays fixed `strike` (single curve), given the discount
// factors at some time t <= T_0 (p_start = P(t, T_0), p_pay[i] = P(t, T_{i+1})):
//   payer = p_start - p_pay.back() - strike * sum tau_i p_pay[i];  receiver = -payer.
// p_pay must have one entry per payment date of `leg` (std::invalid_argument otherwise).
[[nodiscard]] double swap_value(const FixedLeg& leg, double strike, bool payer, double p_start,
                                std::span<const double> p_pay);
// The same at time 0, with the discount factors read from the curve.
[[nodiscard]] double forward_swap_value(const curve::DiscountCurve& curve, const FixedLeg& leg, double strike, bool payer);

// Physically settled European swaption: at `expiry` (== leg.start) the holder may enter the swap (leg, strike).
struct EuropeanSwaption {
    double expiry{};
    FixedLeg leg;
    double strike{};
    bool payer{true};
    double notional{1.0};

    // Throws std::invalid_argument naming the input: expiry != leg.start, invalid leg, non-finite strike, notional <= 0.
    void validate() const;
};

// Bermudan swaption on the swap that starts at exercise_times.front() and ends at `end`, with a fixed leg paying `freq`
// times a year. Exercising at t_k enters the swap (t_k, end) with the same strike (physical settlement, no notice lag).
// Every exercise time must be a fixed-leg date of the final swap (T_0 = exercise_times.front(), T_1, ..., T_n = end),
// so the swap entered at t_k is the tail of the original schedule.
struct BermudanSwaption {
    std::vector<double> exercise_times; // strictly increasing, > 0, all < end
    double end{};
    int freq{1};
    double strike{};
    bool payer{true};
    double notional{1.0};

    // Throws std::invalid_argument naming the input (empty / non-increasing / non-positive exercise_times, end <= last
    // exercise, freq < 1, non-finite strike, notional <= 0, an exercise time that is not a fixed-leg date).
    void validate() const;
    [[nodiscard]] std::size_t n_exercises() const noexcept { return exercise_times.size(); }
    // The leg entered at exercise k (0-based): FixedLeg{t_k, end, freq}.
    [[nodiscard]] FixedLeg leg(std::size_t k) const;
    // The co-terminal European swaption of exercise k (0-based).
    [[nodiscard]] EuropeanSwaption coterminal(std::size_t k) const;
};

// "end nc lockout" Bermudan: exercise dates lockout, lockout + 1 / freq, ... up to the last fixed-leg date before `end`
// (10nc2 annual: exercises at 2, 3, ..., 9). Throws std::invalid_argument for lockout <= 0 or lockout >= end.
[[nodiscard]] BermudanSwaption make_bermudan_nc(double end, double lockout, int freq, double strike, bool payer,
                                                double notional = 1.0);

} // namespace rvx::trade
