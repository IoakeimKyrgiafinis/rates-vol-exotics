#pragma once
#include <span>
#include <vector>

namespace rvx::curve {

// Initial (time-0) discount curve P(0, t), t in ACT/365F year fractions.
//
// Interpolation is log-linear on discount factors, i.e. the instantaneous forward
// is piecewise flat between pillars:
//   - on [0, t_0] the forward is the one implied by P(0, t_0) (log-linear from P(0,0) = 1);
//   - on [t_{i-1}, t_i] it is ln(P_{i-1} / P_i) / (t_i - t_{i-1});
//   - beyond the last pillar the last segment's forward is extended flat.
// fwd(t) is right-continuous: at a pillar t_i it returns the forward of the segment
// starting at t_i.
class DiscountCurve {
public:
    DiscountCurve() = default;

    // times: strictly increasing, all > 0. dfs: in (0, 1] (a DF above 1, i.e. a negative zero
    // rate, is rejected). Throws std::invalid_argument naming the offending input.
    DiscountCurve(std::vector<double> times, std::vector<double> dfs);

    // Continuously-compounded zero rates z_i: P(0, t_i) = exp(-z_i t_i).
    [[nodiscard]] static DiscountCurve from_zero_rates(std::vector<double> times,
                                                       std::span<const double> zero_rates);

    [[nodiscard]] double df(double t) const;
    [[nodiscard]] double log_df(double t) const;
    // Continuously-compounded zero rate -ln P(0,t) / t; at t = 0 returns fwd(0).
    [[nodiscard]] double zero_rate(double t) const;
    // Instantaneous forward f(0, t), right-continuous.
    [[nodiscard]] double fwd(double t) const;
    // Simple forward rate over [t1, t2]: (P(t1)/P(t2) - 1) / (t2 - t1).
    [[nodiscard]] double fwd_rate(double t1, double t2) const;

    [[nodiscard]] const std::vector<double>& times() const noexcept { return times_; }
    [[nodiscard]] std::vector<double> dfs() const;
    [[nodiscard]] bool empty() const noexcept { return times_.empty(); }

private:
    std::vector<double> times_;   // pillars t_0 < t_1 < ...
    std::vector<double> log_dfs_; // ln P(0, t_i)
    std::vector<double> fwds_;    // fwds_[i] = forward on the segment ending at t_i
    [[nodiscard]] std::size_t segment(double t) const; // index i of the segment containing t
};

// US-Treasury-style par-curve bootstrap.
//
// tenors (years, strictly increasing, > 0) with par yields (decimals):
//   - tenors < 1y are zero-coupon money-market yields with simple compounding over the tenor:
//       P(0, T) = 1 / (1 + y T);
//   - tenors >= 1y are par bonds paying y / coupon_freq on the coupon grid j / coupon_freq. They
//     must lie on that grid. Par yields are linearly interpolated (flat outside the long-tenor
//     range) onto every coupon date >= 1y and each coupon date's par bond is bootstrapped in order:
//       P(t_j) = (1 - c_j / f * sum_{i<j} P(t_i)) / (1 + c_j / f).
//   Coupon dates below 1y take their discount factor from the money-market part (log-linear,
//   flat-forward extrapolated) and are added as pillars so the final curve is consistent with
//   the discount factors used in the bootstrap.
// The resulting curve reprices every input instrument exactly (up to rounding).
[[nodiscard]] DiscountCurve bootstrap_par_curve(std::span<const double> tenors,
                                                std::span<const double> par_yields,
                                                int coupon_freq = 2);

// Price (per unit notional) of a par-style instrument used by the bootstrap, for checks:
// money-market tenor < 1y -> (1 + y T) P(0, T); otherwise the fixed-coupon bond
// y / f * sum P(0, j/f) + P(0, T).
[[nodiscard]] double par_instrument_price(const DiscountCurve& curve, double tenor, double yield,
                                          int coupon_freq = 2);

} // namespace rvx::curve
