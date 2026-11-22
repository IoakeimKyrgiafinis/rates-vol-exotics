#include "rvx/curve/discount_curve.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvx::curve {

DiscountCurve::DiscountCurve(std::vector<double> times, std::vector<double> dfs) : times_(std::move(times)) {
    if (times_.empty()) throw std::invalid_argument("DiscountCurve: pillar times are empty.");
    if (dfs.size() != times_.size())
        throw std::invalid_argument("DiscountCurve: times and discount factors differ in size.");
    log_dfs_.resize(times_.size());
    fwds_.resize(times_.size());
    double prev_t = 0.0, prev_l = 0.0;
    for (std::size_t i = 0; i < times_.size(); ++i) {
        const double t = times_[i];
        if (!std::isfinite(t) || !(t > prev_t))
            throw std::invalid_argument("DiscountCurve: pillar times must be finite, > 0 and strictly increasing "
                                        "(pillar " + std::to_string(i) + ").");
        if (!std::isfinite(dfs[i]) || !(dfs[i] > 0.0) || dfs[i] > 1.0)
            throw std::invalid_argument("DiscountCurve: discount factor at pillar " + std::to_string(i) +
                                        " must be in (0, 1].");
        log_dfs_[i] = std::log(dfs[i]);
        fwds_[i] = (prev_l - log_dfs_[i]) / (t - prev_t);
        prev_t = t;
        prev_l = log_dfs_[i];
    }
}

DiscountCurve DiscountCurve::from_zero_rates(std::vector<double> times, std::span<const double> zero_rates) {
    if (zero_rates.size() != times.size())
        throw std::invalid_argument("DiscountCurve::from_zero_rates: times and zero rates differ in size.");
    std::vector<double> dfs(times.size());
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (!std::isfinite(zero_rates[i]))
            throw std::invalid_argument("DiscountCurve::from_zero_rates: zero rate " + std::to_string(i) +
                                        " is not finite.");
        dfs[i] = std::exp(-zero_rates[i] * times[i]);
    }
    return DiscountCurve(std::move(times), std::move(dfs));
}

std::size_t DiscountCurve::segment(double t) const {
    // First pillar strictly greater than t (right-continuity: at t == t_i we are in segment i+1).
    const auto it = std::upper_bound(times_.begin(), times_.end(), t);
    const auto i = static_cast<std::size_t>(it - times_.begin());
    return std::min(i, times_.size() - 1); // beyond the last pillar: last segment extended
}

double DiscountCurve::log_df(double t) const {
    if (times_.empty()) throw std::logic_error("DiscountCurve: curve is empty.");
    if (!(t >= 0.0)) throw std::invalid_argument("DiscountCurve::df: time must be >= 0.");
    if (t == 0.0) return 0.0;
    const std::size_t i = segment(t);
    if (t >= times_.back()) return log_dfs_.back() - fwds_.back() * (t - times_.back());
    const double t_left = i == 0 ? 0.0 : times_[i - 1];
    const double l_left = i == 0 ? 0.0 : log_dfs_[i - 1];
    return l_left - fwds_[i] * (t - t_left);
}

double DiscountCurve::df(double t) const { return std::exp(log_df(t)); }

double DiscountCurve::zero_rate(double t) const {
    if (t == 0.0) return fwd(0.0);
    return -log_df(t) / t;
}

double DiscountCurve::fwd(double t) const {
    if (times_.empty()) throw std::logic_error("DiscountCurve: curve is empty.");
    if (!(t >= 0.0)) throw std::invalid_argument("DiscountCurve::fwd: time must be >= 0.");
    return fwds_[segment(t)];
}

double DiscountCurve::fwd_rate(double t1, double t2) const {
    if (!(t2 > t1)) throw std::invalid_argument("DiscountCurve::fwd_rate: need t2 > t1.");
    return std::expm1(log_df(t1) - log_df(t2)) / (t2 - t1);
}

std::vector<double> DiscountCurve::dfs() const {
    std::vector<double> out(log_dfs_.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = std::exp(log_dfs_[i]);
    return out;
}

namespace {
constexpr double kMoneyMarketCutoff = 1.0 - 1e-9; // tenors below 1y are money-market yields
constexpr double kGridTol = 1e-9;

// Linear interpolation of par yields in tenor, flat outside [x_0, x_last].
double interp_flat(const std::vector<double>& x, const std::vector<double>& y, double t) {
    if (t <= x.front()) return y.front();
    if (t >= x.back()) return y.back();
    const auto it = std::upper_bound(x.begin(), x.end(), t);
    const std::size_t i = static_cast<std::size_t>(it - x.begin());
    const double w = (t - x[i - 1]) / (x[i] - x[i - 1]);
    return (1.0 - w) * y[i - 1] + w * y[i];
}
} // namespace

DiscountCurve bootstrap_par_curve(std::span<const double> tenors, std::span<const double> par_yields,
                                  int coupon_freq) {
    if (tenors.empty()) throw std::invalid_argument("bootstrap_par_curve: tenors are empty.");
    if (tenors.size() != par_yields.size())
        throw std::invalid_argument("bootstrap_par_curve: tenors and par yields differ in size.");
    if (coupon_freq < 1 || coupon_freq > 12)
        throw std::invalid_argument("bootstrap_par_curve: coupon_freq must be in [1, 12].");
    const double f = coupon_freq;

    std::vector<double> mm_t, mm_df, long_t, long_y;
    double prev = 0.0;
    for (std::size_t i = 0; i < tenors.size(); ++i) {
        if (!std::isfinite(tenors[i]) || !(tenors[i] > prev))
            throw std::invalid_argument("bootstrap_par_curve: tenors must be > 0 and strictly increasing (tenor " +
                                        std::to_string(i) + ").");
        if (!std::isfinite(par_yields[i]) || par_yields[i] <= -0.5 || par_yields[i] > 1.0)
            throw std::invalid_argument("bootstrap_par_curve: par yield " + std::to_string(i) +
                                        " is not a plausible decimal rate.");
        prev = tenors[i];
        if (tenors[i] < kMoneyMarketCutoff) {
            mm_t.push_back(tenors[i]);
            mm_df.push_back(1.0 / (1.0 + par_yields[i] * tenors[i]));
        } else {
            const double j = std::round(tenors[i] * f);
            if (std::abs(j / f - tenors[i]) > kGridTol)
                throw std::invalid_argument("bootstrap_par_curve: tenor " + std::to_string(tenors[i]) +
                                            " is not on the coupon grid.");
            long_t.push_back(j / f);
            long_y.push_back(par_yields[i]);
        }
    }

    std::vector<double> pt, pdf; // final pillars
    if (long_t.empty()) return DiscountCurve(mm_t, mm_df);

    // Money-market sub-curve gives the discount factors of the coupon dates below 1y. With no
    // money-market input the first coupon date is bootstrapped as well (see below).
    const bool have_mm = !mm_t.empty();
    const DiscountCurve mm_curve = have_mm ? DiscountCurve(mm_t, mm_df) : DiscountCurve();

    const int n_coupons = static_cast<int>(std::lround(long_t.back() * f));
    std::vector<double> cdf(static_cast<std::size_t>(n_coupons) + 1, 0.0); // cdf[j] = P(j/f)
    double annuity_sum = 0.0; // sum_{i<j} P(t_i)
    for (int j = 1; j <= n_coupons; ++j) {
        const double t = j / f;
        double p;
        if (t < kMoneyMarketCutoff && have_mm) {
            p = mm_curve.df(t);
        } else {
            const double c = interp_flat(long_t, long_y, t) / f;
            p = (1.0 - c * annuity_sum) / (1.0 + c);
            if (!(p > 0.0))
                throw std::invalid_argument("bootstrap_par_curve: par yields imply a non-positive discount factor at t = " +
                                            std::to_string(t) + ".");
        }
        cdf[static_cast<std::size_t>(j)] = p;
        annuity_sum += p;
    }

    // Merge money-market pillars with the coupon grid (dedupe at kGridTol; a money-market tenor
    // on the coupon grid has the same DF by construction).
    std::size_t m = 0;
    for (int j = 1; j <= n_coupons; ++j) {
        const double t = j / f;
        while (m < mm_t.size() && mm_t[m] < t - kGridTol) {
            pt.push_back(mm_t[m]);
            pdf.push_back(mm_df[m]);
            ++m;
        }
        if (m < mm_t.size() && std::abs(mm_t[m] - t) <= kGridTol) {
            pt.push_back(mm_t[m]);
            pdf.push_back(mm_df[m]);
            ++m;
            continue;
        }
        pt.push_back(t);
        pdf.push_back(cdf[static_cast<std::size_t>(j)]);
    }
    return DiscountCurve(std::move(pt), std::move(pdf));
}

double par_instrument_price(const DiscountCurve& curve, double tenor, double yield, int coupon_freq) {
    if (tenor < kMoneyMarketCutoff) return (1.0 + yield * tenor) * curve.df(tenor);
    const double f = coupon_freq;
    const int n = static_cast<int>(std::lround(tenor * f));
    double s = 0.0;
    for (int j = 1; j <= n; ++j) s += curve.df(j / f);
    return yield / f * s + curve.df(n / f);
}

} // namespace rvx::curve
