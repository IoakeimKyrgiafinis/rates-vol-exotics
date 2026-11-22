#pragma once
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/model/g2pp.hpp"

#include <cmath>
#include <vector>

namespace rvx::test {

inline curve::DiscountCurve sample_curve() {
    const auto q = market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv");
    return curve::bootstrap_par_curve(q.tenors, q.par_yields);
}

// Typical G2++ parameters (fast factor a, slow factor b, negative correlation).
inline model::G2ppParams typical_params() { return {0.6, 0.04, 0.012, 0.009, -0.75}; }

// Running mean / standard error of an iid sample.
struct Stats {
    double sum{}, sum2{};
    long n{};
    void add(double v) {
        sum += v;
        sum2 += v * v;
        ++n;
    }
    [[nodiscard]] double mean() const { return sum / static_cast<double>(n); }
    [[nodiscard]] double var() const {
        const double m = mean();
        return (sum2 / static_cast<double>(n) - m * m) * static_cast<double>(n) / static_cast<double>(n - 1);
    }
    [[nodiscard]] double se() const { return std::sqrt(var() / static_cast<double>(n)); }
};

} // namespace rvx::test
