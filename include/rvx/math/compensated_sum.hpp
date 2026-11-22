#pragma once
#include <cmath>

namespace rvx::math {

// Neumaier (improved Kahan) compensated summation. The result is a deterministic function of the
// order of the add() calls, so it is safe for the bit-identical-for-any-thread-count rule as long
// as each sum is accumulated by a single thread in a fixed order.
class CompensatedSum {
public:
    void add(double v) noexcept {
        const double t = sum_ + v;
        if (std::abs(sum_) >= std::abs(v))
            comp_ += (sum_ - t) + v;
        else
            comp_ += (v - t) + sum_;
        sum_ = t;
    }
    [[nodiscard]] double value() const noexcept { return sum_ + comp_; }

private:
    double sum_{0.0};
    double comp_{0.0};
};

} // namespace rvx::math
