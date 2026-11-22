#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace rvx::math {

// Brownian-bridge path construction on an arbitrary time grid.
//
// The first input variate fixes W at the final time, the next one the midpoint,
// and so on. With Sobol inputs this puts the lowest (best-distributed)
// dimensions on the coarse shape of the path, which matters a lot for
// quasi-Monte Carlo on long paths.
class BrownianBridge {
public:
    // times: strictly increasing, all > 0 (t_0 = 0 is implicit).
    explicit BrownianBridge(std::vector<double> times);

    // z: n iid N(0,1) in importance order.
    // out: n normalised increments, (W(t_i) - W(t_{i-1})) / sqrt(t_i - t_{i-1}),
    // which are again iid N(0,1) but correlated with z through the bridge.
    void transform(std::span<const double> z, std::span<double> out) const;

    [[nodiscard]] std::size_t size() const noexcept { return times_.size(); }

private:
    std::vector<double> times_;
    std::vector<double> sqrt_dt_;
    std::vector<std::size_t> bridge_index_, left_index_, right_index_;
    std::vector<double> left_weight_, right_weight_, std_dev_;
};

} // namespace rvx::math
