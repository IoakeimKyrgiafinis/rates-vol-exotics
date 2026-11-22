#include "rvx/math/brownian_bridge.hpp"

#include <cmath>
#include <stdexcept>

namespace rvx::math {

BrownianBridge::BrownianBridge(std::vector<double> times) : times_(std::move(times)) {
    const std::size_t n = times_.size();
    if (n == 0) throw std::invalid_argument("Brownian bridge needs at least one time.");
    double prev = 0.0;
    sqrt_dt_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(times_[i] > prev)) throw std::invalid_argument("Brownian bridge times must increase from 0.");
        sqrt_dt_[i] = std::sqrt(times_[i] - prev);
        prev = times_[i];
    }

    bridge_index_.assign(n, 0);
    left_index_.assign(n, 0);
    right_index_.assign(n, 0);
    left_weight_.assign(n, 0.0);
    right_weight_.assign(n, 0.0);
    std_dev_.assign(n, 0.0);

    // map[i] != 0 once point i has been constructed (stores 1-based build order).
    std::vector<std::size_t> map(n, 0);
    map[n - 1] = 1;
    bridge_index_[0] = n - 1;
    std_dev_[0] = std::sqrt(times_[n - 1]);

    const auto& t = times_;
    for (std::size_t j = 0, i = 1; i < n; ++i) {
        while (map[j]) ++j;           // first unconstructed point
        std::size_t k = j;
        while (!map[k]) ++k;          // next constructed point to the right
        const std::size_t l = j + ((k - 1 - j) >> 1); // midpoint of the gap
        map[l] = i + 1;
        bridge_index_[i] = l;
        left_index_[i] = j;
        right_index_[i] = k;
        if (j != 0) {
            const double tl = t[j - 1];
            left_weight_[i] = (t[k] - t[l]) / (t[k] - tl);
            right_weight_[i] = (t[l] - tl) / (t[k] - tl);
            std_dev_[i] = std::sqrt((t[l] - tl) * (t[k] - t[l]) / (t[k] - tl));
        } else {
            left_weight_[i] = (t[k] - t[l]) / t[k];
            right_weight_[i] = t[l] / t[k];
            std_dev_[i] = std::sqrt(t[l] * (t[k] - t[l]) / t[k]);
        }
        j = k + 1;
        if (j >= n) j = 0;
    }
}

void BrownianBridge::transform(std::span<const double> z, std::span<double> out) const {
    const std::size_t n = times_.size();
    if (z.size() < n || out.size() < n) throw std::invalid_argument("Brownian bridge buffer too small.");

    // Build W(t_i) in place.
    out[n - 1] = std_dev_[0] * z[0];
    for (std::size_t i = 1; i < n; ++i) {
        const std::size_t j = left_index_[i];
        const std::size_t k = right_index_[i];
        const std::size_t l = bridge_index_[i];
        const double left = (j != 0) ? left_weight_[i] * out[j - 1] : 0.0;
        out[l] = left + right_weight_[i] * out[k] + std_dev_[i] * z[i];
    }
    // Convert to normalised increments.
    for (std::size_t i = n - 1; i > 0; --i) out[i] = (out[i] - out[i - 1]) / sqrt_dt_[i];
    out[0] /= sqrt_dt_[0];
}

} // namespace rvx::math
