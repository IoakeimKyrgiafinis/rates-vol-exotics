#pragma once

namespace rvx::math {

[[nodiscard]] double norm_pdf(double x) noexcept;
[[nodiscard]] double norm_cdf(double x) noexcept;

// Inverse standard normal CDF: Acklam's rational approximation refined by one
// Halley step, giving close to full double precision on (0, 1).
[[nodiscard]] double inv_norm_cdf(double u) noexcept;

} // namespace rvx::math
