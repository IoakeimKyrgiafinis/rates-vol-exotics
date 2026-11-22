#include "rvx/vol/sabr_density.hpp"

#include "rvx/math/normal.hpp"
#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <stdexcept>

namespace rvx::vol {

DensityCheck density_check(double F, double T, const SabrParams& params, double K_lo, double K_hi, int n, double tolerance) {
    if (!(T > 0.0) || !std::isfinite(T)) throw std::invalid_argument("density_check: T must be finite and > 0.");
    if (!std::isfinite(K_lo) || !std::isfinite(K_hi) || !(K_lo < K_hi)) throw std::invalid_argument("density_check: need finite K_lo < K_hi.");
    if (n < 5) throw std::invalid_argument("density_check: n must be >= 5.");
    if (!(tolerance >= 0.0) || !std::isfinite(tolerance)) throw std::invalid_argument("density_check: tolerance must be finite and >= 0.");
    params.validate();

    const auto N = static_cast<std::size_t>(n);
    const double h = (K_hi - K_lo) / (n - 1);
    std::vector<double> K(N), C(N);
    for (std::size_t i = 0; i < N; ++i) {
        K[i] = i + 1 == N ? K_hi : K_lo + static_cast<double>(i) * h;
        const double sig = sabr_normal_vol(F, K[i], T, params);
        if (!(sig > 0.0)) throw std::invalid_argument("density_check: the SABR normal vol is not positive at K = " + std::to_string(K[i]) + ".");
        C[i] = model::bachelier_price(F, K[i], T, sig, 1.0, true);
    }

    DensityCheck out;
    out.tolerance = tolerance;
    out.min_density = std::numeric_limits<double>::infinity();
    out.max_density = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 1; i + 1 < N; ++i) {
        const double p = (C[i - 1] - 2.0 * C[i] + C[i + 1]) / (h * h);
        out.strikes.push_back(K[i]);
        out.density.push_back(p);
        out.integral += p * h;
        out.max_density = std::max(out.max_density, p);
        if (p < out.min_density) {
            out.min_density = p;
            out.min_density_strike = K[i];
        }
        if (p < -tolerance) out.negative_strikes.push_back(K[i]);
    }
    out.n_negative = static_cast<int>(out.negative_strikes.size());

    // Survival probability G(K) = -dC/dK = Phi(d) - sqrt(T) phi(d) sigma'(K), d = (F - K)/(sigma sqrt T).
    auto survival = [&](double k) {
        const double dk = 1e-4 * std::max(h, 1e-6);
        const double sig = sabr_normal_vol(F, k, T, params);
        const double slope = (sabr_normal_vol(F, k + dk, T, params) - sabr_normal_vol(F, k - dk, T, params)) / (2.0 * dk);
        const double d = (F - k) / (sig * std::sqrt(T));
        return math::norm_cdf(d) - std::sqrt(T) * math::norm_pdf(d) * slope;
    };
    out.expected_mass = survival(K_lo + 0.5 * h) - survival(K_hi - 0.5 * h);
    return out;
}

} // namespace rvx::vol
