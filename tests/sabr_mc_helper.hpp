#pragma once
// Test-only Monte Carlo reference for the beta = 0 SABR normal-vol expansion (spec section 6).
//
// Dynamics dF = alpha_t dW, d alpha_t = nu alpha_t dZ, dW dZ = rho dt, so alpha_t = alpha exp(nu Z_t - nu^2 t / 2) exactly.
// With W = rho Z + sqrt(1 - rho^2) W_perp, conditional on the alpha path
//   F_T ~ Normal(F + (rho / nu)(alpha_T - alpha), (1 - rho^2) I),   I = int_0^T alpha_t^2 dt,
// so an option price is the average of the conditional Bachelier price (call: (m - K) Phi(d) + s phi(d), d = (m - K)/s; put:
// (K - m) Phi(-d) + s phi(d)): a smooth, low-variance payoff. Out-of-the-money options are used (put for K < F, call for K >= F)
// because their implied vol is far better conditioned than that of an in-the-money option (the intrinsic part has no Monte Carlo noise
// to speak of but dominates the price). alpha_t is simulated exactly on a grid of steps_per_year points per year (exact log-normal increments); I is the
// trapezoid rule on that grid. Its only discretisation error is the quadrature of I: E[trapezoid] - E[I] = O(dt^2 nu^4 alpha^2 T)
// in mean, a relative 1e-6 (T = 1) of I at 64 steps per year, which feeds into the price at the same relative size.
//
// Antithetic pairs (z, -z). Paths are processed in fixed blocks, one mt19937_64 per block seeded from (seed, block index), and the
// block sums are added in block order, so the result is bit-identical for any thread count.
#include "rvx/math/normal.hpp"
#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace rvx::test {

struct SabrMcConfig {
    long n_pairs{200000};     // antithetic pairs, i.e. 2 * n_pairs paths
    int steps_per_year{64};
    std::uint64_t seed{20240607};
    int block_size{2048};     // pairs per block (one RNG stream per block)
};

struct SabrMcPoint {
    double strike{};
    bool is_call{};     // out-of-the-money option: call for K >= F, put for K < F
    double price{};     // undiscounted, annuity 1
    double price_se{};  // standard error over the pair means
    double implied_vol{};
    double vol_se{};    // price_se / normal vega (delta method)
};

inline std::vector<SabrMcPoint> mc_sabr_beta0(double F, double T, double alpha, double rho, double nu, const std::vector<double>& strikes,
                                              const SabrMcConfig& cfg = {}) {
    if (strikes.size() > 16) throw std::invalid_argument("mc_sabr_beta0: at most 16 strikes.");
    const int n_steps = std::max(1, static_cast<int>(std::ceil(T * cfg.steps_per_year)));
    const double dt = T / n_steps, sdt = std::sqrt(dt);
    const std::size_t ns = strikes.size();
    const long n_blocks = (cfg.n_pairs + cfg.block_size - 1) / cfg.block_size;
    std::vector<double> bsum(static_cast<std::size_t>(n_blocks) * ns, 0.0), bsum2(bsum.size(), 0.0);
    const double rho_perp2 = 1.0 - rho * rho;

#pragma omp parallel for schedule(static)
    for (long b = 0; b < n_blocks; ++b) {
        std::mt19937_64 gen(cfg.seed + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(b + 1));
        const long first = b * cfg.block_size, last = std::min(cfg.n_pairs, first + cfg.block_size);
        std::vector<double> z(static_cast<std::size_t>(n_steps));
        double* s1 = &bsum[static_cast<std::size_t>(b) * ns];
        double* s2 = &bsum2[static_cast<std::size_t>(b) * ns];
        for (long p = first; p < last; ++p) {
            for (auto& zk : z) zk = math::inv_norm_cdf((static_cast<double>(gen() >> 11) + 0.5) * (1.0 / 9007199254740992.0));
            double pair[16] = {0.0}; // strikes.size() <= 16
            for (int sign = 1; sign >= -1; sign -= 2) {
                double W = 0.0, a_prev = alpha, integral = 0.0;
                for (int k = 0; k < n_steps; ++k) {
                    W += sign * sdt * z[static_cast<std::size_t>(k)];
                    const double t = (k + 1) * dt;
                    const double a = alpha * std::exp(nu * W - 0.5 * nu * nu * t);
                    integral += 0.5 * dt * (a_prev * a_prev + a * a);
                    a_prev = a;
                }
                const double m = F + rho / nu * (a_prev - alpha);
                const double sd = std::sqrt(rho_perp2 * integral);
                for (std::size_t i = 0; i < ns; ++i) {
                    const double d = (m - strikes[i]) / sd;
                    pair[i] += 0.5 * (strikes[i] >= F ? (m - strikes[i]) * math::norm_cdf(d) + sd * math::norm_pdf(d)
                                                      : (strikes[i] - m) * math::norm_cdf(-d) + sd * math::norm_pdf(d));
                }
            }
            for (std::size_t i = 0; i < ns; ++i) {
                s1[i] += pair[i];
                s2[i] += pair[i] * pair[i];
            }
        }
    }

    std::vector<SabrMcPoint> out(ns);
    const double n = static_cast<double>(cfg.n_pairs);
    for (std::size_t i = 0; i < ns; ++i) {
        double sum = 0.0, sum2 = 0.0;
        for (long b = 0; b < n_blocks; ++b) {
            sum += bsum[static_cast<std::size_t>(b) * ns + i];
            sum2 += bsum2[static_cast<std::size_t>(b) * ns + i];
        }
        const double mean = sum / n, var = (sum2 / n - mean * mean) * n / (n - 1.0);
        auto& o = out[i];
        o.strike = strikes[i];
        o.price = mean;
        o.price_se = std::sqrt(var / n);
        o.is_call = strikes[i] >= F;
        o.implied_vol = model::bachelier_implied_vol(mean, F, strikes[i], T, 1.0, o.is_call);
        const double d = (F - strikes[i]) / (o.implied_vol * std::sqrt(T));
        o.vol_se = o.price_se / (std::sqrt(T) * math::norm_pdf(d));
    }
    return out;
}

} // namespace rvx::test
