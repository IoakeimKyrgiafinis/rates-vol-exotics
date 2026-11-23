#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace rvx::mc {

// Model-agnostic view of simulated rate paths on a fixed list of simulation dates, all paths at once. This is the interface
// the Longstaff-Schwartz engine (Phase 4) consumes; LgmPaths (Phase 2) and the Cheyette simulator (Phase 3) implement it.
//
// Conventions: dates are year fractions, strictly increasing; index k runs over dates(); path index p over [0, n_paths()).
// inv_numeraire(k)[p] = 1 / N(t_k) on path p, the deflator that turns a payoff at t_k into a time-0 value (N(0) = 1), so for
// a payoff X(t_k) paid at t_k the price is the path average of inv_numeraire(k)[p] * X[p]. zcb() returns the discount bond
// prices P(t_k, T_j) of every path.
class RatePaths {
public:
    virtual ~RatePaths() = default;
    [[nodiscard]] virtual std::size_t n_paths() const = 0;
    [[nodiscard]] virtual const std::vector<double>& dates() const = 0;
    // 1 / N(t_k) on every path (length n_paths()). Throws std::invalid_argument for k out of range.
    [[nodiscard]] virtual std::span<const double> inv_numeraire(std::size_t k) const = 0;
    // P(t_k, T_j) for every path and the given maturities T_j >= t_k: out[j * n_paths() + p]. out.size() must be
    // maturities.size() * n_paths(). Throws std::invalid_argument for k out of range, a maturity before t_k or a wrong out size.
    virtual void zcb(std::size_t k, std::span<const double> maturities, std::span<double> out) const = 0;
};

} // namespace rvx::mc
