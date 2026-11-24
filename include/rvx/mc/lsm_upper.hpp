#pragma once
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/path_generator.hpp"

#include <cstddef>
#include <cstdint>

namespace rvx::mc {

// Andersen-Broadie (2004) dual upper bound for the Bermudan swaption, built from the frozen Longstaff-Schwartz exercise rule and nested simulation.
//
// Outer paths: `n_outer` fresh paths from the generator on the exercise dates t_0 < ... < t_{K-1}. With Z_k = inv_numeraire(k) max(h_k, 0) the deflated
// exercise value on an outer path, and C_k the deflated value of FOLLOWING THE RULE from the later dates k+1, ..., K-1, estimated as the average over `n_inner`
// paths branched at (k, p) of the deflated cash flow of the rule (C_{K-1} = 0), define the deflated policy value
//     L_k = Z_k if the rule exercises at k on this path, else C_k.
// Its martingale part is pi_0 = 0, pi_k = pi_{k-1} + (L_k - C_{k-1}): C_{k-1} is E_{k-1}[L_k] both when the rule continues at k-1 (tower property: L_{k-1} = C_{k-1})
// and when it exercises there (C_{k-1} is then the value of waiting one more date and following the rule), so one nested simulation per node (k, p), k < K-1,
// serves both roles (the "exercise now" shortcut: no sub-sub-simulation is ever needed). The dual value of the path is D = max_k (Z_k - pi_k) and, with L_0 the
// policy value at the first exercise date on the same path (a control variate: E[L_0] is the value of the policy, estimated unbiasedly by `low` on the independent
// pricing set),
//     upper = low + mean_p G_p,      duality gap per path  G_p = D_p - L_0(p).
// With a single exercise date the rule is exact and G_p is 0 on every path.
//
// Bias: conditionally on an outer path the inner averages are unbiased, so the estimated martingale is a martingale in expectation and the estimate of E[D] is
// biased UPWARD by Jensen's inequality (the max of noisy terms); the bias shrinks like 1 / sqrt(n_inner). A finite n_inner therefore keeps the bound valid (up
// to MC error) but loose: `gap` includes this bias. Standard error of the gap: sample s.d. of G_p over the outer paths / sqrt(n_outer), which treats them as
// independent (use pseudo-random outer paths in the generator, or accept a conservative figure for a single Sobol replicate).
struct LsmUpperOptions {
    std::size_t n_outer{500};
    std::size_t n_inner{200};
    int n_threads{0}; // 0 = the OpenMP default; the result is bit-identical for any thread count (outer path p and node (k, p) are seeded individually)
};

struct LsmUpperResult {
    double upper{}, upper_se{};  // low + gap (notional included); s.e. = sqrt(low_se^2 + gap_se^2)
    double low{}, low_se{};      // the lower bound it was built on (LsmResult::low)
    double gap{}, gap_se{};      // mean duality gap and its standard error over the outer paths
    double outer_policy_value{}, outer_policy_value_se{}; // mean of L_0 on the outer paths (an independent estimate of the policy value; ~ low)
    std::size_t n_outer{}, n_inner{};
};

// Throws std::invalid_argument naming the input: n_outer == 0, n_inner == 0, n_threads < 0, a rule without exercise dates.
// The outer paths are generator.simulate(exercise_times, n_outer, seed); the node (k, p) uses the inner seed derived from `seed`.
[[nodiscard]] LsmUpperResult lsm_upper_bound(const LsmResult& lower, const PathGenerator& generator, std::uint64_t seed, const LsmUpperOptions& options = {});

} // namespace rvx::mc
