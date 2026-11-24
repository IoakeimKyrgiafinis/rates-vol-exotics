#include "rvx/mc/lsm_upper.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rvx::mc {

LsmUpperResult lsm_upper_bound(const LsmResult& lower, const PathGenerator& generator, std::uint64_t seed, const LsmUpperOptions& options) {
    const LsmRule& rule = lower.rule;
    const std::size_t K = rule.n_exercises();
    if (K == 0) throw std::invalid_argument("lsm_upper_bound: the rule has no exercise dates (use the result of lsm_price).");
    if (options.n_outer == 0) throw std::invalid_argument("lsm_upper_bound: n_outer must be > 0.");
    if (options.n_inner == 0) throw std::invalid_argument("lsm_upper_bound: n_inner must be > 0.");
    if (options.n_threads < 0) throw std::invalid_argument("lsm_upper_bound: n_threads must be >= 0.");

    const std::vector<double>& times = rule.bermudan().exercise_times;
    const std::size_t n_outer = options.n_outer, n_inner = options.n_inner;
    const std::unique_ptr<RatePaths> outer = generator.simulate(times, n_outer, seed);
    const std::vector<std::size_t> idx = rule.date_indices(*outer);

    // features of every outer node, computed once per exercise date
    std::vector<LsmFeatures> feat(K);
    for (std::size_t k = 0; k < K; ++k) feat[k] = rule.features(*outer, k, idx[k]);

    std::vector<double> gap(n_outer, 0.0), l0(n_outer, 0.0);
    std::exception_ptr error;

#ifdef _OPENMP
    const int n_threads = options.n_threads > 0 ? options.n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t pi_ = 0; pi_ < static_cast<std::ptrdiff_t>(n_outer); ++pi_) {
        const auto p = static_cast<std::size_t>(pi_);
        try {
            double pi = 0.0, c_prev = 0.0, l_first = 0.0, best = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                const double inv = outer->inv_numeraire(idx[k])[p];
                const LsmFeatures& f = feat[k];
                const double h = f.h[p];
                const double z = inv * std::max(h, 0.0);
                double c = 0.0; // deflated value of following the rule from the dates after k
                if (k + 1 < K) {
                    const std::vector<double> inner_dates(times.begin() + static_cast<std::ptrdiff_t>(k) + 1, times.end());
                    const std::unique_ptr<RatePaths> inner = generator.branch(*outer, idx[k], p, inner_dates, n_inner, seed);
                    const std::vector<double> cf = rule.cash_flows(*inner, k + 1);
                    double s = 0.0;
                    for (double v : cf) s += v;
                    c = inv * s / static_cast<double>(n_inner);
                }
                const bool ex = rule.exercise(k, h, f.S[p], f.A[p], f.r.empty() ? 0.0 : f.r[p]);
                const double l = ex ? z : c;
                if (k == 0) l_first = l;
                else pi += l - c_prev;
                best = std::max(best, z - pi);
                c_prev = c;
            }
            gap[p] = best - l_first;
            l0[p] = l_first;
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(rvx_lsm_upper_error)
#endif
            {
                if (!error) error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);

    const MeanSe g = mean_and_se(gap, 1);
    const MeanSe l = mean_and_se(l0, 1);
    LsmUpperResult res;
    res.low = lower.low;
    res.low_se = lower.low_se;
    res.gap = g.mean;
    res.gap_se = g.se;
    res.upper = lower.low + g.mean;
    res.upper_se = std::sqrt(lower.low_se * lower.low_se + g.se * g.se);
    res.outer_policy_value = l.mean;
    res.outer_policy_value_se = l.se;
    res.n_outer = n_outer;
    res.n_inner = n_inner;
    return res;
}

} // namespace rvx::mc
