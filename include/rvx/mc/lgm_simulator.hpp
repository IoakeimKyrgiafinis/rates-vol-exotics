#pragma once
#include "rvx/mc/path_model.hpp"
#include "rvx/model/lgm.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rvx::mc {

class LgmGenerator; // path_generator.hpp: builds branched sub-paths (friend of LgmPaths)

enum class RngKind {
    Pseudo, // std::mt19937_64 per path block, inverse-CDF normals
    Sobol   // Sobol + Brownian bridge (on the zeta clock) with a random digital shift per replicate
};

struct LgmSimOptions {
    RngKind rng{RngKind::Sobol};
    bool antithetic{false};              // pairs of paths (2q, 2q+1) with opposite normals (needs even block_size and n_paths)
    std::size_t block_size{256};         // paths per RNG block: the seed unit, so results do not depend on the thread count
    int n_threads{0};                    // 0 = the OpenMP default
    std::size_t rqmc_replicates{1};      // Sobol only: the paths are split into this many contiguous groups of n_paths / replicates,
                                         // each with an independent digital shift (a group is an independent unbiased estimate)
};

// Exact simulation of the LGM state: x(t_k) = x(t_{k-1}) + sqrt(zeta(t_k) - zeta(t_{k-1})) Z_k (the increments of a driftless
// Gaussian martingale are independent N(0, dzeta); no discretisation error). With Sobol points the normals of one path
// are built by a Brownian bridge on the clock zeta (larger variance increments get the best-distributed coordinates);
// steps with dzeta = 0 consume no dimension. Storage is date-major: x(k)[p].
//
// Seeding: block b of the paths (block_size paths, or the replicate group's tail) gets its own mt19937_64 stream (seed, b) or its
// own slice of the shifted Sobol sequence of its replicate group, so any thread count gives identical results.
class LgmPaths final : public RatePaths {
public:
    [[nodiscard]] std::size_t n_paths() const override { return n_paths_; }
    [[nodiscard]] const std::vector<double>& dates() const override { return dates_; }
    [[nodiscard]] std::span<const double> inv_numeraire(std::size_t k) const override;
    void zcb(std::size_t k, std::span<const double> maturities, std::span<double> out) const override;

    // The simulated state at date k (length n_paths()).
    [[nodiscard]] std::span<const double> x(std::size_t k) const;
    [[nodiscard]] const model::LgmModel& model() const noexcept { return model_; }
    [[nodiscard]] std::size_t n_replicates() const noexcept { return replicates_; }

private:
    friend class LgmGenerator; // Phase 4: sub-paths branched from an outer path's state fill x_ / inv_num_ directly
    friend LgmPaths simulate_lgm(const model::LgmModel&, std::vector<double>, std::size_t, std::uint64_t, const LgmSimOptions&);
    LgmPaths(model::LgmModel model, std::vector<double> dates, std::size_t n_paths, std::size_t replicates);

    model::LgmModel model_;
    std::vector<double> dates_;
    std::size_t n_paths_{};
    std::size_t replicates_{1};
    std::vector<double> x_;        // x_[k * n_paths_ + p]
    std::vector<double> inv_num_;  // 1 / N(t_k, x), same layout
};

// Throws std::invalid_argument naming the input: empty / non-finite / non-positive / non-increasing dates, n_paths == 0,
// block_size == 0, odd n_paths or block_size with antithetics, n_threads < 0, rqmc_replicates == 0, rqmc_replicates > 1 without
// Sobol or not dividing n_paths (or leaving an odd group with antithetics).
[[nodiscard]] LgmPaths simulate_lgm(const model::LgmModel& model, std::vector<double> dates, std::size_t n_paths, std::uint64_t seed,
                                    const LgmSimOptions& options = {});

} // namespace rvx::mc
