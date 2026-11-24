#pragma once
#include "rvx/mc/lgm_simulator.hpp" // RngKind
#include "rvx/mc/path_model.hpp"
#include "rvx/model/cheyette.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rvx::mc {

class CheyetteGenerator; // path_generator.hpp: builds branched sub-paths (friend of CheyettePaths)

struct CheyetteSimOptions {
    RngKind rng{RngKind::Sobol};
    bool antithetic{false};           // pairs of paths (2q, 2q+1) with opposite normals (needs even block_size and n_paths)
    std::size_t block_size{256};      // paths per RNG block: the seed unit, so results do not depend on the thread count
    int n_threads{0};                 // 0 = the OpenMP default
    std::size_t rqmc_replicates{1};   // Sobol only: contiguous groups of n_paths / replicates paths, each with an independent digital shift
    double steps_per_year{24.0};      // uniform Euler grid; the time grid is the union of it, the simulation dates and the lambda knots
};

// Euler simulation of the 2-factor Cheyette model (cheyette.hpp). The time grid is the sorted union of the simulation dates, the uniform
// grid j / steps_per_year up to the last date and the lambda knots inside (0, last date], so that lambda is constant on every step
// (the lambda of a step is read at its midpoint). Per step dt from (x, y), Z two standard normals, sig = sigma_r(t_n, x_n) (left point):
//   x_{n+1} = x_n + (y_n 1 - kappa x_n) dt + sig sqrt(dt) Z
//   y_{n+1} = exp(-kappa dt) y_n exp(-kappa dt) + (sig sig^T)_ij (1 - exp(-(k_i + k_j) dt)) / (k_i + k_j)
//             (exact for the linear part with frozen sig; keeps y symmetric positive semi-definite: Schur product of PSD matrices)
//   I_{n+1} = I_n + (1^T x_n + 1^T x_{n+1}) dt / 2,   inv_numeraire(t) = P(0, t) exp(-I(t)).
// Storage is date-major at the simulation dates only: x_1, x_2, y_11, y_12, y_22, inv_numeraire (accessors below; the Bermudan
// regressors of Phase 4 can use x and y). zcb() uses the bond formula P(t, T | x, y).
//
// Randomness: pseudo (one mt19937_64 stream per path block, inverse-CDF normals) or Sobol with a Brownian bridge per factor over the
// whole time grid (Sobol dimensions 2a, 2a + 1 feed the bridge nodes a of factors 1 and 2, so the coarse bridge nodes of both factors get
// the best-distributed coordinates) with a random digital shift per replicate group. Seeding is per path block, so any thread count gives
// bit-identical results.
class CheyettePaths final : public RatePaths {
public:
    [[nodiscard]] std::size_t n_paths() const override { return n_paths_; }
    [[nodiscard]] const std::vector<double>& dates() const override { return dates_; }
    [[nodiscard]] std::span<const double> inv_numeraire(std::size_t k) const override;
    void zcb(std::size_t k, std::span<const double> maturities, std::span<double> out) const override;

    // The simulated state at date k (length n_paths()).
    [[nodiscard]] std::span<const double> x1(std::size_t k) const;
    [[nodiscard]] std::span<const double> x2(std::size_t k) const;
    [[nodiscard]] std::span<const double> y11(std::size_t k) const;
    [[nodiscard]] std::span<const double> y12(std::size_t k) const;
    [[nodiscard]] std::span<const double> y22(std::size_t k) const;
    [[nodiscard]] const model::CheyetteModel& model() const noexcept { return model_; }
    [[nodiscard]] std::size_t n_replicates() const noexcept { return replicates_; }
    // Number of time steps and the number of (path, step) pairs where the phi floor was active (phi = phi_min).
    [[nodiscard]] std::size_t n_steps() const noexcept { return n_steps_; }
    [[nodiscard]] std::size_t phi_floor_hits() const noexcept { return floor_hits_; }

private:
    friend class CheyetteGenerator; // Phase 4: sub-paths branched from an outer path's state fill the state arrays directly
    friend CheyettePaths simulate_cheyette(const model::CheyetteModel&, std::vector<double>, std::size_t, std::uint64_t,
                                           const CheyetteSimOptions&);
    CheyettePaths(model::CheyetteModel model, std::vector<double> dates, std::size_t n_paths, std::size_t replicates);

    model::CheyetteModel model_;
    std::vector<double> dates_;
    std::size_t n_paths_{};
    std::size_t replicates_{1};
    std::size_t n_steps_{};
    std::size_t floor_hits_{};
    std::vector<double> x1_, x2_, y11_, y12_, y22_, inv_num_; // [k * n_paths_ + p]
};

// Throws std::invalid_argument naming the input: empty / non-finite / non-positive / non-increasing dates, n_paths == 0, block_size == 0,
// odd n_paths or block_size with antithetics, n_threads < 0, rqmc_replicates == 0, rqmc_replicates > 1 without Sobol or not dividing
// n_paths (or leaving an odd group with antithetics), steps_per_year not finite or <= 0.
[[nodiscard]] CheyettePaths simulate_cheyette(const model::CheyetteModel& model, std::vector<double> dates, std::size_t n_paths,
                                              std::uint64_t seed, const CheyetteSimOptions& options = {});

} // namespace rvx::mc
