#pragma once
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/mc/path_model.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/lgm.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace rvx::mc {

// Model-level path generator with restart: fresh paths from time 0, and sub-paths started from the state of an outer path at one of its dates
// (the nested simulation of the Andersen-Broadie upper bound, lsm_upper.hpp). RatePaths itself cannot branch, so this interface lives one level up.
class PathGenerator {
public:
    virtual ~PathGenerator() = default;

    // Fresh paths from time 0 on `dates` (wraps simulate_lgm / simulate_cheyette with the generator's options).
    [[nodiscard]] virtual std::unique_ptr<RatePaths> simulate(std::vector<double> dates, std::size_t n_paths, std::uint64_t seed) const = 0;

    // n_inner paths that start at path p of `outer` at its date index k and run over `dates` (strictly increasing, all > outer.dates()[k]).
    // inv_numeraire of the result is RELATIVE: N(t_k) / N(t_j) on the inner path (1 at t_k), so the time-t_k value of a payoff X paid at t_j is the
    // inner average of inv_numeraire(j) * X; zcb(j, T) is the bond P(t_j, T) of the inner state. The inner paths are pseudo-random (mt19937_64 with
    // inverse-CDF normals) and seeded by a deterministic function of (seed, k, p), so the result depends neither on the thread count nor on the order
    // in which (k, p) pairs are evaluated. Uses the model stored in `outer`. Throws std::invalid_argument naming the input when `outer` was not
    // produced by this generator's model type, for k or p out of range, n_inner == 0 or dates empty / non-finite / not increasing / not after t_k.
    [[nodiscard]] virtual std::unique_ptr<RatePaths> branch(const RatePaths& outer, std::size_t k, std::size_t p, std::vector<double> dates,
                                                            std::size_t n_inner, std::uint64_t seed) const = 0;
};

// 1-factor LGM: x is a driftless Gaussian martingale with independent increments, so branching from x(t_k) is exact: x(t_j) = x(t_k) +
// sqrt(zeta(t_j) - zeta(t_k)) Z, and N(t_k) / N(t_j) comes from the model's numeraire N(t, x) = exp(H x + H^2 zeta / 2) / D(t).
class LgmGenerator final : public PathGenerator {
public:
    explicit LgmGenerator(model::LgmModel model, LgmSimOptions options = {});
    [[nodiscard]] std::unique_ptr<RatePaths> simulate(std::vector<double> dates, std::size_t n_paths, std::uint64_t seed) const override;
    [[nodiscard]] std::unique_ptr<RatePaths> branch(const RatePaths& outer, std::size_t k, std::size_t p, std::vector<double> dates,
                                                    std::size_t n_inner, std::uint64_t seed) const override;
    [[nodiscard]] const model::LgmModel& model() const noexcept { return model_; }
    [[nodiscard]] const LgmSimOptions& options() const noexcept { return options_; }

private:
    model::LgmModel model_;
    LgmSimOptions options_;
};

// 2-factor Cheyette: branches from the state (x_1, x_2, y_11, y_12, y_22) of the outer path at t_k with the Euler scheme of simulate_cheyette (same recursion,
// the uniform grid j / steps_per_year of the generator's options, lambda knots and the inner dates merged in), so a branched path is a genuine continuation
// of the discretised chain. The numeraire integral restarts at t_k: inv_numeraire(j) = P(0, t_j) / P(0, t_k) exp(-int_{t_k}^{t_j} (x_1 + x_2) dt)
// (trapezoid), which is N(t_k) / N(t_j) of the scheme.
class CheyetteGenerator final : public PathGenerator {
public:
    explicit CheyetteGenerator(model::CheyetteModel model, CheyetteSimOptions options = {});
    [[nodiscard]] std::unique_ptr<RatePaths> simulate(std::vector<double> dates, std::size_t n_paths, std::uint64_t seed) const override;
    [[nodiscard]] std::unique_ptr<RatePaths> branch(const RatePaths& outer, std::size_t k, std::size_t p, std::vector<double> dates,
                                                    std::size_t n_inner, std::uint64_t seed) const override;
    [[nodiscard]] const model::CheyetteModel& model() const noexcept { return model_; }
    [[nodiscard]] const CheyetteSimOptions& options() const noexcept { return options_; }

private:
    model::CheyetteModel model_;
    CheyetteSimOptions options_;
};

} // namespace rvx::mc
