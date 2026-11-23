#include "rvx/mc/lgm_simulator.hpp"

#include "rvx/math/brownian_bridge.hpp"
#include "rvx/math/normal.hpp"
#include "rvx/math/sobol.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rvx::mc {

namespace {
std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
} // namespace

LgmPaths::LgmPaths(model::LgmModel model, std::vector<double> dates, std::size_t n_paths, std::size_t replicates)
    : model_(std::move(model)), dates_(std::move(dates)), n_paths_(n_paths), replicates_(replicates) {
    x_.assign(dates_.size() * n_paths_, 0.0);
    inv_num_.assign(dates_.size() * n_paths_, 0.0);
}

std::span<const double> LgmPaths::x(std::size_t k) const {
    if (k >= dates_.size()) throw std::invalid_argument("LgmPaths::x: date index out of range.");
    return {x_.data() + k * n_paths_, n_paths_};
}

std::span<const double> LgmPaths::inv_numeraire(std::size_t k) const {
    if (k >= dates_.size()) throw std::invalid_argument("LgmPaths::inv_numeraire: date index out of range.");
    return {inv_num_.data() + k * n_paths_, n_paths_};
}

void LgmPaths::zcb(std::size_t k, std::span<const double> maturities, std::span<double> out) const {
    if (k >= dates_.size()) throw std::invalid_argument("LgmPaths::zcb: date index out of range.");
    if (out.size() != maturities.size() * n_paths_)
        throw std::invalid_argument("LgmPaths::zcb: out must have maturities.size() * n_paths() entries.");
    const double t = dates_[k];
    const double* xs = x_.data() + k * n_paths_;
    for (std::size_t j = 0; j < maturities.size(); ++j) {
        const double T = maturities[j];
        if (!std::isfinite(T) || T < t - 1e-12)
            throw std::invalid_argument("LgmPaths::zcb: maturities[" + std::to_string(j) + "] must be finite and >= the date t_k.");
        const model::LgmZcbCoeffs c = model_.zcb_coeffs(t, std::max(T, t));
        double* o = out.data() + j * n_paths_;
        for (std::size_t p = 0; p < n_paths_; ++p) o[p] = std::exp(c.log_a - c.b * xs[p]);
    }
}

LgmPaths simulate_lgm(const model::LgmModel& model, std::vector<double> dates, std::size_t n_paths, std::uint64_t seed,
                      const LgmSimOptions& cfg) {
    if (dates.empty()) throw std::invalid_argument("simulate_lgm: dates must not be empty.");
    for (std::size_t k = 0; k < dates.size(); ++k) {
        if (!std::isfinite(dates[k]) || !(dates[k] > 0.0))
            throw std::invalid_argument("simulate_lgm: dates[" + std::to_string(k) + "] must be finite and > 0.");
        if (k > 0 && !(dates[k] > dates[k - 1]))
            throw std::invalid_argument("simulate_lgm: dates must be strictly increasing (index " + std::to_string(k) + ").");
    }
    if (n_paths == 0) throw std::invalid_argument("simulate_lgm: n_paths must be > 0.");
    if (cfg.block_size == 0) throw std::invalid_argument("simulate_lgm: block_size must be > 0.");
    if (cfg.antithetic && (n_paths % 2 != 0 || cfg.block_size % 2 != 0))
        throw std::invalid_argument("simulate_lgm: antithetic sampling needs even n_paths and block_size.");
    if (cfg.n_threads < 0) throw std::invalid_argument("simulate_lgm: n_threads must be >= 0.");
    const std::size_t n_rep = cfg.rqmc_replicates;
    if (n_rep == 0) throw std::invalid_argument("simulate_lgm: rqmc_replicates must be >= 1.");
    if (n_rep > 1) {
        if (cfg.rng != RngKind::Sobol) throw std::invalid_argument("simulate_lgm: rqmc_replicates > 1 needs RngKind::Sobol.");
        if (n_paths % n_rep != 0) throw std::invalid_argument("simulate_lgm: n_paths must be a multiple of rqmc_replicates.");
        if (cfg.antithetic && (n_paths / n_rep) % 2 != 0)
            throw std::invalid_argument("simulate_lgm: antithetic sampling needs an even number of paths per replicate.");
    }

    const std::size_t nd = dates.size();
    // zeta clock, per-date deterministic parts and the steps that carry variance.
    std::vector<double> zeta(nd), dz_sd(nd, 0.0), log_d(nd), hh(nd), half_h2z(nd);
    std::vector<std::size_t> active; // date indices with dzeta > 0
    std::vector<double> clock;       // zeta at the active dates (strictly increasing, > 0)
    double prev = 0.0;
    for (std::size_t k = 0; k < nd; ++k) {
        zeta[k] = model.zeta(dates[k]);
        const double dz = zeta[k] - prev;
        if (dz > 0.0) {
            dz_sd[k] = std::sqrt(dz);
            active.push_back(k);
            clock.push_back(zeta[k]);
        }
        prev = zeta[k];
        log_d[k] = model.curve().log_df(dates[k]);
        hh[k] = model.H(dates[k]);
        half_h2z[k] = 0.5 * hh[k] * hh[k] * zeta[k];
    }
    const std::size_t na = active.size();
    std::vector<std::size_t> step_of(nd, 0); // position of date k among the active steps
    for (std::size_t a = 0; a < na; ++a) step_of[active[a]] = a;

    LgmPaths out(model, std::move(dates), n_paths, n_rep);
    const std::size_t np = n_paths;
    const std::size_t group = np / n_rep;
    const std::size_t blocks_per_group = (group + cfg.block_size - 1) / cfg.block_size;
    const std::size_t n_blocks = n_rep * blocks_per_group;
    const std::uint64_t sobol_shift_seed = splitmix64(seed) | 1u; // never 0: always shifted
    const bool use_sobol = cfg.rng == RngKind::Sobol && na > 0;
    std::optional<math::BrownianBridge> bridge; // on the zeta clock of the active steps
    if (use_sobol) bridge.emplace(clock);

#ifdef _OPENMP
    const int n_threads = cfg.n_threads > 0 ? cfg.n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t bi = 0; bi < static_cast<std::ptrdiff_t>(n_blocks); ++bi) {
        const auto b = static_cast<std::size_t>(bi);
        const std::size_t rep = b / blocks_per_group;
        const std::size_t group_start = rep * group;
        const std::size_t p0 = group_start + (b % blocks_per_group) * cfg.block_size;
        const std::size_t p1 = std::min(group_start + group, p0 + cfg.block_size);
        const std::size_t bsz = p1 - p0;
        const std::size_t n_base = cfg.antithetic ? (bsz + 1) / 2 : bsz;

        // z[j * na + a]: normal of base draw j for active step a.
        std::vector<double> z(n_base * na);
        if (na > 0) {
            if (cfg.rng == RngKind::Pseudo) {
                std::mt19937_64 rng(splitmix64(seed ^ splitmix64(0xB10C0000ull + b)));
                constexpr double kScale = 1.0 / 9007199254740992.0; // 2^-53
                for (double& v : z) v = math::inv_norm_cdf((static_cast<double>(rng() >> 11) + 0.5) * kScale);
            } else {
                const std::uint64_t shift_seed =
                    rep == 0 ? sobol_shift_seed : (splitmix64(sobol_shift_seed ^ splitmix64(0xA11CE000ull + rep)) | 1u);
                math::SobolSequence seq(na, shift_seed);
                const std::size_t local0 = p0 - group_start;
                seq.skip_to(cfg.antithetic ? local0 / 2 : local0);
                std::vector<double> u(na), zin(na), zout(na);
                for (std::size_t j = 0; j < n_base; ++j) {
                    seq.next(u);
                    for (std::size_t a = 0; a < na; ++a) zin[a] = math::inv_norm_cdf(u[a]);
                    bridge->transform(zin, zout);
                    for (std::size_t a = 0; a < na; ++a) z[j * na + a] = zout[a];
                }
            }
        }

        std::vector<double> xs(bsz, 0.0);
        for (std::size_t k = 0; k < nd; ++k) {
            double* xr = out.x_.data() + k * np + p0;
            double* ir = out.inv_num_.data() + k * np + p0;
            const bool has_step = dz_sd[k] > 0.0;
            const std::size_t a = step_of[k];
            for (std::size_t q = 0; q < bsz; ++q) {
                if (has_step) {
                    const std::size_t j = cfg.antithetic ? q / 2 : q;
                    const double sign = (cfg.antithetic && (q & 1u)) ? -1.0 : 1.0;
                    xs[q] += dz_sd[k] * sign * z[j * na + a];
                }
                xr[q] = xs[q];
                ir[q] = std::exp(log_d[k] - hh[k] * xs[q] - half_h2z[k]);
            }
        }
    }
    return out;
}

} // namespace rvx::mc
