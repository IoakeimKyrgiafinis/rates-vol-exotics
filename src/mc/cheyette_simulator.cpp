#include "rvx/mc/cheyette_simulator.hpp"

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

constexpr double kMergeTol = 1e-10; // grid points closer than this are merged
constexpr double kDateTol = 1e-9;   // a date is matched to a grid point within this
} // namespace

CheyettePaths::CheyettePaths(model::CheyetteModel model, std::vector<double> dates, std::size_t n_paths, std::size_t replicates)
    : model_(std::move(model)), dates_(std::move(dates)), n_paths_(n_paths), replicates_(replicates) {
    const std::size_t n = dates_.size() * n_paths_;
    x1_.assign(n, 0.0);
    x2_.assign(n, 0.0);
    y11_.assign(n, 0.0);
    y12_.assign(n, 0.0);
    y22_.assign(n, 0.0);
    inv_num_.assign(n, 0.0);
}

namespace {
template <class V>
std::span<const double> row(const V& v, std::size_t k, std::size_t nd, std::size_t np, const char* who) {
    if (k >= nd) throw std::invalid_argument(std::string(who) + ": date index out of range.");
    return {v.data() + k * np, np};
}
} // namespace

std::span<const double> CheyettePaths::x1(std::size_t k) const { return row(x1_, k, dates_.size(), n_paths_, "CheyettePaths::x1"); }
std::span<const double> CheyettePaths::x2(std::size_t k) const { return row(x2_, k, dates_.size(), n_paths_, "CheyettePaths::x2"); }
std::span<const double> CheyettePaths::y11(std::size_t k) const { return row(y11_, k, dates_.size(), n_paths_, "CheyettePaths::y11"); }
std::span<const double> CheyettePaths::y12(std::size_t k) const { return row(y12_, k, dates_.size(), n_paths_, "CheyettePaths::y12"); }
std::span<const double> CheyettePaths::y22(std::size_t k) const { return row(y22_, k, dates_.size(), n_paths_, "CheyettePaths::y22"); }
std::span<const double> CheyettePaths::inv_numeraire(std::size_t k) const {
    return row(inv_num_, k, dates_.size(), n_paths_, "CheyettePaths::inv_numeraire");
}

void CheyettePaths::zcb(std::size_t k, std::span<const double> maturities, std::span<double> out) const {
    if (k >= dates_.size()) throw std::invalid_argument("CheyettePaths::zcb: date index out of range.");
    if (out.size() != maturities.size() * n_paths_)
        throw std::invalid_argument("CheyettePaths::zcb: out must have maturities.size() * n_paths() entries.");
    const double t = dates_[k];
    const double dt0 = model_.curve().df(t);
    const std::size_t off = k * n_paths_;
    for (std::size_t j = 0; j < maturities.size(); ++j) {
        const double T = maturities[j];
        if (!std::isfinite(T) || T < t - 1e-12)
            throw std::invalid_argument("CheyettePaths::zcb: maturities[" + std::to_string(j) + "] must be finite and >= the date t_k.");
        const auto g = model_.G(t, std::max(T, t));
        const double g1 = g[0], g2 = g[1];
        const double pre = model_.curve().df(T) / dt0;
        const double h11 = 0.5 * g1 * g1, h12 = g1 * g2, h22 = 0.5 * g2 * g2;
        double* o = out.data() + j * n_paths_;
        for (std::size_t p = 0; p < n_paths_; ++p)
            o[p] = pre * std::exp(-g1 * x1_[off + p] - g2 * x2_[off + p] - h11 * y11_[off + p] - h12 * y12_[off + p] - h22 * y22_[off + p]);
    }
}

CheyettePaths simulate_cheyette(const model::CheyetteModel& model, std::vector<double> dates, std::size_t n_paths, std::uint64_t seed,
                                const CheyetteSimOptions& cfg) {
    if (dates.empty()) throw std::invalid_argument("simulate_cheyette: dates must not be empty.");
    for (std::size_t k = 0; k < dates.size(); ++k) {
        if (!std::isfinite(dates[k]) || !(dates[k] > 0.0))
            throw std::invalid_argument("simulate_cheyette: dates[" + std::to_string(k) + "] must be finite and > 0.");
        if (k > 0 && !(dates[k] > dates[k - 1] + kDateTol))
            throw std::invalid_argument("simulate_cheyette: dates must be strictly increasing, by more than 1e-9 (index " + std::to_string(k) + ").");
    }
    if (n_paths == 0) throw std::invalid_argument("simulate_cheyette: n_paths must be > 0.");
    if (cfg.block_size == 0) throw std::invalid_argument("simulate_cheyette: block_size must be > 0.");
    if (cfg.antithetic && (n_paths % 2 != 0 || cfg.block_size % 2 != 0))
        throw std::invalid_argument("simulate_cheyette: antithetic sampling needs even n_paths and block_size.");
    if (cfg.n_threads < 0) throw std::invalid_argument("simulate_cheyette: n_threads must be >= 0.");
    if (!std::isfinite(cfg.steps_per_year) || !(cfg.steps_per_year > 0.0))
        throw std::invalid_argument("simulate_cheyette: steps_per_year must be finite and > 0.");
    const std::size_t n_rep = cfg.rqmc_replicates;
    if (n_rep == 0) throw std::invalid_argument("simulate_cheyette: rqmc_replicates must be >= 1.");
    if (n_rep > 1) {
        if (cfg.rng != RngKind::Sobol) throw std::invalid_argument("simulate_cheyette: rqmc_replicates > 1 needs RngKind::Sobol.");
        if (n_paths % n_rep != 0) throw std::invalid_argument("simulate_cheyette: n_paths must be a multiple of rqmc_replicates.");
        if (cfg.antithetic && (n_paths / n_rep) % 2 != 0)
            throw std::invalid_argument("simulate_cheyette: antithetic sampling needs an even number of paths per replicate.");
    }

    // time grid: union of the dates, the uniform grid and the lambda knots in (0, last date]
    const double last = dates.back();
    std::vector<double> pts(dates.begin(), dates.end());
    for (double j = 1.0; j / cfg.steps_per_year < last - kMergeTol; j += 1.0) pts.push_back(j / cfg.steps_per_year);
    for (double kn : model.params().knots)
        if (kn < last - kMergeTol) pts.push_back(kn);
    std::sort(pts.begin(), pts.end());
    std::vector<double> grid;
    grid.reserve(pts.size());
    for (double t : pts)
        if (grid.empty() || t - grid.back() > kMergeTol) grid.push_back(t);
    const std::size_t ns = grid.size();
    const std::size_t nd = dates.size();

    // step a ends at grid[a]; date_step[k] = the step ending at date k
    std::vector<std::size_t> date_step(nd);
    std::vector<long> date_of_step(ns, -1);
    for (std::size_t k = 0; k < nd; ++k) {
        const auto it = std::lower_bound(grid.begin(), grid.end(), dates[k] - kDateTol);
        if (it == grid.end() || std::abs(*it - dates[k]) > kDateTol) throw std::logic_error("simulate_cheyette: internal time grid error.");
        date_step[k] = static_cast<std::size_t>(it - grid.begin());
        date_of_step[date_step[k]] = static_cast<long>(k);
    }

    // per-step constants
    const auto& prm = model.params();
    const double k1 = prm.kappa1, k2 = prm.kappa2, rho = prm.rho, cc = prm.c, srho = std::sqrt(1.0 - rho * rho);
    std::vector<double> dt(ns), sdt(ns), lam(ns), e11(ns), e12(ns), e22(ns), m11(ns), m12(ns), m22(ns);
    {
        double prev = 0.0;
        for (std::size_t a = 0; a < ns; ++a) {
            dt[a] = grid[a] - prev;
            sdt[a] = std::sqrt(dt[a]);
            lam[a] = model.lambda(0.5 * (prev + grid[a]));
            m11[a] = dt[a] * model::exp_decay_ratio(2.0 * k1 * dt[a]); // y' = e y + (phi lambda)^2 (A_ij m_ij), exact for a frozen sigma
            m12[a] = dt[a] * model::exp_decay_ratio((k1 + k2) * dt[a]);
            m22[a] = dt[a] * model::exp_decay_ratio(2.0 * k2 * dt[a]);
            e11[a] = std::exp(-2.0 * k1 * dt[a]);
            e12[a] = std::exp(-(k1 + k2) * dt[a]);
            e22[a] = std::exp(-2.0 * k2 * dt[a]);
            prev = grid[a];
        }
    }
    std::vector<double> p0(nd);
    for (std::size_t k = 0; k < nd; ++k) p0[k] = model.curve().df(dates[k]);

    CheyettePaths out(model, std::move(dates), n_paths, n_rep);
    out.n_steps_ = ns;
    const std::size_t np = n_paths;
    const std::size_t group = np / n_rep;
    const std::size_t blocks_per_group = (group + cfg.block_size - 1) / cfg.block_size;
    const std::size_t n_blocks = n_rep * blocks_per_group;
    const std::uint64_t sobol_shift_seed = splitmix64(seed) | 1u; // never 0: always shifted
    const std::size_t dims = 2 * ns;
    const bool use_sobol = cfg.rng == RngKind::Sobol;
    std::vector<math::SobolSequence> templates; // one shifted sequence per replicate group; blocks copy and skip
    std::optional<math::BrownianBridge> bridge; // over the whole time grid, one per factor
    if (use_sobol) {
        templates.reserve(n_rep);
        for (std::size_t rep = 0; rep < n_rep; ++rep) {
            const std::uint64_t shift_seed =
                rep == 0 ? sobol_shift_seed : (splitmix64(sobol_shift_seed ^ splitmix64(0xA11CE000ull + rep)) | 1u);
            templates.emplace_back(dims, shift_seed);
        }
        bridge.emplace(grid);
    }
    std::vector<std::size_t> block_hits(n_blocks, 0);

    const double bsk = prm.b, phi_min = prm.phi_min;

#ifdef _OPENMP
    const int n_threads = cfg.n_threads > 0 ? cfg.n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t bi = 0; bi < static_cast<std::ptrdiff_t>(n_blocks); ++bi) {
        const auto b = static_cast<std::size_t>(bi);
        const std::size_t rep = b / blocks_per_group;
        const std::size_t group_start = rep * group;
        const std::size_t p0i = group_start + (b % blocks_per_group) * cfg.block_size;
        const std::size_t p1i = std::min(group_start + group, p0i + cfg.block_size);
        const std::size_t bsz = p1i - p0i;
        const std::size_t n_base = cfg.antithetic ? (bsz + 1) / 2 : bsz;

        // z[(2a + f) * bsz + q]: normal of factor f at step a on path q of the block
        std::vector<double> z(2 * ns * bsz);
        {
            auto put = [&](std::size_t j, std::size_t a, std::size_t f, double v) {
                if (cfg.antithetic) {
                    z[(2 * a + f) * bsz + 2 * j] = v;
                    if (2 * j + 1 < bsz) z[(2 * a + f) * bsz + 2 * j + 1] = -v;
                } else {
                    z[(2 * a + f) * bsz + j] = v;
                }
            };
            if (cfg.rng == RngKind::Pseudo) {
                std::mt19937_64 rng(splitmix64(seed ^ splitmix64(0xB10C0000ull + b)));
                constexpr double kScale = 1.0 / 9007199254740992.0; // 2^-53
                for (std::size_t j = 0; j < n_base; ++j)
                    for (std::size_t a = 0; a < ns; ++a)
                        for (std::size_t f = 0; f < 2; ++f)
                            put(j, a, f, math::inv_norm_cdf((static_cast<double>(rng() >> 11) + 0.5) * kScale));
            } else {
                math::SobolSequence seq = templates[rep];
                const std::size_t local0 = p0i - group_start;
                seq.skip_to(cfg.antithetic ? local0 / 2 : local0);
                std::vector<double> u(dims), zin1(ns), zin2(ns), zo1(ns), zo2(ns);

                for (std::size_t j = 0; j < n_base; ++j) {
                    seq.next(u);
                    for (std::size_t a = 0; a < ns; ++a) {
                        zin1[a] = math::inv_norm_cdf(u[2 * a]);
                        zin2[a] = math::inv_norm_cdf(u[2 * a + 1]);
                    }
                    bridge->transform(zin1, zo1);
                    bridge->transform(zin2, zo2);
                    for (std::size_t a = 0; a < ns; ++a) {
                        put(j, a, 0, zo1[a]);
                        put(j, a, 1, zo2[a]);
                    }
                }
            }
        }

        std::vector<double> x1(bsz, 0.0), x2(bsz, 0.0), y11(bsz, 0.0), y12(bsz, 0.0), y22(bsz, 0.0), integ(bsz, 0.0);
        std::size_t hits = 0;
        for (std::size_t a = 0; a < ns; ++a) {
            const double* za = z.data() + (2 * a) * bsz;
            const double* zb = z.data() + (2 * a + 1) * bsz;
            const double dta = dt[a], sq = sdt[a], la = lam[a];
            const double la2 = la * la;
            for (std::size_t q = 0; q < bsz; ++q) {
                const double raw = 1.0 + bsk * (x1[q] + x2[q]);
                const double ph = raw > phi_min ? raw : phi_min;
                hits += raw < phi_min ? 1u : 0u;
                const double f1 = ph * la * sq;
                const double c1 = za[q], c2 = rho * za[q] + srho * zb[q];
                const double xn1 = x1[q] + (y11[q] + y12[q] - k1 * x1[q]) * dta + f1 * c1;
                const double xn2 = x2[q] + (y12[q] + y22[q] - k2 * x2[q]) * dta + f1 * cc * c2;
                const double var = ph * ph * la2;
                y11[q] = e11[a] * y11[q] + var * m11[a];
                y12[q] = e12[a] * y12[q] + var * cc * rho * m12[a];
                y22[q] = e22[a] * y22[q] + var * cc * cc * m22[a];
                integ[q] += (x1[q] + x2[q] + xn1 + xn2) * 0.5 * dta;
                x1[q] = xn1;
                x2[q] = xn2;
            }
            const long k = date_of_step[a];
            if (k >= 0) {
                const std::size_t off = static_cast<std::size_t>(k) * np + p0i;
                for (std::size_t q = 0; q < bsz; ++q) {
                    out.x1_[off + q] = x1[q];
                    out.x2_[off + q] = x2[q];
                    out.y11_[off + q] = y11[q];
                    out.y12_[off + q] = y12[q];
                    out.y22_[off + q] = y22[q];
                    out.inv_num_[off + q] = p0[static_cast<std::size_t>(k)] * std::exp(-integ[q]);
                }
            }
        }
        block_hits[b] = hits;
    }
    for (std::size_t h : block_hits) out.floor_hits_ += h;
    return out;
}

} // namespace rvx::mc
