#include "rvx/mc/path_generator.hpp"

#include "rvx/math/normal.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

namespace rvx::mc {

namespace {
std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Seed of the inner stream of the branch (k, p): a pure function of (seed, k, p).
std::uint64_t branch_seed(std::uint64_t seed, std::size_t k, std::size_t p) {
    std::uint64_t s = splitmix64(seed ^ 0xBA5E5EED00000000ull);
    s = splitmix64(s ^ (static_cast<std::uint64_t>(k) + 1u));
    s = splitmix64(s ^ (static_cast<std::uint64_t>(p) + 0x100000001ull));
    return s;
}

constexpr double kTwoM53 = 1.0 / 9007199254740992.0; // 2^-53
constexpr double kMergeTol = 1e-10;                  // grid points closer than this are merged (as in simulate_cheyette)
constexpr double kDateTol = 1e-9;                    // a date is matched to a grid point within this (as in simulate_cheyette)

double next_normal(std::mt19937_64& rng) { return math::inv_norm_cdf((static_cast<double>(rng() >> 11) + 0.5) * kTwoM53); }

// Common argument checks of branch(); `min_gap` is how far the first date must lie beyond t_k.
void check_branch_args(const char* who, const RatePaths& outer, std::size_t k, std::size_t p, const std::vector<double>& dates, std::size_t n_inner,
                       double min_gap) {
    const std::string w(who);
    if (k >= outer.dates().size()) throw std::invalid_argument(w + ": k (date index of the branch point) is out of range.");
    if (p >= outer.n_paths()) throw std::invalid_argument(w + ": p (path index of the branch point) is out of range.");
    if (n_inner == 0) throw std::invalid_argument(w + ": n_inner must be > 0.");
    if (dates.empty()) throw std::invalid_argument(w + ": dates must not be empty.");
    const double tk = outer.dates()[k];
    for (std::size_t j = 0; j < dates.size(); ++j) {
        if (!std::isfinite(dates[j])) throw std::invalid_argument(w + ": dates[" + std::to_string(j) + "] must be finite.");
        if (j == 0 && !(dates[0] > tk + min_gap))
            throw std::invalid_argument(w + ": dates[0] must be after the branch date t_k = outer.dates()[k].");
        if (j > 0 && !(dates[j] > dates[j - 1] + min_gap)) throw std::invalid_argument(w + ": dates must be strictly increasing (index " + std::to_string(j) + ").");
    }
}
} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// LGM
// ---------------------------------------------------------------------------------------------------------------------------------------------------

LgmGenerator::LgmGenerator(model::LgmModel model, LgmSimOptions options) : model_(std::move(model)), options_(options) {}

std::unique_ptr<RatePaths> LgmGenerator::simulate(std::vector<double> dates, std::size_t n_paths, std::uint64_t seed) const {
    return std::make_unique<LgmPaths>(simulate_lgm(model_, std::move(dates), n_paths, seed, options_));
}

std::unique_ptr<RatePaths> LgmGenerator::branch(const RatePaths& outer, std::size_t k, std::size_t p, std::vector<double> dates, std::size_t n_inner,
                                                std::uint64_t seed) const {
    const auto* lp = dynamic_cast<const LgmPaths*>(&outer);
    if (lp == nullptr) throw std::invalid_argument("LgmGenerator::branch: outer must be LgmPaths (it was not produced by an LGM model).");
    check_branch_args("LgmGenerator::branch", outer, k, p, dates, n_inner, 0.0);

    const model::LgmModel& m = lp->model();
    const double tk = outer.dates()[k];
    const double xk = lp->x(k)[p];
    const std::size_t nd = dates.size();

    // log N(t, x)^-1 up to the common factor: log D(t) - H x - H^2 zeta / 2; the relative inverse numeraire is exp(value at t_j - value at t_k).
    const double base = m.curve().log_df(tk) - m.H(tk) * xk - 0.5 * m.H(tk) * m.H(tk) * m.zeta(tk);
    std::vector<double> dz_sd(nd), log_d(nd), hh(nd), half_h2z(nd);
    double prev = m.zeta(tk);
    for (std::size_t j = 0; j < nd; ++j) {
        const double z = m.zeta(dates[j]);
        dz_sd[j] = z > prev ? std::sqrt(z - prev) : 0.0;
        prev = z;
        log_d[j] = m.curve().log_df(dates[j]);
        hh[j] = m.H(dates[j]);
        half_h2z[j] = 0.5 * hh[j] * hh[j] * z;
    }

    LgmPaths out(m, std::move(dates), n_inner, 1);
    std::mt19937_64 rng(branch_seed(seed, k, p));
    for (std::size_t i = 0; i < n_inner; ++i) {
        double x = xk;
        for (std::size_t j = 0; j < nd; ++j) {
            if (dz_sd[j] > 0.0) x += dz_sd[j] * next_normal(rng);
            out.x_[j * n_inner + i] = x;
            out.inv_num_[j * n_inner + i] = std::exp(log_d[j] - hh[j] * x - half_h2z[j] - base);
        }
    }
    return std::make_unique<LgmPaths>(std::move(out));
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Cheyette
// ---------------------------------------------------------------------------------------------------------------------------------------------------

CheyetteGenerator::CheyetteGenerator(model::CheyetteModel model, CheyetteSimOptions options) : model_(std::move(model)), options_(options) {}

std::unique_ptr<RatePaths> CheyetteGenerator::simulate(std::vector<double> dates, std::size_t n_paths, std::uint64_t seed) const {
    return std::make_unique<CheyettePaths>(simulate_cheyette(model_, std::move(dates), n_paths, seed, options_));
}

std::unique_ptr<RatePaths> CheyetteGenerator::branch(const RatePaths& outer, std::size_t k, std::size_t p, std::vector<double> dates, std::size_t n_inner,
                                                     std::uint64_t seed) const {
    const auto* cp = dynamic_cast<const CheyettePaths*>(&outer);
    if (cp == nullptr) throw std::invalid_argument("CheyetteGenerator::branch: outer must be CheyettePaths (it was not produced by a Cheyette model).");
    check_branch_args("CheyetteGenerator::branch", outer, k, p, dates, n_inner, kDateTol);
    const double steps_per_year = options_.steps_per_year;
    if (!std::isfinite(steps_per_year) || !(steps_per_year > 0.0)) throw std::invalid_argument("CheyetteGenerator::branch: steps_per_year must be finite and > 0.");

    const model::CheyetteModel& model = cp->model();
    const double tk = outer.dates()[k];
    const std::size_t nd = dates.size();

    // time grid after t_k: union of the inner dates, the uniform grid j / steps_per_year and the lambda knots, all in (t_k, last]
    const double last = dates.back();
    std::vector<double> pts(dates.begin(), dates.end());
    for (double j = std::floor(tk * steps_per_year) + 1.0; j / steps_per_year < last - kMergeTol; j += 1.0)
        if (j / steps_per_year > tk + kMergeTol) pts.push_back(j / steps_per_year);
    for (double kn : model.params().knots)
        if (kn > tk + kMergeTol && kn < last - kMergeTol) pts.push_back(kn);
    std::sort(pts.begin(), pts.end());
    std::vector<double> grid;
    grid.reserve(pts.size());
    for (double t : pts)
        if ((grid.empty() ? t - tk : t - grid.back()) > kMergeTol) grid.push_back(t);
    const std::size_t ns = grid.size();

    std::vector<long> date_of_step(ns, -1);
    for (std::size_t j = 0; j < nd; ++j) {
        const auto it = std::lower_bound(grid.begin(), grid.end(), dates[j] - kDateTol);
        if (it == grid.end() || std::abs(*it - dates[j]) > kDateTol) throw std::logic_error("CheyetteGenerator::branch: internal time grid error.");
        date_of_step[static_cast<std::size_t>(it - grid.begin())] = static_cast<long>(j);
    }

    // per-step constants, as in simulate_cheyette (lambda is read at the step midpoint)
    const auto& prm = model.params();
    const double k1 = prm.kappa1, k2 = prm.kappa2, rho = prm.rho, cc = prm.c, srho = std::sqrt(1.0 - rho * rho);
    const double bsk = prm.b, phi_min = prm.phi_min;
    std::vector<double> dt(ns), sdt(ns), lam(ns), e11(ns), e12(ns), e22(ns), m11(ns), m12(ns), m22(ns);
    {
        double prev = tk;
        for (std::size_t a = 0; a < ns; ++a) {
            dt[a] = grid[a] - prev;
            sdt[a] = std::sqrt(dt[a]);
            lam[a] = model.lambda(0.5 * (prev + grid[a]));
            m11[a] = dt[a] * model::exp_decay_ratio(2.0 * k1 * dt[a]);
            m12[a] = dt[a] * model::exp_decay_ratio((k1 + k2) * dt[a]);
            m22[a] = dt[a] * model::exp_decay_ratio(2.0 * k2 * dt[a]);
            e11[a] = std::exp(-2.0 * k1 * dt[a]);
            e12[a] = std::exp(-(k1 + k2) * dt[a]);
            e22[a] = std::exp(-2.0 * k2 * dt[a]);
            prev = grid[a];
        }
    }
    // relative inverse numeraire at date j: P(0, t_j) / P(0, t_k) exp(-I_j), I the integral of x_1 + x_2 since t_k
    const double dk = model.curve().df(tk);
    std::vector<double> p0(nd);
    for (std::size_t j = 0; j < nd; ++j) p0[j] = model.curve().df(dates[j]) / dk;

    const double x1k = cp->x1(k)[p], x2k = cp->x2(k)[p], y11k = cp->y11(k)[p], y12k = cp->y12(k)[p], y22k = cp->y22(k)[p];
    CheyettePaths out(model, std::move(dates), n_inner, 1);
    out.n_steps_ = ns;
    std::mt19937_64 rng(branch_seed(seed, k, p));
    std::size_t hits = 0;
    for (std::size_t i = 0; i < n_inner; ++i) {
        double x1 = x1k, x2 = x2k, y11 = y11k, y12 = y12k, y22 = y22k, integ = 0.0;
        for (std::size_t a = 0; a < ns; ++a) {
            const double za = next_normal(rng), zb = next_normal(rng);
            const double raw = 1.0 + bsk * (x1 + x2);
            const double ph = raw > phi_min ? raw : phi_min;
            hits += raw < phi_min ? 1u : 0u;
            const double la = lam[a];
            const double f1 = ph * la * sdt[a];
            const double c1 = za, c2 = rho * za + srho * zb;
            const double xn1 = x1 + (y11 + y12 - k1 * x1) * dt[a] + f1 * c1;
            const double xn2 = x2 + (y12 + y22 - k2 * x2) * dt[a] + f1 * cc * c2;
            const double var = ph * ph * la * la;
            y11 = e11[a] * y11 + var * m11[a];
            y12 = e12[a] * y12 + var * cc * rho * m12[a];
            y22 = e22[a] * y22 + var * cc * cc * m22[a];
            integ += (x1 + x2 + xn1 + xn2) * 0.5 * dt[a];
            x1 = xn1;
            x2 = xn2;
            const long j = date_of_step[a];
            if (j >= 0) {
                const std::size_t off = static_cast<std::size_t>(j) * n_inner + i;
                out.x1_[off] = x1;
                out.x2_[off] = x2;
                out.y11_[off] = y11;
                out.y12_[off] = y12;
                out.y22_[off] = y22;
                out.inv_num_[off] = p0[static_cast<std::size_t>(j)] * std::exp(-integ);
            }
        }
    }
    out.floor_hits_ = hits;
    return std::make_unique<CheyettePaths>(std::move(out));
}

} // namespace rvx::mc
