#include "rvx/model/lgm_bermudan.hpp"

#include "rvx/model/lgm_swaption.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>

namespace rvx::model {

const char* to_string(LgmBoundaryStatus s) noexcept {
    switch (s) {
    case LgmBoundaryStatus::Found: return "found";
    case LgmBoundaryStatus::AlwaysExercise: return "always";
    case LgmBoundaryStatus::NeverExercise: return "never";
    }
    return "unknown";
}

namespace {

// ---- Gauss-Hermite for the standard normal: E[f(Z)] = sum w_i f(z_i), sum w_i = 1 (Golub-Welsch, cached per n). --------------
struct GaussHermite {
    std::vector<double> z, w; // nodes sqrt(2) u_i and weights / sqrt(pi); nodes with weight < 1e-18 dropped
};

const GaussHermite& gauss_hermite(int n) {
    static std::mutex mutex;
    static std::map<int, GaussHermite> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    Eigen::VectorXd diag = Eigen::VectorXd::Zero(n), sub(n > 1 ? n - 1 : 0);
    for (int i = 1; i < n; ++i) sub[i - 1] = std::sqrt(0.5 * i); // Jacobi matrix of the physicists' Hermite polynomials
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
    es.computeFromTridiagonal(diag, sub, Eigen::ComputeEigenvectors);
    GaussHermite g;
    double wsum = 0.0;
    std::vector<double> z(n), w(n);
    for (int i = 0; i < n; ++i) {
        z[i] = std::numbers::sqrt2 * es.eigenvalues()[i];
        w[i] = es.eigenvectors()(0, i) * es.eigenvectors()(0, i); // = weight / sqrt(pi)
        wsum += w[i];
    }
    for (int i = 0; i < n; ++i) {
        w[i] /= wsum;
        if (w[i] > 1e-18) {
            g.z.push_back(z[i]);
            g.w.push_back(w[i]);
        }
    }
    return cache.emplace(n, std::move(g)).first->second;
}

// ---- uniform grid with natural cubic splines ---------------------------------------------------------------------------------
// Cell c holds [x_c, x_{c+1}]; with t in [0, 1) the spline is
//   S = (1-t) y_c + t y_{c+1} + h^2/6 [ ((1-t)^3 - (1-t)) M_c + (t^3 - t) M_{c+1} ],   M = second derivatives (M_0 = M_{n-1} = 0).
struct CellCoef {
    double a1, a2, b1, b2;
};

class Grid {
public:
    Grid(int n, double half_width) : n_(n), x0_(-half_width), h_(2.0 * half_width / (n - 1)) {
        const int ni = n - 2;
        inv_den_.resize(ni);
        double cp = 0.0;
        for (int i = 0; i < ni; ++i) {
            inv_den_[i] = 1.0 / (4.0 - cp);
            cp = inv_den_[i];
        }
    }
    [[nodiscard]] int n() const noexcept { return n_; }
    [[nodiscard]] double h() const noexcept { return h_; }
    [[nodiscard]] double x0() const noexcept { return x0_; }
    [[nodiscard]] double x(int j) const noexcept { return x0_ + j * h_; }
    [[nodiscard]] CellCoef coef(double t) const noexcept {
        const double s = 1.0 - t, k = h_ * h_ / 6.0;
        return {s, t, k * (s * s * s - s), k * (t * t * t - t)};
    }
    // Second derivatives of the natural spline through (x_j, y_j): tridiagonal (1, 4, 1) Thomas solve.
    void second_derivatives(const double* y, double* M) const {
        const int ni = n_ - 2;
        const double k = 6.0 / (h_ * h_);
        M[0] = M[n_ - 1] = 0.0;
        double prev = 0.0;
        for (int i = 0; i < ni; ++i) {
            const int j = i + 1;
            prev = (k * (y[j + 1] - 2.0 * y[j] + y[j - 1]) - prev) * inv_den_[i];
            M[j] = prev;
        }
        for (int i = ni - 2; i >= 0; --i) M[i + 1] -= inv_den_[i] * M[i + 2];
    }
    [[nodiscard]] double slope_left(const double* y, const double* M) const noexcept {
        return (y[1] - y[0]) / h_ - h_ * (2.0 * M[0] + M[1]) / 6.0;
    }
    [[nodiscard]] double slope_right(const double* y, const double* M) const noexcept {
        return (y[n_ - 1] - y[n_ - 2]) / h_ + h_ * (M[n_ - 2] + 2.0 * M[n_ - 1]) / 6.0;
    }

private:
    int n_;
    double x0_, h_;
    std::vector<double> inv_den_;
};

inline double cubic(const double* y, const double* M, int c, const CellCoef& k) noexcept {
    return k.a1 * y[c] + k.a2 * y[c + 1] + k.b1 * M[c] + k.b2 * M[c + 1];
}

// V(x) = max(S_G(x), S_C(x)) on the grid with the extrapolation rule of the header.
struct ValueFunction {
    const Grid* g{};
    const double *G{}, *MG{}, *C{}, *MC{};
    bool itm_right{true};
    double left_val{}, left_slope{}, right_val{}, right_slope{};

    void set(const Grid& grid, const double* G_, const double* MG_, const double* C_, const double* MC_, bool payer) {
        g = &grid;
        G = G_;
        MG = MG_;
        C = C_;
        MC = MC_;
        itm_right = payer;
        const int n = grid.n();
        const bool gl = G[0] >= C[0], gr = G[n - 1] >= C[n - 1];
        left_val = std::max(G[0], C[0]);
        left_slope = gl ? grid.slope_left(G, MG) : grid.slope_left(C, MC);
        right_val = std::max(G[n - 1], C[n - 1]);
        right_slope = gr ? grid.slope_right(G, MG) : grid.slope_right(C, MC);
    }
    [[nodiscard]] double eval(double y) const noexcept {
        const int n = g->n();
        const double u = (y - g->x0()) / g->h();
        if (u < 0.0) return itm_right ? 0.0 : std::max(0.0, left_val + left_slope * (y - g->x0()));
        if (u > n - 1) return itm_right ? std::max(0.0, right_val + right_slope * (y - g->x(n - 1))) : 0.0;
        const int c = std::min(static_cast<int>(u), n - 2);
        const CellCoef k = g->coef(u - c);
        return std::max(cubic(G, MG, c, k), cubic(C, MC, c, k));
    }
};

// Root of S_G - S_C inside cell c (sign change between the cell's nodes), by bisection on the cell cubics.
double cell_crossing(const Grid& g, const double* G, const double* MG, const double* C, const double* MC, int c) {
    auto d = [&](double t) {
        const CellCoef k = g.coef(t);
        return cubic(G, MG, c, k) - cubic(C, MC, c, k);
    };
    double lo = 0.0, hi = 1.0, dlo = d(lo);
    for (int i = 0; i < 60; ++i) {
        const double mid = 0.5 * (lo + hi), dm = d(mid);
        if ((dm > 0.0) == (dlo > 0.0)) {
            lo = mid;
            dlo = dm;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// 8-point Gauss-Legendre on [-1, 1]: the 4 positive nodes and their weights (the rule is symmetric).
constexpr double kXg8[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
constexpr double kWg8[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
constexpr double kZc = 8.5; // the normal density integrates to 1 - 2e-17 on [-8.5, 8.5]
constexpr double kInvSqrt2Pi = 0.3989422804014327;

// Crossings of S_G and S_C (the kinks of max(S_G, S_C)): one per cell whose nodes straddle zero of G - C, ascending.
std::vector<double> find_kinks(const Grid& g, const double* G, const double* MG, const double* C, const double* MC) {
    std::vector<double> out;
    for (int c = 0; c + 1 < g.n(); ++c) {
        const double d0 = G[c] - C[c], d1 = G[c + 1] - C[c + 1];
        if ((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0)) out.push_back(g.x(c) + g.h() * cell_crossing(g, G, MG, C, MC, c));
    }
    return out;
}

// Exercise boundary on the grid from G - C at the nodes (see LgmBoundaryStatus).
struct Boundary {
    LgmBoundaryStatus status;
    double x_star;
};
Boundary find_boundary(const Grid& g, const double* G, const double* MG, const double* C, const double* MC, bool payer) {
    const int n = g.n();
    auto d = [&](int j) { return G[j] - C[j]; };
    if (payer) {
        if (!(d(n - 1) > 0.0)) return {LgmBoundaryStatus::NeverExercise, 0.0};
        for (int j = n - 1; j >= 1; --j)
            if (d(j) > 0.0 && d(j - 1) <= 0.0) return {LgmBoundaryStatus::Found, g.x(j - 1) + g.h() * cell_crossing(g, G, MG, C, MC, j - 1)};
    } else {
        if (!(d(0) > 0.0)) return {LgmBoundaryStatus::NeverExercise, 0.0};
        for (int j = 0; j + 1 < n; ++j)
            if (d(j) > 0.0 && d(j + 1) <= 0.0) return {LgmBoundaryStatus::Found, g.x(j) + g.h() * cell_crossing(g, G, MG, C, MC, j)};
    }
    return {LgmBoundaryStatus::AlwaysExercise, 0.0};
}

// V_0 = integral of max(S_G, S_C)(x) N(x; 0, var) dx, cell by cell, each cell cut at the crossing of the two splines.
double integrate_start(const Grid& g, const ValueFunction& v, double var) {
    if (var <= 0.0) return v.eval(0.0);
    const double sd = std::sqrt(var), n_cells = g.n() - 1;
    const double lo = std::max(g.x0(), -9.0 * sd), hi = std::min(-g.x0(), 9.0 * sd);
    const double norm = 1.0 / std::sqrt(2.0 * std::numbers::pi * var);
    const int c_lo = std::max(0, static_cast<int>(std::floor((lo - g.x0()) / g.h())));
    const int c_hi = std::min(static_cast<int>(n_cells) - 1, static_cast<int>(std::floor((hi - g.x0()) / g.h())));
    double total = 0.0;
    for (int c = c_lo; c <= c_hi; ++c) {
        const double xc = g.x(c);
        const double ta = std::max(0.0, (lo - xc) / g.h()), tb = std::min(1.0, (hi - xc) / g.h());
        if (!(tb > ta)) continue;
        // cut points inside [ta, tb]: the crossing of S_G and S_C (if the nodes straddle it)
        double cuts[3] = {ta, tb, tb};
        int nc = 2;
        const double d0 = v.G[c] - v.C[c], d1 = v.G[c + 1] - v.C[c + 1];
        if ((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0)) {
            const double tc = cell_crossing(*v.g, v.G, v.MG, v.C, v.MC, c);
            if (tc > ta && tc < tb) {
                cuts[1] = tc;
                cuts[2] = tb;
                nc = 3;
            }
        }
        for (int p = 0; p + 1 < nc; ++p) {
            const double a = cuts[p], b = cuts[p + 1];
            const int nsub = std::max(1, static_cast<int>(std::ceil((b - a) * g.h() / (2.0 * sd))));
            for (int s = 0; s < nsub; ++s) {
                const double sa = a + (b - a) * s / nsub, sb = a + (b - a) * (s + 1) / nsub;
                const double mid = 0.5 * (sa + sb), half = 0.5 * (sb - sa);
                double piece = 0.0;
                for (int q = 0; q < 4; ++q) {
                    for (const double sign : {-1.0, 1.0}) {
                        const double t = mid + sign * half * kXg8[q];
                        const CellCoef k = g.coef(t);
                        const double val = std::max(cubic(v.G, v.MG, c, k), cubic(v.C, v.MC, c, k));
                        const double x = xc + t * g.h();
                        piece += kWg8[q] * val * std::exp(-0.5 * x * x / var);
                    }
                }
                total += piece * half * g.h() * norm;
            }
        }
    }
    return total;
}

} // namespace

LgmBermudanResult lgm_bermudan_price(const LgmModel& model, const trade::BermudanSwaption& bermudan, const LgmGridOptions& opt) {
    bermudan.validate();
    if (!std::isfinite(opt.n_sd) || !(opt.n_sd > 0.0)) throw std::invalid_argument("LgmGridOptions: n_sd must be finite and > 0.");
    if (opt.n_x < 3) throw std::invalid_argument("LgmGridOptions: n_x must be >= 3.");
    if (opt.n_quad < 1) throw std::invalid_argument("LgmGridOptions: n_quad must be >= 1.");

    const std::size_t m = bermudan.n_exercises();
    std::vector<LgmSwaptionPricer> pricers;
    pricers.reserve(m);
    std::vector<double> zk(m);
    for (std::size_t k = 0; k < m; ++k) {
        pricers.emplace_back(model.curve(), model.kappa(), bermudan.coterminal(k)); // validates strike >= 0
        zk[k] = model.zeta(bermudan.exercise_times[k]);
    }

    LgmBermudanResult res;
    res.european.resize(m);
    res.boundary.resize(m);
    for (std::size_t k = 0; k < m; ++k) {
        res.european[k] = pricers[k].price(zk[k]);
        res.boundary[k].time = bermudan.exercise_times[k];
        if (k == 0 || res.european[k] > res.max_european) {
            res.max_european = res.european[k];
            res.argmax_european = k;
        }
    }
    const double sgn = bermudan.payer ? 1.0 : -1.0;

    // Zero volatility: deterministic swap values.
    if (zk[m - 1] == 0.0) {
        double cont = 0.0;
        for (std::size_t k = m; k-- > 0;) {
            const double ex = sgn * bermudan.notional * pricers[k].forward_swap_value();
            res.boundary[k].status = (ex > cont && ex > 0.0) ? LgmBoundaryStatus::AlwaysExercise : LgmBoundaryStatus::NeverExercise;
            cont = std::max(cont, ex);
        }
        res.price = cont;
        res.switch_premium = res.price - res.max_european;
        return res;
    }

    const int nx = opt.n_x;
    const double half = opt.n_sd * std::sqrt(zk[m - 1]);
    res.grid_half_width = half;
    const Grid grid(nx, half);
    static const GaussHermite no_gh{};
    const GaussHermite& gh = opt.quadrature == LgmQuadrature::GaussHermite ? gauss_hermite(opt.n_quad) : no_gh;
    const std::size_t nu = static_cast<std::size_t>(nx);

    // Buffers: *_n = exercise date k + 1 (already processed), *_c = date k.
    std::vector<double> Gn(nu), MGn(nu), Cn(nu, 0.0), MCn(nu, 0.0), Gc(nu), MGc(nu), Cc(nu), MCc(nu), acc(nu);
    ValueFunction vf;

    auto fill_payoff = [&](std::size_t k, std::vector<double>& G) {
        const auto& s = pricers[k].coefficients();
        const auto& hh = pricers[k].exponents();
        std::vector<double> b(s.size());
        for (std::size_t i = 0; i < s.size(); ++i) b[i] = sgn * bermudan.notional * s[i] * std::exp(-0.5 * hh[i] * hh[i] * zk[k]);
        for (int j = 0; j < nx; ++j) {
            const double x = grid.x(j);
            double sum = 0.0;
            for (std::size_t i = 0; i < s.size(); ++i) sum += b[i] * std::exp(-hh[i] * x);
            G[static_cast<std::size_t>(j)] = sum;
        }
    };
    auto record_boundary = [&](std::size_t k, const double* G, const double* MG, const double* C, const double* MC) {
        const Boundary b = find_boundary(grid, G, MG, C, MC, bermudan.payer);
        auto& out = res.boundary[k];
        out.status = b.status;
        if (b.status != LgmBoundaryStatus::Found) return;
        out.x_star = b.x_star;
        const auto dates = bermudan.leg(k).fixed_leg_dates();
        const auto tau = bermudan.leg(k).fixed_leg_accruals();
        double ann = 0.0, pn = 1.0;
        for (std::size_t i = 0; i < dates.size(); ++i) {
            pn = model.zcb_coeffs(bermudan.exercise_times[k], dates[i])(b.x_star);
            ann += tau[i] * pn;
        }
        out.swap_rate = (1.0 - pn) / ann;
    };

    // Last exercise: V_m = max(G_m, 0) (C = 0).
    fill_payoff(m - 1, Gn);
    grid.second_derivatives(Gn.data(), MGn.data());
    record_boundary(m - 1, Gn.data(), MGn.data(), Cn.data(), MCn.data());

    for (std::size_t k = m - 1; k-- > 0;) {
        // Continuation C_k(x_j) = E[V_{k+1}(x_j + sqrt(dz) Z)].
        const double dz = zk[k + 1] - zk[k];
        if (dz > 0.0) {
            vf.set(grid, Gn.data(), MGn.data(), Cn.data(), MCn.data(), bermudan.payer);
            std::fill(acc.begin(), acc.end(), 0.0);
            const double s = std::sqrt(dz), h = grid.h();

            // acc[j] += w V(x_j + s z) for j in [jb, je): cell index and interpolation weights are the same for every j (uniform
            // grid), so the interior is a shifted-array loop; the few points whose shifted position leaves the grid use eval().
            auto add_node = [&](double w, double z, long long jb, long long je) {
                if (jb >= je) return;
                const double off = s * z, delta = off / h, fl = std::floor(delta);
                const long long f = static_cast<long long>(fl);
                const CellCoef kc = grid.coef(delta - fl);
                const long long flo = std::max(jb, std::max<long long>(0, -f)), fhi = std::min(je - 1, std::min<long long>(nx - 1, nx - 2 - f));
                long long slow_end = je, slow_begin = je; // slow ranges [jb, flo) and [fhi + 1, je); everything when no fast range
                if (flo <= fhi) {
                    for (long long j = flo; j <= fhi; ++j) {
                        const std::size_t c = static_cast<std::size_t>(j + f);
                        const double vg = kc.a1 * Gn[c] + kc.a2 * Gn[c + 1] + kc.b1 * MGn[c] + kc.b2 * MGn[c + 1];
                        const double vc = kc.a1 * Cn[c] + kc.a2 * Cn[c + 1] + kc.b1 * MCn[c] + kc.b2 * MCn[c + 1];
                        acc[static_cast<std::size_t>(j)] += w * std::max(vg, vc);
                    }
                    slow_end = flo;
                    slow_begin = fhi + 1;
                } else {
                    slow_end = je;
                    slow_begin = je;
                }
                for (long long j = jb; j < slow_end; ++j) acc[static_cast<std::size_t>(j)] += w * vf.eval(grid.x(static_cast<int>(j)) + off);
                for (long long j = slow_begin; j < je; ++j) acc[static_cast<std::size_t>(j)] += w * vf.eval(grid.x(static_cast<int>(j)) + off);
            };

            if (opt.quadrature == LgmQuadrature::GaussHermite) {
                for (std::size_t q = 0; q < gh.z.size(); ++q) add_node(gh.w[q], gh.z[q], 0, nx);
            } else {
                // Kink-split composite Gauss-Legendre against the normal density: panels of equal width on [-kZc, kZc]; at a
                // given x_j the panel that contains a crossing of S_G and S_C (a kink of V) is replaced by sub-panels cut at the
                // crossing, so every panel integrates a smooth function.
                const std::vector<double> kinks = find_kinks(grid, Gn.data(), MGn.data(), Cn.data(), MCn.data());
                const int n_panels = std::max(1, opt.n_quad / 8);
                const double width = 2.0 * kZc / n_panels;
                std::vector<std::pair<long long, long long>> excl;
                std::vector<double> cuts;
                for (int p = 0; p < n_panels; ++p) {
                    const double a = -kZc + p * width, b = a + width, mid = 0.5 * (a + b), hw = 0.5 * width;
                    // j whose crossing falls inside the panel: x_j in [y* - s b, y* - s a]
                    excl.clear();
                    for (const double y : kinks) {
                        const long long lo = std::max<long long>(0, static_cast<long long>(std::ceil((y - s * b - grid.x0()) / h)));
                        const long long hi = std::min<long long>(nx - 1, static_cast<long long>(std::floor((y - s * a - grid.x0()) / h)));
                        if (lo <= hi) excl.emplace_back(lo, hi);
                    }
                    std::sort(excl.begin(), excl.end());
                    std::size_t out = 0;
                    for (const auto& iv : excl) { // merge overlapping intervals
                        if (out > 0 && iv.first <= excl[out - 1].second + 1) excl[out - 1].second = std::max(excl[out - 1].second, iv.second);
                        else excl[out++] = iv;
                    }
                    excl.resize(out);
                    for (int i = 0; i < 4; ++i) {
                        for (const double sign : {-1.0, 1.0}) {
                            const double z = mid + sign * hw * kXg8[i], w = hw * kWg8[i] * std::exp(-0.5 * z * z) * kInvSqrt2Pi;
                            long long jb = 0;
                            for (const auto& iv : excl) {
                                add_node(w, z, jb, iv.first);
                                jb = iv.second + 1;
                            }
                            add_node(w, z, jb, nx);
                        }
                    }
                    for (const auto& iv : excl) {
                        for (long long j = iv.first; j <= iv.second; ++j) {
                            const double xj = grid.x(static_cast<int>(j));
                            // sub-panel edges: a, the crossings inside (a, b) (ascending: z = (y - x_j) / s is increasing in y), b
                            cuts.clear();
                            cuts.push_back(a);
                            for (const double y : kinks) {
                                const double zz = (y - xj) / s;
                                if (zz > a && zz < b) cuts.push_back(zz);
                            }
                            cuts.push_back(b);
                            double sum = 0.0;
                            for (std::size_t u = 0; u + 1 < cuts.size(); ++u) {
                                const double sm = 0.5 * (cuts[u] + cuts[u + 1]), sh = 0.5 * (cuts[u + 1] - cuts[u]);
                                for (int i = 0; i < 4; ++i)
                                    for (const double sign : {-1.0, 1.0}) {
                                        const double z = sm + sign * sh * kXg8[i];
                                        sum += sh * kWg8[i] * std::exp(-0.5 * z * z) * kInvSqrt2Pi * vf.eval(xj + s * z);
                                    }
                            }
                            acc[static_cast<std::size_t>(j)] += sum;
                        }
                    }
                }
            }
            Cc = acc;
        } else {
            for (std::size_t j = 0; j < nu; ++j) Cc[j] = std::max(Gn[j], Cn[j]);
        }
        fill_payoff(k, Gc);
        grid.second_derivatives(Gc.data(), MGc.data());
        grid.second_derivatives(Cc.data(), MCc.data());
        record_boundary(k, Gc.data(), MGc.data(), Cc.data(), MCc.data());
        Gn.swap(Gc);
        MGn.swap(MGc);
        Cn.swap(Cc);
        MCn.swap(MCc);
    }

    vf.set(grid, Gn.data(), MGn.data(), Cn.data(), MCn.data(), bermudan.payer);
    res.price = integrate_start(grid, vf, zk[0]);
    res.switch_premium = res.price - res.max_european;
    return res;
}

} // namespace rvx::model
