#include "rvx/model/cheyette_swaption.hpp"

#include "rvx/math/normal.hpp"
#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvx::model {

namespace {

// 4-point Gauss-Legendre rule on [0, 1] and the matrix Q_ij = int_0^{X_i} L_j(u) du of the Lagrange basis of its nodes: the cumulative
// integral of a function known at the nodes is h sum_j Q_ij f_j (exact for cubics).
struct Rule {
    static constexpr int kN = 4;
    double x[kN], w[kN];
    double q[kN][kN];
    Rule() {
        const double a = 0.3399810435848563, b = 0.8611363115940526;
        const double wa = 0.6521451548625461, wb = 0.3478548451374538;
        const double xs[kN] = {0.5 - 0.5 * b, 0.5 - 0.5 * a, 0.5 + 0.5 * a, 0.5 + 0.5 * b};
        const double ws[kN] = {0.5 * wb, 0.5 * wa, 0.5 * wa, 0.5 * wb};
        for (int i = 0; i < kN; ++i) {
            x[i] = xs[i];
            w[i] = ws[i];
        }
        for (int j = 0; j < kN; ++j) {
            // Lagrange polynomial L_j in the monomial basis
            double coef[kN] = {1.0, 0.0, 0.0, 0.0};
            int deg = 0;
            double denom = 1.0;
            for (int m = 0; m < kN; ++m) {
                if (m == j) continue;
                for (int p = deg + 1; p >= 0; --p) coef[p] = (p > 0 ? coef[p - 1] : 0.0) - xs[m] * coef[p];
                ++deg;
                denom *= xs[j] - xs[m];
            }
            for (int i = 0; i < kN; ++i) {
                double s = 0.0, pw = xs[i];
                for (int p = 0; p < kN; ++p) {
                    s += coef[p] / denom * pw / static_cast<double>(p + 1);
                    pw *= xs[i];
                }
                q[i][j] = s;
            }
        }
    }
};

const Rule& rule() {
    static const Rule r;
    return r;
}

// Per-swap precomputation for the projection kernel. With t <= T_0 the bond coefficients obey the semigroup identity
// G(t, T_j) = G(t, T_0) + exp(-kappa (T_0 - t)) G(T_0, T_j), so one expm1 per factor and node gives all of them.
struct SwapKernel {
    const CheyetteModel& model;
    std::size_t n{};
    double t0{};
    std::vector<double> d, tau, gh1, gh2; // index j = 0..n (tau[0] unused)
    double k1{}, k2{}, c{}, rho{};

    SwapKernel(const CheyetteModel& m, const trade::FixedLeg& leg) : model(m) {
        const auto dates = leg.fixed_leg_dates();
        const auto acc = leg.fixed_leg_accruals();
        n = dates.size();
        t0 = leg.start;
        const auto& p = m.params();
        k1 = p.kappa1;
        k2 = p.kappa2;
        c = p.c;
        rho = p.rho;
        d.resize(n + 1);
        tau.assign(n + 1, 0.0);
        gh1.assign(n + 1, 0.0);
        gh2.assign(n + 1, 0.0);
        d[0] = m.curve().df(t0);
        for (std::size_t j = 1; j <= n; ++j) {
            d[j] = m.curve().df(dates[j - 1]);
            tau[j] = acc[j - 1];
            gh1[j] = cheyette_G(k1, dates[j - 1] - t0);
            gh2[j] = cheyette_G(k2, dates[j - 1] - t0);
        }
    }

    [[nodiscard]] double annuity0() const {
        double a = 0.0;
        for (std::size_t j = 1; j <= n; ++j) a += tau[j] * d[j];
        return a;
    }

    // Projection data at time t with the vol level lam and y = y_bar(t).
    [[nodiscard]] CheyetteSwapProjection eval(double t, double lam, const CheyetteY& y) const {
        const double gt1 = cheyette_G(k1, t0 - t), gt2 = cheyette_G(k2, t0 - t);
        const double e1 = 1.0 - k1 * gt1, e2 = 1.0 - k2 * gt2; // exp(-kappa_i (T_0 - t))
        // common factor 1 / P(0, t) of every bond dropped: it cancels in S and q
        auto bond = [&](std::size_t j, double& g1, double& g2) {
            g1 = gt1 + e1 * gh1[j];
            g2 = gt2 + e2 * gh2[j];
            return d[j] * std::exp(-0.5 * (g1 * g1 * y.y11 + 2.0 * g1 * g2 * y.y12 + g2 * g2 * y.y22));
        };
        double g10, g20, g1n = 0.0, g2n = 0.0;
        const double p0 = bond(0, g10, g20);
        double pn = 0.0, a = 0.0, ag1 = 0.0, ag2 = 0.0;
        for (std::size_t j = 1; j <= n; ++j) {
            pn = bond(j, g1n, g2n);
            a += tau[j] * pn;
            ag1 += tau[j] * pn * g1n;
            ag2 += tau[j] * pn * g2n;
        }
        const double s = (p0 - pn) / a;
        CheyetteSwapProjection out;
        out.q1 = (-p0 * g10 + pn * g1n + s * ag1) / a;
        out.q2 = (-p0 * g20 + pn * g2n + s * ag2) / a;
        const double u1 = out.q1 * lam, u2 = out.q2 * lam * c;
        out.sigma_s = std::sqrt(std::max(u1 * u1 + 2.0 * rho * u1 * u2 + u2 * u2, 0.0));
        const double num = (y.y11 + y.y12) * out.q1 + (y.y12 + y.y22) * out.q2;
        const double den = y.y11 * out.q1 * out.q1 + 2.0 * y.y12 * out.q1 * out.q2 + y.y22 * out.q2 * out.q2;
        out.beta = den > 0.0 ? num / den : 0.0;
        out.ghat1 = ag1 / a;
        out.ghat2 = ag2 / a;
        return out;
    }
};

// Black on a unit forward with total vol sig > 0 and strike k_y > 0: call / put.
double black_unit(double k_y, double log_k, double sig, bool call) {
    const double d1 = (-log_k + 0.5 * sig * sig) / sig, d2 = d1 - sig;
    return call ? math::norm_cdf(d1) - k_y * math::norm_cdf(d2) : k_y * math::norm_cdf(-d2) - math::norm_cdf(-d1);
}

} // namespace

CheyetteSwaptionApprox::CheyetteSwaptionApprox(const CheyetteModel& model, const trade::FixedLeg& leg, const CheyetteApproxOptions& options) {
    leg.validate();
    if (!(leg.start > 0.0)) throw std::invalid_argument("CheyetteSwaptionApprox: the expiry (leg.start) must be > 0.");
    if (!(options.max_panel > 0.0) || !std::isfinite(options.max_panel))
        throw std::invalid_argument("CheyetteSwaptionApprox: max_panel must be finite and > 0.");
    expiry_ = leg.start;
    b_ = model.params().b;
    const SwapKernel kernel(model, leg);
    annuity_ = kernel.annuity0();
    forward_ = (kernel.d[0] - kernel.d[kernel.n]) / annuity_;

    // panel boundaries: 0, the lambda knots inside (0, T_e), T_e
    std::vector<double> bnd{0.0};
    for (double k : model.params().knots)
        if (k < expiry_ - 1e-12) bnd.push_back(k);
    bnd.push_back(expiry_);

    const Rule& r = rule();
    const auto& prm = model.params();
    const double kap[2] = {prm.kappa1, prm.kappa2}, c_rho = prm.c * prm.rho, c2 = prm.c * prm.c;
    // m = E^A[x] (step 3b): per panel, with g_j = exp(kappa x_j h) f(t_j) interpolated by the panel cubic,
    //   m(t_a + x_i h) = exp(-kappa x_i h) [m(t_a) + h sum_j Q_ij g_j],   m(t_a + h) = exp(-kappa h) [m(t_a) + h sum_j w_j g_j].
    double mm[2] = {0.0, 0.0};
    double cached_h = -1.0, ex[2][Rule::kN], exh[2]; // exp(-kappa x_j h), exp(-kappa h) for the cached panel length
    double v0 = 0.0, num = 0.0, den = 0.0;
    for (std::size_t s = 0; s + 1 < bnd.size(); ++s) {
        const double a = bnd[s], b = bnd[s + 1];
        const double lam = model.lambda(0.5 * (a + b));
        const double lam2 = lam * lam;
        const int m = std::max(1, static_cast<int>(std::ceil((b - a) / options.max_panel - 1e-9)));
        const double h = (b - a) / m;
        for (int pnl = 0; pnl < m; ++pnl) {
            if (h != cached_h) {
                for (int f = 0; f < 2; ++f) {
                    for (int i = 0; i < Rule::kN; ++i) ex[f][i] = std::exp(-kap[f] * r.x[i] * h);
                    exh[f] = std::exp(-kap[f] * h);
                }
                cached_h = h;
            }
            const double ta = a + h * pnl;
            double s2[Rule::kN], be[Rule::kN], g[2][Rule::kN];
            for (int i = 0; i < Rule::kN; ++i) {
                const double t = ta + h * r.x[i];
                const CheyetteY y = model.y_bar(t);
                const auto proj = kernel.eval(t, lam, y);
                s2[i] = proj.sigma_s * proj.sigma_s;
                be[i] = proj.beta;
                const double f1 = y.y11 + y.y12 - lam2 * (proj.ghat1 + c_rho * proj.ghat2);
                const double f2 = y.y12 + y.y22 - lam2 * (c_rho * proj.ghat1 + c2 * proj.ghat2);
                g[0][i] = f1 / ex[0][i];
                g[1][i] = f2 / ex[1][i];
            }
            // level l = max(1 + b mu, phi_min) at the nodes, centred sigma_S^2 l^2 and skew coefficient beta / l
            double sc[Rule::kN], bl[Rule::kN];
            for (int i = 0; i < Rule::kN; ++i) {
                double mu = 0.0;
                for (int f = 0; f < 2; ++f) {
                    double acc = 0.0;
                    for (int j = 0; j < Rule::kN; ++j) acc += r.q[i][j] * g[f][j];
                    mu += ex[f][i] * (mm[f] + h * acc);
                }
                const double lev = std::max(1.0 + b_ * mu, prm.phi_min);
                sc[i] = s2[i] * lev * lev;
                bl[i] = be[i] / lev;
            }
            for (int f = 0; f < 2; ++f) {
                double acc = 0.0;
                for (int j = 0; j < Rule::kN; ++j) acc += r.w[j] * g[f][j];
                mm[f] = exh[f] * (mm[f] + h * acc);
            }
            double dv = 0.0;
            for (int i = 0; i < Rule::kN; ++i) {
                double cum = 0.0;
                for (int j = 0; j < Rule::kN; ++j) cum += r.q[i][j] * sc[j];
                const double vi = v0 + h * cum;
                const double wt = h * r.w[i] * sc[i];
                dv += wt;
                num += wt * bl[i] * vi;
                den += wt * vi;
            }
            v0 += dv;
        }
    }
    mu_end_ = mm[0] + mm[1];
    variance_ = v0;
    beta_avg_ = den > 0.0 ? num / den : 0.0;
}

CheyetteApproxPrice CheyetteSwaptionApprox::price(double strike, bool payer) const {
    if (!std::isfinite(strike)) throw std::invalid_argument("CheyetteSwaptionApprox::price: strike must be finite.");
    const double F = forward_, A = annuity_, T = expiry_;
    const double bb = skew();
    const double sv = std::sqrt(variance_);
    double p;
    if (std::abs(bb) * sv < 1e-6) {
        p = bachelier_price(F, strike, T, sv / std::sqrt(T), A, payer);
    } else {
        const double ab = std::abs(bb), sig = ab * sv;
        const double arg = bb * (strike - F);
        const double k_y = 1.0 + arg;
        const bool call_on_y = payer == (bb > 0.0);
        double v;
        if (k_y <= 0.0) v = call_on_y ? 1.0 - k_y : 0.0;
        else v = black_unit(k_y, std::log1p(arg), sig, call_on_y);
        p = A / ab * v;
    }
    return {p, bachelier_implied_vol(p, F, strike, T, A, payer)};
}

CheyetteSwapProjection cheyette_swap_projection(const CheyetteModel& model, const trade::FixedLeg& leg, double t) {
    leg.validate();
    if (!(t >= 0.0) || t > leg.start) throw std::invalid_argument("cheyette_swap_projection: t must lie in [0, leg.start].");
    const SwapKernel kernel(model, leg);
    return kernel.eval(t, model.lambda(t), model.y_bar(t));
}

double cheyette_swap_rate(const CheyetteModel& model, const trade::FixedLeg& leg, double t, double x1, double x2, const CheyetteY& y) {
    leg.validate();
    if (!(t >= 0.0) || t > leg.start) throw std::invalid_argument("cheyette_swap_rate: t must lie in [0, leg.start].");
    const auto dates = leg.fixed_leg_dates();
    const auto acc = leg.fixed_leg_accruals();
    const double p0 = model.zcb(t, leg.start, x1, x2, y);
    double a = 0.0, pn = 0.0;
    for (std::size_t j = 0; j < dates.size(); ++j) {
        pn = model.zcb(t, dates[j], x1, x2, y);
        a += acc[j] * pn;
    }
    return (p0 - pn) / a;
}

std::array<double, 2> cheyette_swap_rate_gradient(const CheyetteModel& model, const trade::FixedLeg& leg, double t, double x1, double x2,
                                                  const CheyetteY& y) {
    leg.validate();
    if (!(t >= 0.0) || t > leg.start) throw std::invalid_argument("cheyette_swap_rate_gradient: t must lie in [0, leg.start].");
    const auto dates = leg.fixed_leg_dates();
    const auto acc = leg.fixed_leg_accruals();
    const auto g0 = model.G(t, leg.start);
    const double p0 = model.zcb(t, leg.start, x1, x2, y);
    double a = 0.0, pn = 0.0, ag1 = 0.0, ag2 = 0.0;
    std::array<double, 2> gn{};
    for (std::size_t j = 0; j < dates.size(); ++j) {
        const auto g = model.G(t, dates[j]);
        pn = model.zcb(t, dates[j], x1, x2, y);
        gn = g;
        a += acc[j] * pn;
        ag1 += acc[j] * pn * g[0];
        ag2 += acc[j] * pn * g[1];
    }
    const double s = (p0 - pn) / a;
    return {(-p0 * g0[0] + pn * gn[0] + s * ag1) / a, (-p0 * g0[1] + pn * gn[1] + s * ag2) / a};
}

} // namespace rvx::model
