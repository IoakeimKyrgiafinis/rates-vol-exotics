#pragma once
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace rvx::math {

struct OptimResult {
    Eigen::VectorXd x;
    double fx{};
    int iterations{};
    bool converged{};
    // Levenberg-Marquardt only: true when it stopped without meeting the convergence test
    // (no cost-reducing step, or negligible progress, while the gradient test still fails).
    // converged == false && stalled == false means the iteration limit was hit.
    bool stalled{};
    // Levenberg-Marquardt only: max_j |J_j' r| / (||J_j|| ||r||), the largest cosine between the
    // residual and a Jacobian column (0 at a stationary point), measured at the last Jacobian
    // evaluation (the returned point unless max_iter ended the run right after a step).
    double gradient_measure{};
};

// Nelder-Mead simplex minimiser with standard coefficients (1, 2, 0.5, 0.5).
// Derivative-free: good for small, possibly non-smooth objectives.
template <class F>
OptimResult nelder_mead(F&& f, const Eigen::VectorXd& x0, double step = 0.5, int max_iter = 2000,
                        double ftol = 1e-14, double xtol = 1e-10) {
    const Eigen::Index n = x0.size();
    std::vector<Eigen::VectorXd> s(static_cast<std::size_t>(n + 1), x0);
    std::vector<double> fs(static_cast<std::size_t>(n + 1));
    for (Eigen::Index i = 0; i < n; ++i) s[static_cast<std::size_t>(i + 1)](i) += step;
    for (std::size_t i = 0; i < s.size(); ++i) fs[i] = f(s[i]);

    std::vector<std::size_t> idx(s.size());
    int it = 0;
    bool converged = false;
    for (; it < max_iter; ++it) {
        std::iota(idx.begin(), idx.end(), std::size_t{0});
        std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return fs[a] < fs[b]; });
        const std::size_t best = idx.front();
        const std::size_t worst = idx.back();
        const std::size_t second_worst = idx[idx.size() - 2];

        double size = 0.0;
        for (std::size_t i = 1; i < idx.size(); ++i) size = std::max(size, (s[idx[i]] - s[best]).norm());
        if (fs[worst] - fs[best] <= ftol * (std::abs(fs[best]) + 1e-300) || size < xtol) {
            converged = true;
            break;
        }

        Eigen::VectorXd c = Eigen::VectorXd::Zero(n);
        for (std::size_t i = 0; i + 1 < idx.size(); ++i) c += s[idx[i]];
        c /= static_cast<double>(n);

        const Eigen::VectorXd xr = c + (c - s[worst]);
        const double fr = f(xr);
        if (fr < fs[best]) {
            const Eigen::VectorXd xe = c + 2.0 * (c - s[worst]);
            const double fe = f(xe);
            if (fe < fr) { s[worst] = xe; fs[worst] = fe; }
            else { s[worst] = xr; fs[worst] = fr; }
        } else if (fr < fs[second_worst]) {
            s[worst] = xr;
            fs[worst] = fr;
        } else {
            const bool outside = fr < fs[worst];
            const Eigen::VectorXd xc = outside ? Eigen::VectorXd(c + 0.5 * (xr - c))
                                               : Eigen::VectorXd(c + 0.5 * (s[worst] - c));
            const double fc = f(xc);
            if (fc < std::min(fr, fs[worst])) {
                s[worst] = xc;
                fs[worst] = fc;
            } else {
                for (std::size_t i = 1; i < idx.size(); ++i) {
                    const std::size_t k = idx[i];
                    s[k] = s[best] + 0.5 * (s[k] - s[best]);
                    fs[k] = f(s[k]);
                }
            }
        }
    }
    const auto b = static_cast<std::size_t>(std::min_element(fs.begin(), fs.end()) - fs.begin());
    return {s[b], fs[b], it, converged};
}

// Levenberg-Marquardt for least squares min ||r(x)||^2 with a forward-difference
// Jacobian. Each step solves (J'J + lambda diag(J'J)) dx = -J'r with Eigen's LDLT.
//
// Termination: the iteration runs until (i) the cost falls below 1e-20 of its starting value
// (zero-residual problem solved to rounding), (ii) a successful step brings negligible progress
// (relative cost decrease or relative step below tol), (iii) no trial step reduces the cost after
// 12 lambda increases, or (iv) max_iter. For (ii) and (iii) the result is
//  - converged when the gradient test max_j |J_j' r| / (||J_j|| ||r||) <= gtol holds (r is
//    orthogonal to every Jacobian column: a stationary point, possibly with non-zero residual),
//  - stalled otherwise (stuck at a non-stationary point; the old behaviour called this converged).
// (i) is converged; (iv) is neither. gtol: the forward-difference Jacobian has relative error
// ~fd_step, so a true stationary point shows a gradient measure of about that order; the default
// 1e-4 sits well above it while a point with a usable descent direction scores O(0.1..1).
template <class R>
OptimResult levenberg_marquardt(R&& residuals, Eigen::VectorXd x, int max_iter = 100,
                                double tol = 1e-12, double fd_step = 1e-6, double gtol = 1e-4) {
    Eigen::VectorXd r = residuals(x);
    double cost = r.squaredNorm();
    const double cost0 = cost;
    double lambda = 1e-3;
    int it = 0;
    bool converged = false, stalled = false, small_progress = false;
    double gmeasure = std::numeric_limits<double>::infinity();

    for (; it < max_iter; ++it) {
        Eigen::MatrixXd J(r.size(), x.size());
        for (Eigen::Index j = 0; j < x.size(); ++j) {
            const double h = fd_step * std::max(1.0, std::abs(x(j)));
            Eigen::VectorXd xp = x;
            xp(j) += h;
            J.col(j) = (residuals(xp) - r) / h;
        }
        const Eigen::MatrixXd A = J.transpose() * J;
        const Eigen::VectorXd g = J.transpose() * r;

        const double rn = r.norm();
        gmeasure = 0.0;
        for (Eigen::Index j = 0; j < x.size(); ++j) {
            const double cn = J.col(j).norm();
            if (cn > 0.0 && rn > 0.0) gmeasure = std::max(gmeasure, std::abs(g(j)) / (cn * rn));
        }
        if (!std::isfinite(gmeasure)) gmeasure = std::numeric_limits<double>::infinity();
        if (cost <= 1e-20 * cost0) {
            converged = true;
            break;
        }
        if (small_progress) {
            converged = gmeasure <= gtol;
            stalled = !converged;
            break;
        }

        bool improved = false;
        for (int tries = 0; tries < 12; ++tries) {
            Eigen::MatrixXd M = A;
            M.diagonal().array() += lambda * (A.diagonal().array() + 1e-12);
            const Eigen::VectorXd dx = M.ldlt().solve(-g);
            const Eigen::VectorXd xn = x + dx;
            const Eigen::VectorXd rnew = residuals(xn);
            const double cn = rnew.squaredNorm();
            if (std::isfinite(cn) && cn < cost) {
                const double prev = cost;
                x = xn;
                r = rnew;
                cost = cn;
                lambda = std::max(lambda / 3.0, 1e-12);
                improved = true;
                if (dx.norm() < tol * (x.norm() + tol) || prev - cost < tol * prev) small_progress = true;
                break;
            }
            lambda *= 4.0;
        }
        if (!improved) { // no descent step found: stationary point or stuck
            converged = gmeasure <= gtol;
            stalled = !converged;
            break;
        }
    }
    OptimResult res{x, cost, it, converged};
    res.stalled = stalled;
    res.gradient_measure = gmeasure;
    return res;
}

} // namespace rvx::math
