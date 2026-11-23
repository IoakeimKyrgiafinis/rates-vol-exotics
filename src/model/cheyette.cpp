#include "rvx/model/cheyette.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvx::model {

double cheyette_G(double kappa, double tau) noexcept {
    const double z = kappa * tau;
    if (std::abs(z) < 1e-6) return tau * (1.0 - 0.5 * z + z * z / 6.0);
    return -std::expm1(-z) / kappa;
}

double exp_decay_ratio(double z) noexcept {
    if (std::abs(z) < 1e-6) return 1.0 - 0.5 * z + z * z / 6.0;
    return -std::expm1(-z) / z;
}

namespace {
[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("CheyetteParams: " + what); }
} // namespace

void CheyetteParams::validate() const {
    if (!std::isfinite(kappa1)) bad("kappa1 must be finite.");
    if (!std::isfinite(kappa2)) bad("kappa2 must be finite.");
    if (std::abs(kappa1 - kappa2) < 1e-6) bad("kappa1 and kappa2 must differ by at least 1e-6 (kappa1 == kappa2 is a 1-factor model).");
    if (!std::isfinite(rho) || !(std::abs(rho) < 1.0)) bad("rho must satisfy |rho| < 1.");
    if (!std::isfinite(c) || c < 0.0) bad("c must be finite and >= 0.");
    if (!std::isfinite(b)) bad("b must be finite.");
    if (!std::isfinite(phi_min) || !(phi_min > 0.0)) bad("phi_min must be finite and > 0.");
    if (knots.empty()) bad("knots must not be empty.");
    if (knots.size() != lambdas.size()) bad("knots and lambdas must have the same size.");
    for (std::size_t i = 0; i < knots.size(); ++i) {
        if (!std::isfinite(knots[i]) || !(knots[i] > 0.0)) bad("knots[" + std::to_string(i) + "] must be finite and > 0.");
        if (i > 0 && !(knots[i] > knots[i - 1])) bad("knots must be strictly increasing (index " + std::to_string(i) + ").");
        if (!std::isfinite(lambdas[i]) || !(lambdas[i] > 0.0)) bad("lambdas[" + std::to_string(i) + "] must be finite and > 0.");
    }
}

CheyetteModel::CheyetteModel(curve::DiscountCurve curve, CheyetteParams params) : curve_(std::move(curve)), p_(std::move(params)) {
    if (curve_.empty()) throw std::invalid_argument("CheyetteModel: the discount curve is empty.");
    p_.validate();
    const std::size_t m = p_.knots.size();
    seg_start_.reserve(m + 1);
    seg_lambda_.reserve(m + 1);
    seg_y_.reserve(m + 1);
    seg_start_.push_back(0.0);
    seg_y_.push_back({});
    for (std::size_t k = 0; k < m; ++k) {
        seg_lambda_.push_back(p_.lambdas[k]);
        const double lam = p_.lambdas[k];
        seg_y_.push_back(propagate_y(seg_y_.back(), lam * lam, p_.knots[k] - seg_start_.back()));
        seg_start_.push_back(p_.knots[k]);
    }
    seg_lambda_.push_back(p_.lambdas.back());
}

double CheyetteModel::lambda(double t) const {
    if (!(t >= 0.0) || !std::isfinite(t)) throw std::invalid_argument("CheyetteModel::lambda: t must be finite and >= 0.");
    const auto s = static_cast<std::size_t>(std::lower_bound(p_.knots.begin(), p_.knots.end(), t) - p_.knots.begin());
    return seg_lambda_[s];
}

Eigen::Matrix2d CheyetteModel::sigma_r(double t, double x1, double x2) const {
    const double a = phi(x1 + x2) * lambda(t);
    Eigen::Matrix2d s;
    s << a, 0.0, a * p_.c * p_.rho, a * p_.c * std::sqrt(1.0 - p_.rho * p_.rho);
    return s;
}

std::array<double, 2> CheyetteModel::G(double t, double T) const {
    if (!std::isfinite(t) || !std::isfinite(T) || t < 0.0) throw std::invalid_argument("CheyetteModel::G: t must be finite and >= 0.");
    if (T < t - 1e-12) throw std::invalid_argument("CheyetteModel::G: the maturity T must be >= t.");
    const double tau = std::max(T - t, 0.0);
    return {cheyette_G(p_.kappa1, tau), cheyette_G(p_.kappa2, tau)};
}

double CheyetteModel::zcb(double t, double T, double x1, double x2, const CheyetteY& y) const {
    const auto g = G(t, T);
    const double q = 0.5 * (g[0] * g[0] * y.y11 + 2.0 * g[0] * g[1] * y.y12 + g[1] * g[1] * y.y22);
    return curve_.df(T) / curve_.df(t) * std::exp(-g[0] * x1 - g[1] * x2 - q);
}

namespace {
// e = exp(-z) and ratio = (1 - exp(-z)) / z from one expm1 (series for |z| < 1e-6).
inline void decay(double z, double& e, double& ratio) noexcept {
    if (std::abs(z) < 1e-6) {
        e = std::exp(-z);
        ratio = 1.0 - 0.5 * z + z * z / 6.0;
    } else {
        const double em = std::expm1(-z);
        e = 1.0 + em;
        ratio = -em / z;
    }
}
} // namespace

CheyetteY CheyetteModel::propagate_y(const CheyetteY& y0, double var, double dt) const noexcept {
    const double k1 = p_.kappa1, k2 = p_.kappa2;
    double e11, r11, e12, r12, e22, r22;
    decay(2.0 * k1 * dt, e11, r11);
    decay((k1 + k2) * dt, e12, r12);
    decay(2.0 * k2 * dt, e22, r22);
    CheyetteY y;
    y.y11 = e11 * y0.y11 + var * dt * r11;
    y.y12 = e12 * y0.y12 + var * p_.c * p_.rho * dt * r12;
    y.y22 = e22 * y0.y22 + var * p_.c * p_.c * dt * r22;
    return y;
}

CheyetteY CheyetteModel::y_bar(double t) const {
    if (!(t >= 0.0) || !std::isfinite(t)) throw std::invalid_argument("CheyetteModel::y_bar: t must be finite and >= 0.");
    const auto s = static_cast<std::size_t>(std::lower_bound(p_.knots.begin(), p_.knots.end(), t) - p_.knots.begin());
    const double lam = seg_lambda_[s];
    return propagate_y(seg_y_[s], lam * lam, t - seg_start_[s]);
}

} // namespace rvx::model
