#include "rvx/model/lgm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvx::model {

double lgm_H(double kappa, double t) noexcept {
    const double u = kappa * t;
    if (std::abs(u) < 1e-6) return t * (1.0 - 0.5 * u + u * u / 6.0); // next term u^3 / 24 < 4e-20
    return -std::expm1(-u) / kappa;
}

double hull_white_zeta(double kappa, double sigma, double t) noexcept {
    const double u = 2.0 * kappa * t;
    if (std::abs(u) < 1e-6) return sigma * sigma * t * (1.0 + 0.5 * u + u * u / 6.0);
    return sigma * sigma * std::expm1(u) / (2.0 * kappa);
}

LgmModel::LgmModel(curve::DiscountCurve curve, double kappa, std::vector<double> knots, std::vector<double> zeta_values)
    : curve_(std::move(curve)), kappa_(kappa), knots_(std::move(knots)), zeta_(std::move(zeta_values)) {
    if (curve_.empty()) throw std::invalid_argument("LgmModel: discount curve is empty.");
    if (!std::isfinite(kappa_)) throw std::invalid_argument("LgmModel: kappa must be finite.");
    if (knots_.size() != zeta_.size()) throw std::invalid_argument("LgmModel: zeta_values must have the same size as knots.");
    for (std::size_t i = 0; i < knots_.size(); ++i) {
        if (!std::isfinite(knots_[i]) || !(knots_[i] > 0.0))
            throw std::invalid_argument("LgmModel: knots must be finite and > 0 (index " + std::to_string(i) + ").");
        if (i > 0 && !(knots_[i] > knots_[i - 1]))
            throw std::invalid_argument("LgmModel: knots must be strictly increasing (index " + std::to_string(i) + ").");
        if (!std::isfinite(zeta_[i]) || !(zeta_[i] >= 0.0))
            throw std::invalid_argument("LgmModel: zeta_values must be finite and >= 0 (index " + std::to_string(i) + ").");
        if (i > 0 && !(zeta_[i] >= zeta_[i - 1]))
            throw std::invalid_argument("LgmModel: zeta_values must be non-decreasing (index " + std::to_string(i) + ").");
    }
}

LgmModel LgmModel::hull_white(curve::DiscountCurve curve, double kappa, double sigma, std::vector<double> knots) {
    std::vector<double> z(knots.size());
    for (std::size_t i = 0; i < knots.size(); ++i) z[i] = hull_white_zeta(kappa, sigma, knots[i]);
    return LgmModel(std::move(curve), kappa, std::move(knots), std::move(z));
}

double LgmModel::zeta(double t) const {
    if (!std::isfinite(t) || t < 0.0) throw std::invalid_argument("LgmModel::zeta: t must be finite and >= 0.");
    const std::size_t m = knots_.size();
    if (m == 0) return 0.0;
    if (t <= knots_.front()) return zeta_.front() * (t / knots_.front());
    if (t >= knots_.back()) {
        const double slope = m >= 2 ? (zeta_[m - 1] - zeta_[m - 2]) / (knots_[m - 1] - knots_[m - 2]) : zeta_[0] / knots_[0];
        return zeta_.back() + slope * (t - knots_.back());
    }
    const std::size_t i = static_cast<std::size_t>(std::upper_bound(knots_.begin(), knots_.end(), t) - knots_.begin()); // knots_[i-1] <= t < knots_[i]
    const double w = (t - knots_[i - 1]) / (knots_[i] - knots_[i - 1]);
    return zeta_[i - 1] + w * (zeta_[i] - zeta_[i - 1]);
}

double LgmModel::zeta_slope(double t) const {
    if (!std::isfinite(t) || t < 0.0) throw std::invalid_argument("LgmModel::zeta_slope: t must be finite and >= 0.");
    const std::size_t m = knots_.size();
    if (m == 0) return 0.0;
    if (t < knots_.front()) return zeta_.front() / knots_.front();
    if (t >= knots_.back()) return m >= 2 ? (zeta_[m - 1] - zeta_[m - 2]) / (knots_[m - 1] - knots_[m - 2]) : zeta_[0] / knots_[0];
    const std::size_t i = static_cast<std::size_t>(std::upper_bound(knots_.begin(), knots_.end(), t) - knots_.begin());
    return (zeta_[i] - zeta_[i - 1]) / (knots_[i] - knots_[i - 1]);
}

double LgmModel::numeraire(double t, double x) const {
    const double h = H(t);
    return std::exp(h * x + 0.5 * h * h * zeta(t)) / curve_.df(t);
}

LgmZcbCoeffs LgmModel::zcb_coeffs(double t, double T) const {
    if (!(t >= 0.0) || !(T >= t)) throw std::invalid_argument("LgmModel::zcb_coeffs: need 0 <= t <= T.");
    const double ht = H(t), hT = H(T);
    return {curve_.log_df(T) - curve_.log_df(t) - 0.5 * (hT * hT - ht * ht) * zeta(t), hT - ht};
}

LgmZcbCoeffs LgmModel::deflated_zcb_coeffs(double t, double T) const {
    if (!(t >= 0.0) || !(T >= t)) throw std::invalid_argument("LgmModel::deflated_zcb_coeffs: need 0 <= t <= T.");
    const double hT = H(T);
    return {curve_.log_df(T) - 0.5 * hT * hT * zeta(t), hT};
}

} // namespace rvx::model
