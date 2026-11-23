#pragma once
// Shared by the Cheyette tests: default parameters, the G2++ state shift and a small MC estimator helper.
#include "rvx/mc/path_model.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/trade/swaption.hpp"

#include "test_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace rvx::test {

// kappa = (0.03, 0.60), rho = -0.6, c = 0.8, phi_min = 0.05 (the desk defaults of the calibrator); lambda piecewise constant on
// the knots 1, 2, 3, 5, 7, 10 (absolute rate units: 55 - 90 bp short-rate vol of factor 1, rising then falling).
inline model::CheyetteParams cheyette_params(double b = 0.0) {
    model::CheyetteParams p;
    p.kappa1 = 0.03;
    p.kappa2 = 0.60;
    p.rho = -0.6;
    p.c = 0.8;
    p.b = b;
    p.phi_min = 0.05;
    p.knots = {1.0, 2.0, 3.0, 5.0, 7.0, 10.0};
    p.lambdas = {0.0055, 0.0065, 0.0075, 0.0085, 0.0080, 0.0070};
    return p;
}

// Constant lambda on one knot (the G2++ limit when b = 0).
inline model::CheyetteParams cheyette_const_params(double lambda, double b = 0.0, double horizon = 30.0) {
    model::CheyetteParams p = cheyette_params(b);
    p.knots = {horizon};
    p.lambdas = {lambda};
    return p;
}

// Mean of x(t) in the phi = 1 model: ds = (y_bar 1 - kappa s) dt, s(0) = 0, for CONSTANT lambda (closed form):
//   s_i(t) = sum_j lambda^2 w_i w_j r_ij / (k_i + k_j) [ (1 - e^{-k_i t}) / k_i - e^{-k_i t} (1 - e^{-k_j t}) / k_j ],
// r_ii = 1, r_12 = rho, w = (1, c). With it, Cheyette(x = s + (x_G, y_G), y_bar) bonds equal G2++(x_G, y_G) bonds.
inline std::array<double, 2> cheyette_mean_shift(const model::CheyetteParams& p, double lambda, double t) {
    const double k[2] = {p.kappa1, p.kappa2};
    const double w[2] = {1.0, p.c};
    std::array<double, 2> s{};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const double r = i == j ? 1.0 : p.rho;
            const double coef = lambda * lambda * w[i] * w[j] * r / (k[i] + k[j]);
            s[static_cast<std::size_t>(i)] +=
                coef * ((1.0 - std::exp(-k[i] * t)) / k[i] - std::exp(-k[i] * t) * (1.0 - std::exp(-k[j] * t)) / k[j]);
        }
    }
    return s;
}

struct Estimate {
    double mean{}, se{};
};

// iid sample: mean and standard error
inline Estimate iid_estimate(const std::vector<double>& v) {
    Stats s;
    for (double x : v) s.add(x);
    return {s.mean(), s.se()};
}

// randomised QMC: the sample is R contiguous groups with independent digital shifts; each group mean is an unbiased estimate
inline Estimate group_estimate(const std::vector<double>& v, std::size_t groups) {
    const std::size_t g = v.size() / groups;
    Stats s;
    for (std::size_t r = 0; r < groups; ++r) {
        double sum = 0.0;
        for (std::size_t i = 0; i < g; ++i) sum += v[r * g + i];
        s.add(sum / static_cast<double>(g));
    }
    return {s.mean(), s.se()};
}

// Deflated payer-swaption payoff (payer = true) or receiver on every path at date index k, from the RatePaths interface only.
inline std::vector<double> deflated_swaption_payoff(const mc::RatePaths& paths, std::size_t k, const trade::EuropeanSwaption& sw) {
    const auto dates = sw.leg.fixed_leg_dates();
    const auto tau = sw.leg.fixed_leg_accruals();
    const std::size_t np = paths.n_paths();
    std::vector<double> p(dates.size() * np);
    paths.zcb(k, dates, p);
    const auto inv_n = paths.inv_numeraire(k);
    std::vector<double> out(np);
    for (std::size_t i = 0; i < np; ++i) {
        double annuity = 0.0;
        for (std::size_t j = 0; j < dates.size(); ++j) annuity += tau[j] * p[j * np + i];
        const double payer_value = 1.0 - p[(dates.size() - 1) * np + i] - sw.strike * annuity; // P(t_k, t_k) = 1
        out[i] = inv_n[i] * std::max(sw.payer ? payer_value : -payer_value, 0.0);
    }
    return out;
}

// Implied normal vol of a price estimate and its standard error (price s.e. / Bachelier vega).
struct VolEstimate {
    double vol{}, se{};
};
inline VolEstimate implied_vol_estimate(const Estimate& price, double F, double K, double T, double annuity, bool payer) {
    const double v = model::bachelier_implied_vol(price.mean, F, K, T, annuity, payer);
    const double h = 1e-6;
    const double vega = (model::bachelier_price(F, K, T, v + h, annuity, payer) - model::bachelier_price(F, K, T, v - h, annuity, payer)) / (2.0 * h);
    return {v, price.se / vega};
}

} // namespace rvx::test
