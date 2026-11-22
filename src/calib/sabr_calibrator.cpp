#include "rvx/calib/sabr_calibrator.hpp"

// GCC 16 with -march=native (AVX512) reports a false -Wmaybe-uninitialized inside Eigen's GEMM kernel for the J'J product in
// levenberg_marquardt; the diagnostic is located in Eigen's header, so it is silenced around the Eigen includes.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include "rvx/math/optimize.hpp"

#include <Eigen/Dense>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace rvx::calib {

const char* to_string(CalibrationStatus s) noexcept {
    switch (s) {
    case CalibrationStatus::Converged: return "converged";
    case CalibrationStatus::Stalled: return "stalled";
    case CalibrationStatus::MaxIter: return "max_iter";
    }
    return "unknown";
}

const char* to_string(AlphaMode m) noexcept { return m == AlphaMode::Free ? "free" : "atm_exact"; }

void SabrBounds::validate() const {
    if (!(alpha_min > 0.0) || !(alpha_max > alpha_min) || !std::isfinite(alpha_max))
        throw std::invalid_argument("SabrBounds: need 0 < alpha_min < alpha_max.");
    if (!(nu_min > 0.0) || !(nu_max > nu_min) || !std::isfinite(nu_max))
        throw std::invalid_argument("SabrBounds: need 0 < nu_min < nu_max.");
    if (!(rho_max > 0.0) || !(rho_max < 1.0)) throw std::invalid_argument("SabrBounds: need 0 < rho_max < 1.");
}

namespace {

constexpr double kBoundFlag = 1e-3; // fraction of the (log-)box width counted as "at the bound"
constexpr double kPenaltyBp = 1e4;  // residual returned for parameter sets the model rejects

double logistic(double t) { return t >= 0 ? 1.0 / (1.0 + std::exp(-t)) : std::exp(t) / (1.0 + std::exp(t)); }

// Positive parameter in [lo, hi] <-> theta (log-scale logistic).
double pos_from(double t, double lo, double hi) {
    // clamp: exp(log(lo)) can round one ulp outside the box
    return std::clamp(std::exp(std::log(lo) + (std::log(hi) - std::log(lo)) * logistic(t)), lo, hi);
}
double pos_frac(double v, double lo, double hi) { return (std::log(v) - std::log(lo)) / (std::log(hi) - std::log(lo)); }
double pos_to(double v, double lo, double hi) {
    const double u = pos_frac(v, lo, hi);
    return std::log(u / (1.0 - u));
}

struct Mapper {
    SabrBounds bd;
    [[nodiscard]] double alpha_from(double th) const { return pos_from(th, bd.alpha_min, bd.alpha_max); }
    [[nodiscard]] double nu_from(double th) const { return pos_from(th, bd.nu_min, bd.nu_max); }
    [[nodiscard]] double rho_from(double th) const { return bd.rho_max * std::tanh(th); }
    [[nodiscard]] double alpha_to(double v) const { return pos_to(v, bd.alpha_min, bd.alpha_max); }
    [[nodiscard]] double nu_to(double v) const { return pos_to(v, bd.nu_min, bd.nu_max); }
    [[nodiscard]] double rho_to(double v) const { return std::atanh(v / bd.rho_max); }
};

bool flagged(double frac) { return frac < kBoundFlag || frac > 1.0 - kBoundFlag; }

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("calibrate_sabr: " + what); }

} // namespace

SabrCalibrationResult calibrate_sabr(const SmileQuotes& q, const SabrCalibrationOptions& opt) {
    const bool atm_mode = opt.alpha_mode == AlphaMode::AtmExact;
    const std::size_t n = q.strikes.size();
    const double F = q.forward, T = q.expiry, beta = opt.beta, shift = opt.shift;

    // ---- input checks ----
    if (!std::isfinite(T) || !(T > 0.0)) bad("expiry must be finite and > 0.");
    if (!std::isfinite(q.tenor) || !(q.tenor >= 0.0)) bad("tenor must be finite and >= 0.");
    if (!std::isfinite(F)) bad("forward must be finite.");
    if (!std::isfinite(beta) || !(beta >= 0.0 && beta <= 1.0)) bad("beta must lie in [0, 1].");
    if (!std::isfinite(shift) || !(shift >= 0.0)) bad("shift must be finite and >= 0.");
    if (q.normal_vols.size() != n)
        bad("normal_vols has " + std::to_string(q.normal_vols.size()) + " entries for " + std::to_string(n) + " strikes.");
    const std::size_t min_quotes = atm_mode ? 3 : 4;
    if (n < min_quotes)
        bad("need at least " + std::to_string(min_quotes) + " strikes in " + std::string(to_string(opt.alpha_mode)) +
            " mode, got " + std::to_string(n) + ".");
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(q.strikes[i])) bad("strikes[" + std::to_string(i) + "] must be finite.");
        if (i > 0 && !(q.strikes[i] > q.strikes[i - 1])) bad("strikes must be strictly increasing (index " + std::to_string(i) + ").");
        if (!std::isfinite(q.normal_vols[i]) || !(q.normal_vols[i] > 0.0))
            bad("normal_vols[" + std::to_string(i) + "] must be finite and > 0.");
    }
    if (!q.weights.empty() && q.weights.size() != n)
        bad("weights has " + std::to_string(q.weights.size()) + " entries for " + std::to_string(n) + " strikes.");
    Eigen::VectorXd sqrt_w = Eigen::VectorXd::Ones(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < q.weights.size(); ++i) {
        if (!std::isfinite(q.weights[i]) || !(q.weights[i] > 0.0)) bad("weights[" + std::to_string(i) + "] must be finite and > 0.");
        sqrt_w(static_cast<Eigen::Index>(i)) = std::sqrt(q.weights[i]);
    }
    if (beta > 0.0) {
        if (!(F + shift > 0.0)) bad("beta > 0 requires forward + shift > 0.");
        if (!(q.strikes.front() + shift > 0.0)) bad("beta > 0 requires strike + shift > 0 for every strike.");
    }
    if (opt.max_iter <= 0) bad("max_iter must be > 0.");
    opt.bounds.validate();
    const Mapper map{opt.bounds};
    const auto& bd = opt.bounds;

    // ---- ATM vol: quote at K = F, else linear interpolation (flat extrapolation only used as a start guess in Free mode) ----
    double atm_vol = std::numeric_limits<double>::quiet_NaN();
    double atm_guess;
    {
        const auto& K = q.strikes;
        const auto& V = q.normal_vols;
        bool inside = F >= K.front() - 1e-10 && F <= K.back() + 1e-10;
        std::size_t hit = n;
        for (std::size_t i = 0; i < n; ++i)
            if (std::abs(K[i] - F) <= 1e-10) hit = i;
        if (hit < n) {
            atm_guess = V[hit];
        } else if (F <= K.front()) {
            atm_guess = V.front();
        } else if (F >= K.back()) {
            atm_guess = V.back();
        } else {
            const auto j = static_cast<std::size_t>(std::upper_bound(K.begin(), K.end(), F) - K.begin()); // K[j-1] < F < K[j]
            const double w = (F - K[j - 1]) / (K[j] - K[j - 1]);
            atm_guess = (1.0 - w) * V[j - 1] + w * V[j];
        }
        if (inside) atm_vol = atm_guess;
        if (atm_mode && !inside) bad("the forward lies outside the quoted strikes: the ATM vol cannot be interpolated (AtmExact).");
    }

    // ---- starts ----
    struct Start {
        double alpha, rho, nu;
    };
    std::vector<Start> starts;
    {
        // curvature estimate: sigma/sigma_atm = a0 + b u + c u^2, u = (K - F)/sigma_atm.
        double nu_c = 0.3, rho_c = -0.3;
        {
            Eigen::MatrixXd A(static_cast<Eigen::Index>(n), 3);
            Eigen::VectorXd y(static_cast<Eigen::Index>(n));
            for (std::size_t i = 0; i < n; ++i) {
                const double u = (q.strikes[i] - F) / atm_guess;
                A.row(static_cast<Eigen::Index>(i)) << 1.0, u, u * u;
                y(static_cast<Eigen::Index>(i)) = q.normal_vols[i] / atm_guess;
            }
            const Eigen::Vector3d coef = A.colPivHouseholderQr().solve(y);
            const double b = coef(1), c = coef(2);
            const double nu2 = 6.0 * (c + b * b);
            if (std::isfinite(nu2) && nu2 > 0.0) {
                nu_c = std::clamp(std::sqrt(nu2), 2.0 * bd.nu_min, 0.9 * bd.nu_max);
                rho_c = std::clamp(2.0 * b / nu_c, -0.9 * bd.rho_max, 0.9 * bd.rho_max);
            }
        }
        const double rho_lim = 0.95 * bd.rho_max;
        const double nu_lo = 2.0 * bd.nu_min, nu_hi = 0.9 * bd.nu_max;
        auto builtin = [&](double rho, double nu) {
            starts.push_back({0.0, std::clamp(rho, -rho_lim, rho_lim), std::clamp(nu, nu_lo, nu_hi)});
        };
        builtin(-0.3, nu_c);
        builtin(0.0, 0.2);
        builtin(0.3, 0.5);
        builtin(rho_c, nu_c);
        for (std::size_t i = 0; i < opt.starts.size(); ++i) {
            const auto& s = opt.starts[i];
            const std::string tag = "starts[" + std::to_string(i) + "]: ";
            if (!(std::abs(s.rho) < bd.rho_max)) bad(tag + "|rho| must be < the rho bound.");
            if (!(s.nu > bd.nu_min && s.nu < bd.nu_max)) bad(tag + "nu must lie strictly inside the nu bounds.");
            if (!atm_mode && s.alpha > 0.0 && !(s.alpha > bd.alpha_min && s.alpha < bd.alpha_max))
                bad(tag + "alpha must lie strictly inside the alpha bounds.");
            starts.push_back({atm_mode ? 0.0 : s.alpha, s.rho, s.nu});
        }
    }

    // ---- residuals ----
    const auto ni = static_cast<Eigen::Index>(n);
    const Eigen::Index dim = atm_mode ? 2 : 3;
    auto to_params = [&](const Eigen::VectorXd& th, vol::SabrParams& p) -> bool {
        const double rho = map.rho_from(th(dim - 2)), nu = map.nu_from(th(dim - 1));
        double alpha;
        if (atm_mode) {
            try {
                alpha = vol::sabr_atm_alpha(F, T, atm_vol, beta, rho, nu, shift);
            } catch (const std::invalid_argument&) {
                return false;
            }
        } else {
            alpha = map.alpha_from(th(0));
        }
        p = {alpha, beta, rho, nu, shift};
        return true;
    };
    auto model_vol = [&](const vol::SabrParams& p, double K) {
        try {
            return vol::sabr_normal_vol(F, K, T, p);
        } catch (const std::invalid_argument&) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    };
    auto residuals = [&](const Eigen::VectorXd& th) {
        Eigen::VectorXd r(ni);
        vol::SabrParams p;
        const bool ok = to_params(th, p);
        for (Eigen::Index i = 0; i < ni; ++i) {
            const double v = ok ? model_vol(p, q.strikes[static_cast<std::size_t>(i)]) : std::numeric_limits<double>::quiet_NaN();
            const double e = 1e4 * (v - q.normal_vols[static_cast<std::size_t>(i)]);
            r(i) = sqrt_w(i) * (std::isfinite(v) && v > 0.0 ? e : kPenaltyBp);
        }
        return r;
    };

    // ---- LM per start ----
    SabrCalibrationResult best;
    double best_cost = std::numeric_limits<double>::infinity();
    int total_it = 0;
    for (std::size_t k = 0; k < starts.size(); ++k) {
        const auto& s = starts[k];
        Eigen::VectorXd th0(dim);
        th0(dim - 2) = map.rho_to(s.rho);
        th0(dim - 1) = map.nu_to(s.nu);
        if (!atm_mode) {
            double a0 = s.alpha;
            if (!(a0 > 0.0)) {
                try {
                    a0 = vol::sabr_atm_alpha(F, T, atm_guess, beta, s.rho, s.nu, shift);
                } catch (const std::invalid_argument&) {
                    a0 = atm_guess / (beta > 0.0 ? std::pow(F + shift, beta) : 1.0);
                }
                a0 = std::clamp(a0, 1.01 * bd.alpha_min, 0.99 * bd.alpha_max);
            }
            th0(0) = map.alpha_to(a0);
        }
        const auto res = math::levenberg_marquardt(residuals, th0, opt.max_iter, opt.tol, 1e-6, opt.gtol);
        total_it += res.iterations;
        vol::SabrParams p;
        if (!std::isfinite(res.fx) || !to_params(res.x, p)) continue;
        SabrStartOutcome out;
        out.params = p;
        out.cost_bp2 = res.fx;
        out.status = res.converged ? CalibrationStatus::Converged : res.stalled ? CalibrationStatus::Stalled : CalibrationStatus::MaxIter;
        out.iterations = res.iterations;
        best.starts.push_back(out);
        if (res.fx < best_cost) {
            best_cost = res.fx;
            best.params = p;
            best.iterations = res.iterations;
            best.status = out.status;
            best.converged = res.converged;
            best.gradient_measure = res.gradient_measure;
            best.best_start = static_cast<int>(best.starts.size()) - 1;
        }
    }
    if (!std::isfinite(best_cost)) throw std::runtime_error("calibrate_sabr: no start produced a finite fit.");
    best.n_starts = static_cast<int>(best.starts.size());
    best.total_iterations = total_it;

    // ---- report ----
    if (!atm_mode && flagged(pos_frac(best.params.alpha, bd.alpha_min, bd.alpha_max))) best.at_bound.emplace_back("alpha");
    if (flagged(0.5 * (best.params.rho / bd.rho_max + 1.0))) best.at_bound.emplace_back("rho");
    if (flagged(pos_frac(best.params.nu, bd.nu_min, bd.nu_max))) best.at_bound.emplace_back("nu");
    double ss = 0.0, wss = 0.0, wsum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double mv = 1e4 * model_vol(best.params, q.strikes[i]);
        const double mk = 1e4 * q.normal_vols[i];
        const double e = mv - mk, w = sqrt_w(static_cast<Eigen::Index>(i)) * sqrt_w(static_cast<Eigen::Index>(i));
        best.model_vols_bp.push_back(mv);
        best.market_vols_bp.push_back(mk);
        best.errors_bp.push_back(e);
        best.max_abs_err_bp = std::max(best.max_abs_err_bp, std::abs(e));
        ss += e * e;
        wss += w * e * e;
        wsum += w;
    }
    best.rmse_bp = std::sqrt(ss / static_cast<double>(n));
    best.weighted_rmse_bp = std::sqrt(wss / wsum);
    best.atm_vol = atm_vol;
    best.atm_error_bp = std::isfinite(atm_vol) ? 1e4 * (model_vol(best.params, F) - atm_vol) : atm_vol;
    return best;
}

} // namespace rvx::calib
