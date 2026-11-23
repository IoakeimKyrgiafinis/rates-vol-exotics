// Minimal pybind11 module for rvx. Exposes the Bachelier (normal) price, the Phase 1 SABR functions (normal vol, ATM alpha, per-smile
// calibration) and the Phase 2 grid Bermudan in the 1-factor LGM. Lists / dicts only (no numpy in the MSYS2 Python).
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

template <class T>
T get_or(const py::dict& d, const char* key, T fallback) {
    return d.contains(key) ? d[key].cast<T>() : fallback;
}

template <class T>
T get_required(const py::dict& d, const char* key) {
    if (!d.contains(key)) throw std::invalid_argument(std::string("calibrate_smile: missing key '") + key + "'.");
    return d[key].cast<T>();
}

py::dict calibrate_smile(const py::dict& smile) {
    namespace calib = rvx::calib;
    calib::SmileQuotes q;
    q.expiry = get_required<double>(smile, "expiry");
    q.tenor = get_or<double>(smile, "tenor", 0.0);
    q.forward = get_required<double>(smile, "forward");
    q.strikes = get_required<std::vector<double>>(smile, "strikes");
    q.normal_vols = get_required<std::vector<double>>(smile, "normal_vols");
    q.weights = get_or<std::vector<double>>(smile, "weights", {});

    calib::SabrCalibrationOptions opt;
    opt.beta = get_or<double>(smile, "beta", 0.0);
    opt.shift = get_or<double>(smile, "shift", 0.0);
    const std::string mode = get_or<std::string>(smile, "alpha_mode", "atm_exact");
    if (mode == "atm_exact") opt.alpha_mode = calib::AlphaMode::AtmExact;
    else if (mode == "free") opt.alpha_mode = calib::AlphaMode::Free;
    else throw std::invalid_argument("calibrate_smile: alpha_mode must be 'atm_exact' or 'free'.");
    opt.max_iter = get_or<int>(smile, "max_iter", opt.max_iter);
    if (smile.contains("starts"))
        for (const auto& item : smile["starts"].cast<py::list>()) {
            const auto s = item.cast<py::dict>();
            opt.starts.push_back({get_or<double>(s, "alpha", 0.0), get_required<double>(s, "rho"), get_required<double>(s, "nu")});
        }

    const auto r = calib::calibrate_sabr(q, opt);
    py::dict out;
    out["alpha"] = r.params.alpha;
    out["beta"] = r.params.beta;
    out["rho"] = r.params.rho;
    out["nu"] = r.params.nu;
    out["shift"] = r.params.shift;
    out["rmse_bp"] = r.rmse_bp;
    out["weighted_rmse_bp"] = r.weighted_rmse_bp;
    out["max_abs_err_bp"] = r.max_abs_err_bp;
    out["model_vols_bp"] = r.model_vols_bp;
    out["market_vols_bp"] = r.market_vols_bp;
    out["errors_bp"] = r.errors_bp;
    out["atm_vol"] = r.atm_vol;
    out["atm_error_bp"] = r.atm_error_bp;
    out["status"] = std::string(calib::to_string(r.status));
    out["converged"] = r.converged;
    out["gradient_measure"] = r.gradient_measure;
    out["at_bound"] = r.at_bound;
    out["iterations"] = r.iterations;
    out["total_iterations"] = r.total_iterations;
    out["n_starts"] = r.n_starts;
    out["best_start"] = r.best_start;
    return out;
}

template <class T>
T lgm_required(const py::dict& d, const char* key) {
    if (!d.contains(key)) throw std::invalid_argument(std::string("lgm_bermudan: missing key '") + key + "'.");
    return d[key].cast<T>();
}

// Grid Bermudan in the 1-factor LGM. Input dict: curve_times, curve_dfs (the discount curve), kappa, exercise_times, end, strike; optional
// freq (1), payer (True), notional (1), n_x (401), n_quad (48), n_sd (7), quadrature ('kink_split' | 'gauss_hermite') and the model as either
//   knots + zeta (zeta(t) piecewise linear, zeta(0) = 0), or
//   normal_vols (one absolute normal vol per exercise date for the co-terminal swaption at the Bermudan's strike): the model is calibrated.
// Output dict: price, europeans (co-terminal closed forms), max_european, argmax_european, switch_premium, boundary (list of dicts: time,
// status, x_star, swap_rate), grid_half_width and the model (knots, zeta); with normal_vols also calibration (list of dicts per exercise).
py::dict lgm_bermudan(const py::dict& in) {
    namespace calib = rvx::calib;
    namespace model = rvx::model;
    namespace trade = rvx::trade;
    const rvx::curve::DiscountCurve curve(lgm_required<std::vector<double>>(in, "curve_times"), lgm_required<std::vector<double>>(in, "curve_dfs"));
    const double kappa = lgm_required<double>(in, "kappa");
    trade::BermudanSwaption b;
    b.exercise_times = lgm_required<std::vector<double>>(in, "exercise_times");
    b.end = lgm_required<double>(in, "end");
    b.strike = lgm_required<double>(in, "strike");
    b.freq = get_or<int>(in, "freq", 1);
    b.payer = get_or<bool>(in, "payer", true);
    b.notional = get_or<double>(in, "notional", 1.0);
    b.validate();

    model::LgmGridOptions opt;
    opt.n_x = get_or<int>(in, "n_x", opt.n_x);
    opt.n_quad = get_or<int>(in, "n_quad", opt.n_quad);
    opt.n_sd = get_or<double>(in, "n_sd", opt.n_sd);
    const std::string quad = get_or<std::string>(in, "quadrature", "kink_split");
    if (quad == "kink_split") opt.quadrature = model::LgmQuadrature::KinkSplit;
    else if (quad == "gauss_hermite") opt.quadrature = model::LgmQuadrature::GaussHermite;
    else throw std::invalid_argument("lgm_bermudan: quadrature must be 'kink_split' or 'gauss_hermite'.");

    py::dict out;
    std::optional<model::LgmModel> lgm;
    if (in.contains("normal_vols")) {
        std::vector<trade::EuropeanSwaption> strip;
        for (std::size_t k = 0; k < b.n_exercises(); ++k) strip.push_back(b.coterminal(k));
        const auto cal = calib::calibrate_lgm_to_vols(curve, strip, in["normal_vols"].cast<std::vector<double>>(), kappa);
        py::list cells;
        for (const auto& c : cal.cells) {
            py::dict d;
            d["expiry"] = c.expiry;
            d["zeta"] = c.zeta;
            d["alpha"] = c.alpha;
            d["target_vol"] = c.target_vol;
            d["model_vol"] = c.model_vol;
            d["price_error"] = c.price_error;
            d["status"] = std::string(calib::to_string(c.status));
            cells.append(d);
        }
        out["calibration"] = cells;
        lgm.emplace(cal.model);
    } else {
        lgm.emplace(curve, kappa, lgm_required<std::vector<double>>(in, "knots"), lgm_required<std::vector<double>>(in, "zeta"));
    }
    const auto r = model::lgm_bermudan_price(*lgm, b, opt);
    out["price"] = r.price;
    out["europeans"] = r.european;
    out["max_european"] = r.max_european;
    out["argmax_european"] = r.argmax_european;
    out["switch_premium"] = r.switch_premium;
    out["grid_half_width"] = r.grid_half_width;
    py::list boundary;
    for (const auto& bd : r.boundary) {
        py::dict d;
        d["time"] = bd.time;
        d["status"] = std::string(model::to_string(bd.status));
        d["x_star"] = bd.x_star;
        d["swap_rate"] = bd.swap_rate;
        boundary.append(d);
    }
    out["boundary"] = boundary;
    out["knots"] = lgm->knots();
    out["zeta"] = lgm->zeta_values();
    return out;
}

} // namespace

PYBIND11_MODULE(_rvx, m) {
    m.doc() = "rvx: rates volatility and exotics (C++20 core) Python bindings.";

    m.def("bachelier_price", &rvx::model::bachelier_price, py::arg("F"), py::arg("K"), py::arg("T"),
          py::arg("sigma"), py::arg("annuity"), py::arg("is_call"),
          "Bachelier (normal) price of a European option on forward F with absolute normal vol sigma "
          "over time T, scaled by the annuity. Raises ValueError for T < 0, sigma < 0 or annuity <= 0.");

    m.def(
        "sabr_normal_vol",
        [](double F, double K, double T, double alpha, double beta, double rho, double nu, double shift) {
            return rvx::vol::sabr_normal_vol(F, K, T, rvx::vol::SabrParams{alpha, beta, rho, nu, shift});
        },
        py::arg("F"), py::arg("K"), py::arg("T"), py::arg("alpha"), py::arg("beta"), py::arg("rho"), py::arg("nu"),
        py::arg("shift") = 0.0,
        "Hagan et al. (2002) SABR normal (Bachelier) vol expansion, absolute units (0.01 = 100 bp), shifted SABR. "
        "Raises ValueError for invalid parameters or beta > 0 with F + shift <= 0 or K + shift <= 0.");

    m.def("sabr_atm_alpha", &rvx::vol::sabr_atm_alpha, py::arg("F"), py::arg("T"), py::arg("sigma_atm"), py::arg("beta"),
          py::arg("rho"), py::arg("nu"), py::arg("shift") = 0.0,
          "The alpha (smallest positive root of the ATM cubic) for which sabr_normal_vol(F, F, T, ...) equals sigma_atm. "
          "Raises ValueError for invalid inputs or when no positive root exists.");

    m.def("calibrate_smile", &calibrate_smile, py::arg("smile"),
          "Levenberg-Marquardt SABR fit of one smile. Input dict: expiry, forward, strikes, normal_vols (absolute units); optional "
          "tenor, weights, beta (0), shift (0), alpha_mode ('atm_exact' | 'free'), max_iter, starts (list of {alpha, rho, nu}). "
          "Output dict: alpha, beta, rho, nu, shift, rmse_bp, max_abs_err_bp, model_vols_bp, errors_bp, status "
          "('converged' | 'stalled' | 'max_iter'), at_bound, iterations, ... Raises ValueError on invalid input.");

    m.def("lgm_bermudan", &lgm_bermudan, py::arg("trade"),
          "Bermudan swaption on a deterministic grid in the 1-factor LGM. Input dict: curve_times, curve_dfs, kappa, exercise_times, end, strike; "
          "optional freq (1), payer (True), notional (1), n_x (401), n_quad (48), n_sd (7), quadrature ('kink_split' | 'gauss_hermite'); the model "
          "is given as knots + zeta, or calibrated to normal_vols (one absolute normal vol per exercise for the co-terminal swaption at the strike). "
          "Output dict: price, europeans, max_european, argmax_european, switch_premium, boundary (list of {time, status, x_star, swap_rate}), "
          "knots, zeta, grid_half_width (and calibration when normal_vols is given). Raises ValueError on invalid input.");
}
