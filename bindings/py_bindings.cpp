// Minimal pybind11 module for rvx. Exposes the Bachelier (normal) price and the Phase 1 SABR functions
// (normal vol, ATM alpha, per-smile calibration). Lists / dicts only (no numpy in the MSYS2 Python).
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/vol/sabr.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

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
}
