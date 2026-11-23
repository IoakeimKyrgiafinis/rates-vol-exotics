// Minimal pybind11 module for rvx. Exposes the Bachelier (normal) price, the Phase 1 SABR functions (normal vol, ATM alpha, per-smile
// calibration), the Phase 2 grid Bermudan in the 1-factor LGM and the Phase 3 2-factor Cheyette (calibration to a co-terminal strip, approximate
// swaption vols). Lists / dicts only (no numpy in the MSYS2 Python).
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/cheyette_swaption.hpp"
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

template <class T>
T cheyette_required(const py::dict& d, const char* fn, const char* key) {
    if (!d.contains(key)) throw std::invalid_argument(std::string(fn) + ": missing key '" + key + "'.");
    return d[key].cast<T>();
}

// Calibration of the 2-factor Cheyette model to a co-terminal strip. Input dict: curve_times, curve_dfs, expiries (strictly increasing), end (the common
// end of the swaps), atm_vols (absolute normal vols, one per expiry), offset_vols (list of lists, expiries x offsets); optional freq (1), offsets_bp
// (default [-200, -100, 100, 200]), kappa1 (0.03), kappa2 (0.6), rho (-0.6), c (0.8), phi_min (0.05), mode ('full' | 'fixed_skew'), b (the skew of
// 'fixed_skew', 0), b_min (-20), b_max (40), scan_points, max_iter, b_tol, lambda_min, lambda_max.
// Output dict: b, knots, lambdas (the calibrated model with kappa1, kappa2, rho, c, phi_min), rmse_bp, max_atm_error_bp, objective, at_bound, status
// ('converged' | 'stalled' | 'max_iter'), outer_iterations, n_objective_evaluations, violations, offsets_bp, cells (list of dicts: expiry, tenor, forward,
// annuity, lambda, target_vol, model_vol, atm_error_bp, strikes, target_vols, model_vols, errors_bp, status).
py::dict cheyette_calibrate(const py::dict& in) {
    namespace calib = rvx::calib;
    constexpr const char* fn = "cheyette_calibrate";
    const rvx::curve::DiscountCurve curve(cheyette_required<std::vector<double>>(in, fn, "curve_times"),
                                          cheyette_required<std::vector<double>>(in, fn, "curve_dfs"));
    const auto expiries = cheyette_required<std::vector<double>>(in, fn, "expiries");
    const double end = cheyette_required<double>(in, fn, "end");
    const int freq = get_or<int>(in, "freq", 1);
    std::vector<rvx::trade::EuropeanSwaption> strip;
    for (const double e : expiries) strip.push_back({e, rvx::trade::FixedLeg{e, end, freq}, 0.0, true, 1.0});
    const auto atm_vols = cheyette_required<std::vector<double>>(in, fn, "atm_vols");
    const auto offset_vols = cheyette_required<std::vector<std::vector<double>>>(in, fn, "offset_vols");

    calib::CheyetteCalibOptions o;
    o.kappa1 = get_or<double>(in, "kappa1", o.kappa1);
    o.kappa2 = get_or<double>(in, "kappa2", o.kappa2);
    o.rho = get_or<double>(in, "rho", o.rho);
    o.c = get_or<double>(in, "c", o.c);
    o.phi_min = get_or<double>(in, "phi_min", o.phi_min);
    o.offsets_bp = get_or<std::vector<double>>(in, "offsets_bp", o.offsets_bp);
    const std::string mode = get_or<std::string>(in, "mode", "full");
    if (mode == "full") o.mode = calib::CheyetteCalibMode::Full;
    else if (mode == "fixed_skew") o.mode = calib::CheyetteCalibMode::FixedSkew;
    else throw std::invalid_argument("cheyette_calibrate: mode must be 'full' or 'fixed_skew'.");
    o.fixed_b = get_or<double>(in, "b", o.fixed_b);
    o.b_min = get_or<double>(in, "b_min", o.b_min);
    o.b_max = get_or<double>(in, "b_max", o.b_max);
    o.scan_points = get_or<int>(in, "scan_points", o.scan_points);
    o.max_iter = get_or<int>(in, "max_iter", o.max_iter);
    o.b_tol = get_or<double>(in, "b_tol", o.b_tol);
    o.lambda_min = get_or<double>(in, "lambda_min", o.lambda_min);
    o.lambda_max = get_or<double>(in, "lambda_max", o.lambda_max);

    const auto r = calib::calibrate_cheyette_to_vols(curve, strip, atm_vols, offset_vols, o);
    const auto& p = r.model.params();
    py::dict out;
    out["b"] = r.b;
    out["kappa1"] = p.kappa1;
    out["kappa2"] = p.kappa2;
    out["rho"] = p.rho;
    out["c"] = p.c;
    out["phi_min"] = p.phi_min;
    out["knots"] = p.knots;
    out["lambdas"] = p.lambdas;
    out["rmse_bp"] = r.rmse_bp;
    out["max_atm_error_bp"] = r.max_atm_error_bp;
    out["objective"] = r.objective;
    out["at_bound"] = r.at_bound;
    out["status"] = std::string(calib::to_string(r.status));
    out["outer_iterations"] = r.outer_iterations;
    out["n_objective_evaluations"] = r.n_objective_evaluations;
    out["violations"] = r.violations;
    out["offsets_bp"] = r.offsets_bp;
    py::list cells;
    for (const auto& c : r.cells) {
        py::dict d;
        d["expiry"] = c.expiry;
        d["tenor"] = c.tenor;
        d["forward"] = c.forward;
        d["annuity"] = c.annuity;
        d["lambda"] = c.lambda;
        d["target_vol"] = c.target_vol;
        d["model_vol"] = c.model_vol;
        d["atm_error_bp"] = c.atm_error_bp;
        d["strikes"] = c.strikes;
        d["target_vols"] = c.target_vols;
        d["model_vols"] = c.model_vols;
        d["errors_bp"] = c.errors_bp;
        d["status"] = std::string(calib::to_string(c.status));
        cells.append(d);
    }
    out["cells"] = cells;
    return out;
}

// Approximate European swaption vols in the 2-factor Cheyette model. Input dict: curve_times, curve_dfs, knots, lambdas (the model), expiry, end;
// optional freq (1), kappa1 (0.03), kappa2 (0.6), rho (-0.6), c (0.8), b (0), phi_min (0.05), max_panel (1), and the strikes as either strikes (absolute
// rates) or offsets_bp (from the forward swap rate); with neither, the ATM strike. The vol is read from the out-of-the-money side (payer at strikes >=
// the forward, receiver below). Output dict: forward, annuity, strikes, vols (absolute normal vols, NaN if the price is outside the no-arbitrage
// range), prices (payer value per unit notional at every strike), skew (b_bar), total_variance, gaussian_vol, centring_mu.
py::dict cheyette_swaption_vol(const py::dict& in) {
    constexpr const char* fn = "cheyette_swaption_vol";
    const rvx::curve::DiscountCurve curve(cheyette_required<std::vector<double>>(in, fn, "curve_times"),
                                          cheyette_required<std::vector<double>>(in, fn, "curve_dfs"));
    rvx::model::CheyetteParams p;
    p.kappa1 = get_or<double>(in, "kappa1", p.kappa1);
    p.kappa2 = get_or<double>(in, "kappa2", p.kappa2);
    p.rho = get_or<double>(in, "rho", p.rho);
    p.c = get_or<double>(in, "c", p.c);
    p.b = get_or<double>(in, "b", p.b);
    p.phi_min = get_or<double>(in, "phi_min", p.phi_min);
    p.knots = cheyette_required<std::vector<double>>(in, fn, "knots");
    p.lambdas = cheyette_required<std::vector<double>>(in, fn, "lambdas");
    const rvx::model::CheyetteModel model(curve, p);
    const double expiry = cheyette_required<double>(in, fn, "expiry");
    const double end = cheyette_required<double>(in, fn, "end");
    const rvx::trade::FixedLeg leg{expiry, end, get_or<int>(in, "freq", 1)};
    rvx::model::CheyetteApproxOptions opt;
    opt.max_panel = get_or<double>(in, "max_panel", opt.max_panel);
    const rvx::model::CheyetteSwaptionApprox ap(model, leg, opt);

    std::vector<double> strikes;
    if (in.contains("strikes")) {
        strikes = in["strikes"].cast<std::vector<double>>();
    } else if (in.contains("offsets_bp")) {
        for (const double d : in["offsets_bp"].cast<std::vector<double>>()) strikes.push_back(ap.forward() + 1e-4 * d);
    } else {
        strikes.push_back(ap.forward());
    }
    std::vector<double> vols, prices;
    for (const double K : strikes) {
        vols.push_back(ap.price(K, K >= ap.forward()).implied_vol);
        prices.push_back(ap.price(K, true).price);
    }
    py::dict out;
    out["forward"] = ap.forward();
    out["annuity"] = ap.annuity();
    out["strikes"] = strikes;
    out["vols"] = vols;
    out["prices"] = prices;
    out["skew"] = ap.skew();
    out["total_variance"] = ap.total_variance();
    out["gaussian_vol"] = ap.gaussian_vol();
    out["centring_mu"] = ap.centring_mu();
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

    m.def("cheyette_calibrate", &cheyette_calibrate, py::arg("strip"),
          "2-factor Cheyette calibration to a co-terminal strip: lambda(t) bootstrapped to the ATM vols with the approximate swaption formula, the "
          "skew b fitted to the vols at the strike offsets. Input dict: curve_times, curve_dfs, expiries, end, atm_vols, offset_vols (expiries x "
          "offsets, absolute normal vols); optional freq (1), offsets_bp ([-200, -100, 100, 200]), kappa1 (0.03), kappa2 (0.6), rho (-0.6), c (0.8), "
          "phi_min (0.05), mode ('full' | 'fixed_skew'), b (the fixed skew), b_min (-20), b_max (40), scan_points, max_iter, b_tol, lambda_min, "
          "lambda_max. Output dict: b, knots, lambdas, kappa1, kappa2, rho, c, phi_min, rmse_bp, max_atm_error_bp, at_bound, status ('converged' | "
          "'stalled' | 'max_iter'), violations, cells (list of dicts with the per-expiry lambda, ATM error and errors per offset), ... Raises "
          "ValueError on invalid input.");

    m.def("cheyette_swaption_vol", &cheyette_swaption_vol, py::arg("swaption"),
          "Approximate European swaption vols in the 2-factor Cheyette model (frozen gradient, projected skew, annuity-measure centring). Input dict: "
          "curve_times, curve_dfs, knots, lambdas, expiry, end; optional freq (1), kappa1 (0.03), kappa2 (0.6), rho (-0.6), c (0.8), b (0), phi_min "
          "(0.05), max_panel (1), strikes or offsets_bp (from the forward; default ATM). Output dict: forward, annuity, strikes, vols (absolute normal "
          "vols), prices (payer), skew, total_variance, gaussian_vol, centring_mu. Raises ValueError on invalid input.");
}
