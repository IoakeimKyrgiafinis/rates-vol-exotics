// Minimal pybind11 module for rvx. Exposes the Bachelier (normal) price, the Phase 1 SABR functions (normal vol, ATM alpha, per-smile
// calibration), the Phase 2 grid Bermudan in the 1-factor LGM, the Phase 3 2-factor Cheyette (calibration to a co-terminal strip, approximate
// swaption vols) the Phase 4 Longstaff-Schwartz Bermudan with the Andersen-Broadie upper bound and the Phase 5 risk report. Lists / dicts only (no numpy in the MSYS2 Python).
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/lsm_upper.hpp"
#include "rvx/mc/path_generator.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/model/lgm.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/risk/pricer.hpp"
#include "rvx/risk/risk_engine.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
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

template <class T>
T lsm_required(const py::dict& d, const char* key) {
    if (!d.contains(key)) throw std::invalid_argument(std::string("lsm_bermudan: missing key '") + key + "'.");
    return d[key].cast<T>();
}

// Longstaff-Schwartz Bermudan swaption with the Andersen-Broadie upper bound on LGM or 2-factor Cheyette paths. Input dict: curve_times, curve_dfs,
// model ('lgm' | 'cheyette'), the trade (exercise_times, end, strike; optional freq (1), payer (True), notional (1)) and the model:
//   lgm: kappa, knots, zeta (zeta(t) piecewise linear, zeta(0) = 0);
//   cheyette: knots, lambdas; optional kappa1 (0.03), kappa2 (0.6), rho (-0.6), c (0.8), b (0), phi_min (0.05), steps_per_year (24).
// Options: n_regression_paths (16384), n_pricing_paths (16384), replicates (8, Sobol shifts of the pricing set; n_pricing_paths must be a multiple), seed (1), degree (3),
// basis ('auto' = polynomial in S for lgm, + short rate and S r for cheyette | 'one_factor' | 'two_factor'), annuity (False; adds the annuity regressor),
// upper (True), n_outer (500), n_inner (200).
// Output dict: low, low_se (the independent-pricing-set estimate, a lower bound up to MC error), in_sample, in_sample_se, upper, upper_se, gap, gap_se (if upper),
// europeans, europeans_se, max_european, argmax_european, switch_premium, switch_premium_se, exercise_probability, expected_exercise_time and dates (list of dicts:
// time, exercise_probability, itm_fraction, regression_fitted, regression_r2, n_itm_regression, critical_swap_rate).
py::dict lsm_bermudan(const py::dict& in) {
    namespace mc = rvx::mc;
    namespace trade = rvx::trade;
    const rvx::curve::DiscountCurve curve(lsm_required<std::vector<double>>(in, "curve_times"), lsm_required<std::vector<double>>(in, "curve_dfs"));
    trade::BermudanSwaption b;
    b.exercise_times = lsm_required<std::vector<double>>(in, "exercise_times");
    b.end = lsm_required<double>(in, "end");
    b.strike = lsm_required<double>(in, "strike");
    b.freq = get_or<int>(in, "freq", 1);
    b.payer = get_or<bool>(in, "payer", true);
    b.notional = get_or<double>(in, "notional", 1.0);
    b.validate();

    const std::string model_name = lsm_required<std::string>(in, "model");
    if (model_name != "lgm" && model_name != "cheyette") throw std::invalid_argument("lsm_bermudan: model must be 'lgm' or 'cheyette'.");
    const bool lgm = model_name == "lgm";
    const std::size_t n_reg = get_or<std::size_t>(in, "n_regression_paths", 16384);
    const std::size_t n_prc = get_or<std::size_t>(in, "n_pricing_paths", 16384);
    const std::size_t reps = get_or<std::size_t>(in, "replicates", 8);
    const auto seed = get_or<std::uint64_t>(in, "seed", 1);

    mc::LsmOptions opt;
    const std::string basis = get_or<std::string>(in, "basis", "auto");
    if (basis == "auto") opt.basis = lgm ? mc::LsmBasis::one_factor() : mc::LsmBasis::two_factor();
    else if (basis == "one_factor") opt.basis = mc::LsmBasis::one_factor();
    else if (basis == "two_factor") opt.basis = mc::LsmBasis::two_factor();
    else throw std::invalid_argument("lsm_bermudan: basis must be 'auto', 'one_factor' or 'two_factor'.");
    opt.basis.degree = get_or<int>(in, "degree", opt.basis.degree);
    opt.basis.annuity = get_or<bool>(in, "annuity", opt.basis.annuity);
    opt.pricing_replicates = reps;

    mc::LsmResult low;
    std::unique_ptr<mc::PathGenerator> upper_gen;
    if (lgm) {
        const rvx::model::LgmModel m(curve, lsm_required<double>(in, "kappa"), lsm_required<std::vector<double>>(in, "knots"),
                                     lsm_required<std::vector<double>>(in, "zeta"));
        mc::LgmSimOptions a;
        mc::LgmSimOptions p = a;
        p.rqmc_replicates = reps;
        const auto reg = mc::simulate_lgm(m, b.exercise_times, n_reg, seed, a);
        const auto prc = mc::simulate_lgm(m, b.exercise_times, n_prc, seed + 1, p);
        low = mc::lsm_price(b, reg, prc, opt);
        mc::LgmSimOptions g;
        g.rng = mc::RngKind::Pseudo;
        upper_gen = std::make_unique<mc::LgmGenerator>(m, g);
    } else {
        rvx::model::CheyetteParams cp;
        cp.kappa1 = get_or<double>(in, "kappa1", cp.kappa1);
        cp.kappa2 = get_or<double>(in, "kappa2", cp.kappa2);
        cp.rho = get_or<double>(in, "rho", cp.rho);
        cp.c = get_or<double>(in, "c", cp.c);
        cp.b = get_or<double>(in, "b", cp.b);
        cp.phi_min = get_or<double>(in, "phi_min", cp.phi_min);
        cp.knots = lsm_required<std::vector<double>>(in, "knots");
        cp.lambdas = lsm_required<std::vector<double>>(in, "lambdas");
        const rvx::model::CheyetteModel m(curve, cp);
        mc::CheyetteSimOptions a;
        a.steps_per_year = get_or<double>(in, "steps_per_year", a.steps_per_year);
        mc::CheyetteSimOptions p = a;
        p.rqmc_replicates = reps;
        const auto reg = mc::simulate_cheyette(m, b.exercise_times, n_reg, seed, a);
        const auto prc = mc::simulate_cheyette(m, b.exercise_times, n_prc, seed + 1, p);
        low = mc::lsm_price(b, reg, prc, opt);
        mc::CheyetteSimOptions g = a;
        g.rng = mc::RngKind::Pseudo;
        upper_gen = std::make_unique<mc::CheyetteGenerator>(m, g);
    }

    py::dict out;
    out["model"] = model_name;
    out["low"] = low.low;
    out["low_se"] = low.low_se;
    out["in_sample"] = low.in_sample;
    out["in_sample_se"] = low.in_sample_se;
    out["europeans"] = low.european;
    out["europeans_se"] = low.european_se;
    out["max_european"] = low.max_european;
    out["argmax_european"] = low.argmax_european;
    out["switch_premium"] = low.switch_premium;
    out["switch_premium_se"] = low.switch_premium_se;
    out["exercise_probability"] = low.exercise_probability;
    out["expected_exercise_time"] = low.expected_exercise_time;
    py::list dates;
    for (const auto& d : low.dates) {
        py::dict e;
        e["time"] = d.time;
        e["exercise_probability"] = d.exercise_probability;
        e["itm_fraction"] = d.itm_fraction;
        e["regression_fitted"] = d.regression_fitted;
        e["regression_r2"] = d.regression_r2;
        e["n_itm_regression"] = d.n_itm_regression;
        e["critical_swap_rate"] = d.critical_swap_rate;
        dates.append(e);
    }
    out["dates"] = dates;
    if (get_or<bool>(in, "upper", true)) {
        mc::LsmUpperOptions uo;
        uo.n_outer = get_or<std::size_t>(in, "n_outer", uo.n_outer);
        uo.n_inner = get_or<std::size_t>(in, "n_inner", uo.n_inner);
        const auto u = mc::lsm_upper_bound(low, *upper_gen, seed + 2, uo);
        out["upper"] = u.upper;
        out["upper_se"] = u.upper_se;
        out["gap"] = u.gap;
        out["gap_se"] = u.gap_se;
        out["outer_policy_value"] = u.outer_policy_value;
        out["outer_policy_value_se"] = u.outer_policy_value_se;
        out["n_outer"] = u.n_outer;
        out["n_inner"] = u.n_inner;
    }
    return out;
}

template <class T>
T risk_required(const py::dict& d, const char* key) {
    if (!d.contains(key)) throw std::invalid_argument(std::string("risk_report: missing key '") + key + "'.");
    return d[key].cast<T>();
}

py::list matrix_list(const std::vector<double>& flat, std::size_t rows, std::size_t cols) {
    py::list out;
    for (std::size_t i = 0; i < rows; ++i) {
        py::list row;
        for (std::size_t j = 0; j < cols; ++j) row.append(i * cols + j < flat.size() ? flat[i * cols + j] : 0.0);
        out.append(row);
    }
    return out;
}

py::dict trade_risk_dict(const rvx::risk::TradeRisk& t) {
    py::dict d;
    d["id"] = t.id;
    d["description"] = t.description;
    d["pricer"] = t.pricer;
    d["quantity"] = t.quantity;
    d["notional"] = t.notional;
    d["price"] = t.price;
    d["price_se"] = t.price_se;
    d["pillar_tenors"] = t.pillar_tenors;
    d["dv01"] = t.dv01;
    d["dv01_parallel"] = t.dv01_parallel;
    d["dv01_parallel_se"] = t.dv01_parallel_se;
    d["dv01_bucket_sum"] = t.dv01_bucket_sum;
    d["dv01_sum_minus_parallel"] = t.dv01_sum_minus_parallel;
    d["gamma"] = t.gamma;
    d["gamma_se"] = t.gamma_se;
    d["expiries"] = t.expiries;
    d["tenors"] = t.tenors;
    d["vega"] = matrix_list(t.vega, t.expiries.size(), t.tenors.size());
    d["vega_parallel"] = t.vega_parallel;
    d["vega_parallel_se"] = t.vega_parallel_se;
    d["vega_bucket_sum"] = t.vega_bucket_sum;
    d["vega_sum_minus_parallel"] = t.vega_sum_minus_parallel;
    d["rho_risk"] = matrix_list(t.rho_risk, t.expiries.size(), t.tenors.size());
    d["nu_risk"] = matrix_list(t.nu_risk, t.expiries.size(), t.tenors.size());
    py::dict dyn;
    for (const auto& x : t.dynamics_delta) dyn[rvx::risk::to_string(x.dynamics)] = x.delta;
    d["dynamics_delta"] = dyn;
    d["has_held"] = t.has_held;
    d["dv01_held"] = t.dv01_held;
    d["dv01_parallel_held"] = t.dv01_parallel_held;
    d["gamma_held"] = t.gamma_held;
    return d;
}

py::dict risk_report(const py::dict& in) {
    namespace risk = rvx::risk;
    namespace trade = rvx::trade;
    rvx::market::ParCurveQuotes par{risk_required<std::vector<double>>(in, "par_tenors"), risk_required<std::vector<double>>(in, "par_yields")};
    const int coupon_freq = get_or<int>(in, "coupon_freq", 2);
    const auto curve = rvx::curve::bootstrap_par_curve(par.tenors, par.par_yields, coupon_freq);

    // cube: every smile calibrated (beta fixed, ATM-exact) on the forward of the bootstrapped curve
    rvx::calib::SabrCalibrationOptions sopt;
    sopt.beta = get_or<double>(in, "beta", 0.0);
    sopt.shift = get_or<double>(in, "shift", 0.0);
    std::vector<rvx::vol::SabrCubeCell> cells;
    for (const py::handle h : risk_required<py::list>(in, "smiles")) {
        const py::dict s = h.cast<py::dict>();
        rvx::calib::SmileQuotes q;
        q.expiry = risk_required<double>(s, "expiry");
        q.tenor = risk_required<double>(s, "tenor");
        q.forward = rvx::vol::swap_forward_annuity(curve, q.expiry, q.tenor).forward;
        const auto offs = risk_required<std::vector<double>>(s, "strike_offset_bp");
        const auto vols = risk_required<std::vector<double>>(s, "normal_vol_bp");
        if (offs.size() != vols.size()) throw std::invalid_argument("risk_report: smile strike_offset_bp and normal_vol_bp must have the same length.");
        for (std::size_t i = 0; i < offs.size(); ++i) {
            q.strikes.push_back(q.forward + 1e-4 * offs[i]);
            q.normal_vols.push_back(1e-4 * vols[i]);
        }
        const auto r = rvx::calib::calibrate_sabr(q, sopt);
        cells.push_back({q.expiry, q.tenor, r.params, q.forward, r.status});
    }
    const std::string dyn = get_or<std::string>(in, "dynamics", "sticky_atm");
    risk::SmileDynamics sd;
    if (dyn == "sticky_atm") sd = risk::SmileDynamics::StickyAtm;
    else if (dyn == "sabr_backbone") sd = risk::SmileDynamics::SabrBackbone;
    else if (dyn == "sticky_strike") sd = risk::SmileDynamics::StickyStrike;
    else throw std::invalid_argument("risk_report: dynamics must be 'sticky_atm', 'sabr_backbone' or 'sticky_strike'.");
    risk::MarketStateOptions mso;
    mso.coupon_freq = coupon_freq;
    const risk::MarketState state(par, cells, sd, 1, mso);

    risk::LgmPricerOptions lopt;
    lopt.kappa = get_or<double>(in, "kappa", 0.03);
    const auto sabr_pricer = std::make_shared<risk::SabrEuropeanPricer>();
    const auto lgm_pricer = std::make_shared<risk::LgmBermudanPricer>(lopt);
    risk::Book book;
    for (const py::handle h : risk_required<py::list>(in, "trades")) {
        const py::dict t = h.cast<py::dict>();
        const std::string type = risk_required<std::string>(t, "type");
        risk::BookEntry e;
        e.id = get_or<std::string>(t, "id", type);
        e.quantity = get_or<double>(t, "quantity", 1.0);
        const bool payer = get_or<bool>(t, "payer", true);
        const double notional = get_or<double>(t, "notional", 1.0);
        if (type == "european") {
            trade::EuropeanSwaption s;
            s.expiry = risk_required<double>(t, "expiry");
            s.leg = trade::FixedLeg{s.expiry, s.expiry + risk_required<double>(t, "tenor"), get_or<int>(t, "freq", 1)};
            s.payer = payer;
            s.notional = notional;
            s.strike = t.contains("strike") ? t["strike"].cast<double>() : trade::leg_par_rate(state.curve(), s.leg).forward + get_or<double>(t, "strike_offset", 0.0);
            s.validate();
            e.trade = s;
            e.pricer = sabr_pricer;
        } else if (type == "bermudan") {
            const double end = risk_required<double>(t, "end"), lockout = risk_required<double>(t, "lockout");
            const int freq = get_or<int>(t, "freq", 1);
            const double atm = trade::leg_par_rate(state.curve(), trade::FixedLeg{lockout, end, freq}).forward;
            const double strike = t.contains("strike") ? t["strike"].cast<double>() : atm + get_or<double>(t, "strike_offset", 0.0);
            e.trade = trade::make_bermudan_nc(end, lockout, freq, strike, payer, notional);
            e.pricer = lgm_pricer;
        } else {
            throw std::invalid_argument("risk_report: trade type must be 'european' or 'bermudan'.");
        }
        book.push_back(std::move(e));
    }

    risk::RiskOptions ro;
    ro.gamma = get_or<bool>(in, "gamma", true);
    ro.bucketed_dv01 = get_or<bool>(in, "bucketed_dv01", true);
    ro.parallel_vega = get_or<bool>(in, "parallel_vega", true);
    ro.bucketed_vega = get_or<bool>(in, "bucketed_vega", true);
    ro.sabr_params = get_or<bool>(in, "sabr_params", true);
    ro.dynamics_deltas = get_or<bool>(in, "dynamics_deltas", true);
    ro.held_zeta = get_or<bool>(in, "held_zeta", true);
    ro.bumps.curve = get_or<double>(in, "bump_curve", ro.bumps.curve);
    ro.bumps.gamma = get_or<double>(in, "bump_gamma", ro.bumps.gamma);
    ro.bumps.vol = get_or<double>(in, "bump_vol", ro.bumps.vol);
    ro.bumps.rho = get_or<double>(in, "bump_rho", ro.bumps.rho);
    ro.bumps.nu = get_or<double>(in, "bump_nu", ro.bumps.nu);
    const risk::RiskReport rep = risk::RiskEngine(ro).risk(book, state);

    py::dict out;
    py::list trades;
    for (const auto& t : rep.trades) trades.append(trade_risk_dict(t));
    out["trades"] = trades;
    out["book"] = trade_risk_dict(rep.book);
    out["n_scenarios"] = rep.n_scenarios;
    out["n_pricings"] = rep.n_pricings;
    out["seconds"] = rep.seconds;
    py::dict refit;
    refit["n_states"] = rep.strike_refit.n_states;
    refit["n_cells"] = rep.strike_refit.n_cells;
    refit["n_failed"] = rep.strike_refit.n_failed;
    refit["n_not_converged"] = rep.strike_refit.n_not_converged;
    refit["max_rmse_bp"] = rep.strike_refit.max_rmse_bp;
    out["strike_refit"] = refit;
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

    m.def("lsm_bermudan", &lsm_bermudan, py::arg("trade"),
          "Longstaff-Schwartz Bermudan swaption (low-biased price on an independent pricing set, in-sample estimate, Andersen-Broadie upper bound, exercise "
          "diagnostics) on LGM or 2-factor Cheyette paths. Input dict: curve_times, curve_dfs, model ('lgm' | 'cheyette'), exercise_times, end, strike; optional "
          "freq (1), payer (True), notional (1); lgm: kappa, knots, zeta; cheyette: knots, lambdas, kappa1, kappa2, rho, c, b, phi_min, steps_per_year (24); options "
          "n_regression_paths (16384), n_pricing_paths (16384), replicates (8), seed (1), degree (3), basis ('auto' | 'one_factor' | 'two_factor'), annuity (False), "
          "upper (True), n_outer (500), n_inner (200). Output dict: low, low_se, in_sample, upper, upper_se, gap, gap_se, europeans, max_european, switch_premium, "
          "exercise_probability, expected_exercise_time, dates (per exercise: exercise_probability, itm_fraction, regression_r2, critical_swap_rate, ...). Raises "
          "ValueError on invalid input.");

    m.def("risk_report", &risk_report, py::arg("book"),
          "Bump-and-revalue rates and vol risk of a book of European (SABR cube) and Bermudan (1-factor LGM, recalibrated) swaptions. Input dict: par_tenors, par_yields, smiles (list of {expiry, tenor, strike_offset_bp, normal_vol_bp}, calibrated ATM-exact), trades (list of {id, type: 'european' (expiry, tenor) or 'bermudan' (end, lockout), strike or strike_offset from the ATM swap rate (0), payer (True), notional (1), quantity (1), freq (1)}); optional beta (0), shift (0), kappa (0.03), coupon_freq (2), dynamics ('sticky_atm' | 'sabr_backbone' | 'sticky_strike'), switches gamma / bucketed_dv01 / parallel_vega / bucketed_vega / sabr_params / dynamics_deltas / held_zeta (all True), bump_curve (1e-4), bump_gamma (1e-3), bump_vol (1e-4), bump_rho (0.01), bump_nu (0.01). Output dict: trades (list) and book, each with price, dv01 (per par pillar), dv01_parallel, gamma, vega / rho_risk / nu_risk (expiry x tenor lists of lists), vega_parallel, dynamics_delta, held-calibration DV01, plus n_scenarios, n_pricings, seconds, strike_refit. DV01 and vega are per 1 bp, rho / nu risk per 0.01, in price units (notional included). Raises ValueError on invalid input.");
}
