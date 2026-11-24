#include "rvx/reserve/kappa_implied.hpp"

#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/model/lgm_swaption.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Eval {
    bool ok{false};
    double rmse{kNaN};
    std::string note;
};

} // namespace

void KappaImpliedOptions::validate() const {
    if (!std::isfinite(kappa_min) || !std::isfinite(kappa_max) || !(kappa_min < kappa_max)) bad("KappaImpliedOptions: kappa_min must be finite and < kappa_max.");
    if (!(kappa_step > 0.0) || !std::isfinite(kappa_step) || kappa_step > kappa_max - kappa_min) bad("KappaImpliedOptions: kappa_step must be in (0, kappa_max - kappa_min].");
    if (!(delta_bp >= 0.0) || !std::isfinite(delta_bp)) bad("KappaImpliedOptions: delta_bp must be finite and >= 0.");
    if (secondary_tenors.empty()) bad("KappaImpliedOptions: secondary_tenors must not be empty.");
    for (double t : secondary_tenors)
        if (!(t > 0.0) || !std::isfinite(t)) bad("KappaImpliedOptions: secondary_tenors must be finite and > 0.");
    if (strike_offsets_bp.empty()) bad("KappaImpliedOptions: strike_offsets_bp must not be empty.");
    for (double o : strike_offsets_bp)
        if (!std::isfinite(o)) bad("KappaImpliedOptions: strike_offsets_bp must be finite.");
    if (!(refine_tol > 0.0) || !std::isfinite(refine_tol)) bad("KappaImpliedOptions: refine_tol must be finite and > 0.");
}

std::vector<SecondaryInstrument> make_secondary_set(const curve::DiscountCurve& curve, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan,
                                                    const KappaImpliedOptions& options) {
    options.validate();
    bermudan.validate();
    std::vector<SecondaryInstrument> out;
    for (double t : bermudan.exercise_times)
        for (double tenor : options.secondary_tenors) {
            if (std::abs(t + tenor - bermudan.end) < 1e-9) continue; // the co-terminal tenor: not an "other" tenor
            for (double off : options.strike_offsets_bp) {
                SecondaryInstrument s;
                s.tenor = tenor;
                s.swaption.expiry = t;
                s.swaption.leg = trade::FixedLeg{t, t + tenor, cube.fixed_freq()};
                const double fwd = trade::leg_par_rate(curve, s.swaption.leg).forward;
                s.swaption.strike = fwd + 1e-4 * off;
                if (s.swaption.strike < 0.0) bad("make_secondary_set: a secondary strike (forward + strike_offsets_bp) is negative.");
                s.swaption.payer = off >= 0.0; // out-of-the-money side: the implied vol is inverted from the time value
                s.swaption.notional = 1.0;
                s.target_vol = cube.normal_vol(t, tenor, s.swaption.strike);
                out.push_back(std::move(s));
            }
        }
    if (out.empty()) bad("make_secondary_set: the secondary set is empty (every secondary tenor is the co-terminal tenor of every exercise).");
    return out;
}

double secondary_rmse_bp(const model::LgmModel& model, const std::vector<SecondaryInstrument>& secondary) {
    if (secondary.empty()) bad("secondary_rmse_bp: the secondary set is empty.");
    double ss = 0.0;
    for (const auto& s : secondary) {
        const double v = model::lgm_european_implied_vol(model, s.swaption);
        if (!std::isfinite(v)) return kNaN;
        const double e = 1e4 * (v - s.target_vol);
        ss += e * e;
    }
    return std::sqrt(ss / static_cast<double>(secondary.size()));
}

double secondary_rmse_bp(const model::CheyetteModel& model, const std::vector<SecondaryInstrument>& secondary) {
    if (secondary.empty()) bad("secondary_rmse_bp: the secondary set is empty.");
    double ss = 0.0;
    for (const auto& s : secondary) {
        const model::CheyetteSwaptionApprox approx(model, s.swaption.leg);
        const double v = approx.price(s.swaption.strike, s.swaption.payer).implied_vol;
        if (!std::isfinite(v)) return kNaN;
        const double e = 1e4 * (v - s.target_vol);
        ss += e * e;
    }
    return std::sqrt(ss / static_cast<double>(secondary.size()));
}

double kappa_rmse_bp(const curve::DiscountCurve& curve, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan,
                     const std::vector<SecondaryInstrument>& secondary, double kappa, calib::LgmCalibMode mode) {
    if (secondary.empty()) bad("kappa_rmse_bp: the secondary set is empty.");
    const auto cal = calib::calibrate_lgm(curve, cube, bermudan, kappa, mode);
    if (!cal.all_exact()) throw std::runtime_error("kappa_rmse_bp: the strip calibration has a floored zeta cell");
    const double rmse = secondary_rmse_bp(cal.model, secondary);
    if (!std::isfinite(rmse)) throw std::runtime_error("kappa_rmse_bp: a model vol is outside the no-arbitrage range");
    return rmse;
}

KappaImplied fit_kappa_implied(const curve::DiscountCurve& curve, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan, const KappaImpliedOptions& options) {
    options.validate();
    bermudan.validate();
    if (bermudan.n_exercises() < 2) bad("fit_kappa_implied: a single-exercise Bermudan does not depend on kappa (nothing to identify).");
    const auto secondary = make_secondary_set(curve, cube, bermudan, options);

    auto eval = [&](double kappa) {
        Eval e;
        try {
            e.rmse = kappa_rmse_bp(curve, cube, bermudan, secondary, kappa, options.mode);
            e.ok = std::isfinite(e.rmse);
            if (!e.ok) e.note = "RMSE is not finite";
        } catch (const std::exception& ex) {
            e.ok = false;
            e.rmse = kNaN;
            e.note = ex.what();
        }
        return e;
    };
    auto value = [&](double kappa) {
        const Eval e = eval(kappa);
        return e.ok ? e.rmse : kInf;
    };

    KappaImplied fit;
    fit.delta_bp = options.delta_bp;
    fit.n_instruments = secondary.size();

    // fine grid
    const std::size_t n = static_cast<std::size_t>(std::llround((options.kappa_max - options.kappa_min) / options.kappa_step)) + 1;
    std::vector<double> ks(n);
    for (std::size_t i = 0; i < n; ++i) ks[i] = std::min(options.kappa_min + static_cast<double>(i) * options.kappa_step, options.kappa_max);
    std::size_t ibest = n;
    for (std::size_t i = 0; i < n; ++i) {
        const Eval e = eval(ks[i]);
        fit.curve.push_back({ks[i], e.rmse, e.ok, e.note});
        if (e.ok && (ibest == n || e.rmse < fit.curve[ibest].rmse_bp)) ibest = i;
    }
    if (ibest == n) throw std::runtime_error("fit_kappa_implied: no kappa on the grid gives a feasible calibration and secondary set.");

    // golden-section refinement on the bracket of the neighbours of the best grid point
    double kstar = ks[ibest], fstar = fit.curve[ibest].rmse_bp;
    {
        double a = ks[ibest > 0 ? ibest - 1 : 0], b = ks[ibest + 1 < n ? ibest + 1 : n - 1];
        const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
        double c = b - gr * (b - a), d = a + gr * (b - a);
        double fc = value(c), fd = value(d);
        for (int it = 0; it < 200 && (b - a) > options.refine_tol; ++it) {
            if (fc < fd) {
                b = d; d = c; fd = fc;
                c = b - gr * (b - a);
                fc = value(c);
            } else {
                a = c; c = d; fc = fd;
                d = a + gr * (b - a);
                fd = value(d);
            }
        }
        const double km = 0.5 * (a + b), fm = value(km);
        if (fm < fstar) {
            kstar = km;
            fstar = fm;
        }
    }
    fit.kappa_star = kstar;
    fit.rmse_star_bp = fstar;
    fit.at_grid_edge = ibest == 0 || ibest + 1 == n;

    double lo = kInf, hi = -kInf;
    for (const auto& p : fit.curve)
        if (p.ok) {
            lo = std::min(lo, p.rmse_bp);
            hi = std::max(hi, p.rmse_bp);
        }
    fit.rmse_range_bp = hi - lo;

    // admissible band: connected set around kappa* with RMSE <= RMSE* + delta
    const double thr = fstar + options.delta_bp;
    auto inside = [&](double k) { return value(k) <= thr; };
    auto bisect = [&](double in_k, double out_k) {
        for (int it = 0; it < 100 && std::abs(in_k - out_k) > 1e-13; ++it) {
            const double mid = 0.5 * (in_k + out_k);
            (inside(mid) ? in_k : out_k) = mid;
        }
        return in_k;
    };
    {
        double in_k = kstar;
        bool found = false;
        for (std::size_t i = n; i-- > 0;) {
            if (ks[i] >= kstar - 1e-12) continue;
            if (inside(ks[i])) {
                in_k = ks[i];
            } else {
                fit.band_lo = bisect(in_k, ks[i]);
                found = true;
                break;
            }
        }
        if (!found) {
            fit.band_lo = std::min(in_k, ks.front());
            fit.open_low = true;
        }
    }
    {
        double in_k = kstar;
        bool found = false;
        for (std::size_t i = 0; i < n; ++i) {
            if (ks[i] <= kstar + 1e-12) continue;
            if (inside(ks[i])) {
                in_k = ks[i];
            } else {
                fit.band_hi = bisect(in_k, ks[i]);
                found = true;
                break;
            }
        }
        if (!found) {
            fit.band_hi = std::max(in_k, ks.back());
            fit.open_high = true;
        }
    }
    return fit;
}

} // namespace rvx::reserve
