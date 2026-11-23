#include "rvx/calib/lgm_calibrator.hpp"

#include "rvx/model/bachelier.hpp"
#include "rvx/model/lgm_swaption.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace rvx::calib {

const char* to_string(LgmCalibStatus s) noexcept {
    switch (s) {
    case LgmCalibStatus::Exact: return "exact";
    case LgmCalibStatus::Floored: return "floored";
    }
    return "unknown";
}

namespace {

// Brent's method (zeroin) on [a, b] with f(a) <= 0 <= f(b); stops when the bracket is below xtol (relative to |b|) or f == 0.
template <class F>
double brent(F&& f, double a, double b, double fa, double fb, double rel_tol) {
    double c = a, fc = fa, d = b - a, e = d;
    for (int it = 0; it < 200; ++it) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a;
            fc = fa;
            d = e = b - a;
        }
        if (std::abs(fc) < std::abs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const double tol = 2.0 * std::numeric_limits<double>::epsilon() * std::abs(b) + 0.5 * rel_tol * std::abs(b);
        const double m = 0.5 * (c - b);
        if (std::abs(m) <= tol || fb == 0.0) return b;
        if (std::abs(e) >= tol && std::abs(fa) > std::abs(fb)) {
            double p, q;
            const double s = fb / fa;
            if (a == c) {
                p = 2.0 * m * s;
                q = 1.0 - s;
            } else {
                const double qq = fa / fc, r = fb / fc;
                p = s * (2.0 * m * qq * (qq - r) - (b - a) * (r - 1.0));
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = std::abs(p);
            if (2.0 * p < std::min(3.0 * m * q - std::abs(tol * q), std::abs(e * q))) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }
        a = b;
        fa = fb;
        b += std::abs(d) > tol ? d : (m > 0.0 ? tol : -tol);
        fb = f(b);
    }
    return b;
}

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("calibrate_lgm: " + what); }

} // namespace

LgmCalibrationResult calibrate_lgm_to_vols(const curve::DiscountCurve& curve, std::span<const trade::EuropeanSwaption> strip,
                                           std::span<const double> normal_vols, double kappa) {
    if (strip.empty()) bad("the strip is empty.");
    if (normal_vols.size() != strip.size()) bad("normal_vols must have one entry per strip instrument.");
    if (!std::isfinite(kappa)) bad("kappa must be finite.");
    std::vector<double> knots, zeta;
    std::vector<LgmCalibCell> cells;
    std::vector<std::size_t> violations;
    knots.reserve(strip.size());
    zeta.reserve(strip.size());
    cells.reserve(strip.size());
    double prev_t = 0.0, prev_zeta = 0.0;
    for (std::size_t k = 0; k < strip.size(); ++k) {
        const auto& sw = strip[k];
        sw.validate();
        if (!(sw.expiry > 0.0)) bad("strip expiry " + std::to_string(k) + " must be > 0.");
        if (k > 0 && !(sw.expiry > prev_t)) bad("strip expiries must be strictly increasing (index " + std::to_string(k) + ").");
        if (!std::isfinite(normal_vols[k]) || normal_vols[k] < 0.0) bad("normal_vols[" + std::to_string(k) + "] must be finite and >= 0.");
        const model::LgmSwaptionPricer pricer(curve, kappa, sw);
        LgmCalibCell c;
        c.expiry = sw.expiry;
        c.tenor = sw.leg.end - sw.leg.start;
        c.strike = sw.strike;
        c.forward = pricer.forward();
        c.annuity = pricer.annuity();
        c.target_vol = normal_vols[k];
        c.target_price = model::bachelier_price(c.forward, c.strike, c.expiry, c.target_vol, c.annuity, sw.payer);

        auto f = [&](double z) { return pricer.value(z, sw.payer) - c.target_price; };
        double z = 0.0;
        const double f0 = f(0.0);
        if (f0 < 0.0) {
            // Bracket [lo, hi]: the price increases with zeta from the intrinsic value (f0 < 0) to its supremum.
            double lo = 0.0, flo = f0, hi = 1e-6, fhi = f(hi);
            int n_expand = 0;
            while (fhi < 0.0) {
                lo = hi;
                flo = fhi;
                hi *= 8.0;
                if (++n_expand > 40 || !std::isfinite(hi))
                    bad("the target price of strip instrument " + std::to_string(k) + " is above the largest price the model reaches.");
                fhi = f(hi);
            }
            z = fhi == 0.0 ? hi : brent(f, lo, hi, flo, fhi, 1e-15);
        }
        if (z < prev_zeta) {
            c.status = LgmCalibStatus::Floored;
            violations.push_back(k);
            z = prev_zeta;
        }
        c.zeta = z;
        c.alpha = std::sqrt((z - prev_zeta) / (sw.expiry - prev_t));
        c.model_price = pricer.value(z, sw.payer);
        c.price_error = c.model_price - c.target_price;
        c.model_vol = model::bachelier_implied_vol(c.model_price, c.forward, c.strike, c.expiry, c.annuity, sw.payer);
        knots.push_back(sw.expiry);
        zeta.push_back(z);
        cells.push_back(c);
        prev_t = sw.expiry;
        prev_zeta = z;
    }
    return {model::LgmModel(curve, kappa, std::move(knots), std::move(zeta)), std::move(cells), std::move(violations)};
}

LgmCalibrationResult calibrate_lgm_strip(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                         std::span<const trade::EuropeanSwaption> strip, double kappa, LgmCalibMode mode) {
    std::vector<trade::EuropeanSwaption> inst(strip.begin(), strip.end());
    std::vector<double> vols(inst.size());
    for (std::size_t k = 0; k < inst.size(); ++k) {
        inst[k].validate();
        const double tenor = inst[k].leg.end - inst[k].leg.start;
        if (mode == LgmCalibMode::Atm) inst[k].strike = trade::leg_par_rate(curve, inst[k].leg).forward;
        vols[k] = cube.normal_vol(inst[k].expiry, tenor, inst[k].strike);
    }
    return calibrate_lgm_to_vols(curve, inst, vols, kappa);
}

LgmCalibrationResult calibrate_lgm(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                   const trade::BermudanSwaption& bermudan, double kappa, LgmCalibMode mode) {
    bermudan.validate();
    std::vector<trade::EuropeanSwaption> strip;
    strip.reserve(bermudan.n_exercises());
    for (std::size_t k = 0; k < bermudan.n_exercises(); ++k) strip.push_back(bermudan.coterminal(k));
    return calibrate_lgm_strip(curve, cube, strip, kappa, mode);
}

} // namespace rvx::calib
