#include "rvx/calib/cheyette_calibrator.hpp"

#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace rvx::calib {

const char* to_string(CheyetteCellStatus s) noexcept {
    switch (s) {
    case CheyetteCellStatus::Exact: return "exact";
    case CheyetteCellStatus::NoRoot: return "no_root";
    }
    return "unknown";
}

const char* to_string(CheyetteCalibStatus s) noexcept {
    switch (s) {
    case CheyetteCalibStatus::Converged: return "converged";
    case CheyetteCalibStatus::Stalled: return "stalled";
    case CheyetteCalibStatus::MaxIter: return "max_iter";
    }
    return "unknown";
}

namespace {

constexpr double kNanPenaltyBp = 100.0; // residual used in the objective for an offset whose approximate vol is NaN
constexpr double kBoundTol = 1e-6;      // at_bound: |b - bound| <= kBoundTol
constexpr double kExactTol = 1e-10;     // CheyetteCellStatus::Exact: |price_model / price_target - 1| < kExactTol

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("calibrate_cheyette: " + what); }

// Brent's root finder (zeroin) on a sign-changing bracket [a, b]; stops when |f| <= ftol, f == 0 or the bracket is below rel_tol (relative to |b|).
template <class F>
double brent_root(F&& f, double a, double b, double fa, double fb, double rel_tol, double ftol) {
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
        if (std::abs(fb) <= ftol || std::abs(m) <= tol || fb == 0.0) return b;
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

struct MinResult {
    double x{}, fx{};
    int iterations{};
    bool converged{};
};

// Brent's minimiser (golden section + parabolic interpolation) on [a, b], started from the already evaluated point (x0, f0) in [a, b].
// Stops when the bracket around the best point is below 2 (rel_tol |x| + abs_tol). The returned point is the best one evaluated (f never
// above f0).
template <class F>
MinResult brent_min(F&& f, double a, double b, double x0, double f0, double rel_tol, double abs_tol, int max_iter) {
    constexpr double cgold = 0.3819660112501051;
    double x = x0, w = x0, v = x0, fx = f0, fw = f0, fv = f0;
    double d = 0.0, e = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        const double xm = 0.5 * (a + b);
        const double tol1 = rel_tol * std::abs(x) + abs_tol, tol2 = 2.0 * tol1;
        if (std::abs(x - xm) <= tol2 - 0.5 * (b - a)) return {x, fx, it, true};
        bool golden = true;
        if (std::abs(e) > tol1) {
            double r = (x - w) * (fx - fv), q = (x - v) * (fx - fw), p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = std::abs(q);
            const double etemp = e;
            e = d;
            if (!(std::abs(p) >= std::abs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x))) {
                d = p / q;
                const double u = x + d;
                if (u - a < tol2 || b - u < tol2) d = xm >= x ? tol1 : -tol1;
                golden = false;
            }
        }
        if (golden) {
            e = x >= xm ? a - x : b - x;
            d = cgold * e;
        }
        const double u = std::abs(d) >= tol1 ? x + d : x + (d >= 0.0 ? tol1 : -tol1);
        const double fu = f(u);
        if (fu <= fx) {
            if (u >= x) a = x; else b = x;
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if (u < x) a = u; else b = u;
            if (fu <= fw || w == x) {
                v = w; w = u;
                fv = fw; fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u;
                fv = fu;
            }
        }
    }
    return {x, fx, max_iter, false};
}

struct CellData {
    trade::FixedLeg leg;
    double expiry{}, tenor{}, forward{}, annuity{}, target_vol{}, target_price{};
    std::vector<double> strikes, target_vols;
    std::vector<char> payer; // out-of-the-money side: payer at strikes >= forward, receiver below
};

// The best evaluation of one lambda_k solve: the lambda, the approximate pricer at it and the ATM price relative error.
struct Solve {
    double lambda{};
    double f{std::numeric_limits<double>::infinity()}; // price_model / price_target - 1 at the ATM strike
    std::optional<model::CheyetteSwaptionApprox> ap;
    double atm_vol{};
    CheyetteCellStatus status{CheyetteCellStatus::Exact};
};

class StripFit {
public:
    StripFit(const curve::DiscountCurve& curve, std::vector<CellData> cells, const CheyetteCalibOptions& o)
        : curve_(curve), cells_(std::move(cells)), o_(o), guess_(cells_.size(), 0.0) {
        base_.kappa1 = o.kappa1;
        base_.kappa2 = o.kappa2;
        base_.rho = o.rho;
        base_.c = o.c;
        base_.phi_min = o.phi_min;
    }

    struct Eval {
        double objective{};
        double sum_sq_offsets{};
        double max_atm_error_bp{};
        std::vector<std::size_t> violations;
    };

    // Bootstraps lambda_1..lambda_m for the skew b and returns the objective; with `out` the cells are filled in and lambdas receives lambda_k.
    Eval run(double b, std::vector<CheyetteCalibCell>* out, std::vector<double>* lambdas) {
        model::CheyetteParams p = base_;
        p.b = b;
        const std::size_t m = cells_.size();
        p.knots.reserve(m);
        p.lambdas.reserve(m);
        Eval ev;
        if (out) out->clear();
        if (lambdas) lambdas->clear();
        for (std::size_t k = 0; k < m; ++k) {
            const CellData& cd = cells_[k];
            p.knots.push_back(cd.expiry);
            const double g = guess_[k] > 0.0 ? guess_[k] : (k == 0 ? 0.008 : p.lambdas.back());
            p.lambdas.push_back(g);
            const Solve s = solve_lambda(k, p, g);
            p.lambdas[k] = s.lambda;
            if (s.status == CheyetteCellStatus::Exact) guess_[k] = s.lambda;
            else ev.violations.push_back(k);

            const double atm_err_bp = std::isfinite(s.atm_vol) ? 1e4 * (s.atm_vol - cd.target_vol) : kNanPenaltyBp;
            ev.max_atm_error_bp = std::max(ev.max_atm_error_bp, std::abs(atm_err_bp));
            ev.objective += atm_err_bp * atm_err_bp;

            CheyetteCalibCell cell;
            if (out) {
                cell.expiry = cd.expiry;
                cell.tenor = cd.tenor;
                cell.forward = cd.forward;
                cell.annuity = cd.annuity;
                cell.lambda = s.lambda;
                cell.target_vol = cd.target_vol;
                cell.model_vol = s.atm_vol;
                cell.atm_error_bp = 1e4 * (s.atm_vol - cd.target_vol);
                cell.atm_price_error = s.f;
                cell.strikes = cd.strikes;
                cell.target_vols = cd.target_vols;
                cell.status = s.status;
            }
            for (std::size_t j = 0; j < cd.strikes.size(); ++j) {
                const double v = s.ap->price(cd.strikes[j], cd.payer[j] != 0).implied_vol;
                const double err_bp = std::isfinite(v) ? 1e4 * (v - cd.target_vols[j]) : kNanPenaltyBp;
                ev.sum_sq_offsets += err_bp * err_bp;
                ev.objective += err_bp * err_bp;
                if (out) {
                    cell.model_vols.push_back(v);
                    cell.errors_bp.push_back(1e4 * (v - cd.target_vols[j]));
                }
            }
            if (out) out->push_back(std::move(cell));
        }
        if (lambdas) *lambdas = p.lambdas;
        return ev;
    }

    [[nodiscard]] std::size_t n_swaption_evaluations() const noexcept { return n_swaption_evals_; }
    [[nodiscard]] const std::vector<CellData>& cells() const noexcept { return cells_; }

private:
    const curve::DiscountCurve& curve_;
    std::vector<CellData> cells_;
    const CheyetteCalibOptions& o_;
    std::vector<double> guess_;     // warm start of every lambda_k (the last Exact solution)
    model::CheyetteParams base_;
    std::size_t n_swaption_evals_{0};

    // Root of f(lambda_k) = price_approx(ATM_k) / price_target - 1 (increasing in lambda_k) with p.lambdas.back() == lambda_k the unknown.
    Solve solve_lambda(std::size_t k, model::CheyetteParams& p, double guess) {
        const CellData& cd = cells_[k];
        const double lo = o_.lambda_min, hi = o_.lambda_max;
        const double tol = o_.price_rel_tol;
        Solve best;
        auto eval = [&](double lam) {
            p.lambdas[k] = lam;
            const model::CheyetteModel mdl(curve_, p);
            const model::CheyetteSwaptionApprox ap(mdl, cd.leg, o_.approx);
            ++n_swaption_evals_;
            const auto pr = ap.price(cd.forward, true);
            const double f = pr.price / cd.target_price - 1.0;
            if (std::abs(f) < std::abs(best.f) || !std::isfinite(best.f)) {
                best.lambda = lam;
                best.f = f;
                best.ap.emplace(ap);
                best.atm_vol = pr.implied_vol;
            }
            return f;
        };
        // total variance at the money is affine in lambda_k^2 (exact for b = 0), the new segment carrying the share (t_k - t_{k-1}) / t_k
        // when lambda is flat: lambda_k^2 -> lambda_k^2 (1 + (r^2 - 1) t_k / dt_k), r = target / model (the ATM price is proportional to the vol)
        const double share = k == 0 ? 1.0 : cd.expiry / (cd.expiry - cells_[k - 1].expiry);
        auto propose = [&](double lam, double f) {
            const double r = 1.0 + f > 1e-300 ? 1.0 / (1.0 + f) : 1e150;
            const double u = lam * lam * (1.0 + (r * r - 1.0) * share);
            const double nl = u > 0.0 ? std::sqrt(u) : 0.0;
            return std::clamp(std::clamp(nl, 0.2 * lam, 5.0 * lam), lo, hi);
        };
        auto finish = [&](bool no_root) {
            best.status = (!no_root && std::abs(best.f) < kExactTol) ? CheyetteCellStatus::Exact : CheyetteCellStatus::NoRoot;
            return std::move(best);
        };

        double x0 = std::clamp(guess, lo, hi);
        double f0 = eval(x0);
        if (std::abs(f0) <= tol) return finish(false);
        double x1 = propose(x0, f0);
        double f1 = 0.0;
        bool bracketed = false;
        for (int it = 0; it < 80; ++it) {
            f1 = eval(x1);
            if (std::abs(f1) <= tol) return finish(false);
            if ((f0 < 0.0) != (f1 < 0.0)) {
                bracketed = true;
                break;
            }
            if (f1 > 0.0 && x1 <= lo) return finish(true);  // even lambda_min is above the target
            if (f1 < 0.0 && x1 >= hi) return finish(true);  // even lambda_max is below the target
            // extrapolate: secant in lambda^2, overshooting the secant root by 20 % so that the next point brackets it
            const double du = x1 * x1 - x0 * x0;
            const double slope = du != 0.0 ? (f1 - f0) / du : 0.0;
            double nx;
            if (slope > 0.0 && std::isfinite(slope)) {
                const double u2 = x1 * x1 - 1.2 * f1 / slope;
                nx = u2 > 0.0 ? std::sqrt(u2) : 0.2 * x1;
                nx = std::clamp(nx, 0.25 * x1, 4.0 * x1);
                if ((f1 > 0.0) ? !(nx < x1) : !(nx > x1)) nx = f1 > 0.0 ? 0.5 * x1 : 2.0 * x1;
            } else {
                nx = f1 > 0.0 ? 0.5 * x1 : 2.0 * x1;
            }
            x0 = x1;
            f0 = f1;
            x1 = std::clamp(nx, lo, hi);
        }
        if (!bracketed) return finish(true);
        brent_root(eval, x0, x1, f0, f1, 1e-14, tol);
        return finish(false);
    }
};

CheyetteCalibrationResult run_calibration(const curve::DiscountCurve& curve, std::span<const trade::EuropeanSwaption> strip,
                                          std::span<const double> atm_vols, const std::vector<std::vector<double>>& offset_vols,
                                          const CheyetteCalibOptions& o) {
    // fixed inputs and options
    if (!std::isfinite(o.kappa1) || !std::isfinite(o.kappa2) || std::abs(o.kappa1 - o.kappa2) < 1e-6)
        bad("kappa1 and kappa2 must be finite and differ by at least 1e-6.");
    if (!std::isfinite(o.rho) || !(std::abs(o.rho) < 1.0)) bad("rho must satisfy |rho| < 1.");
    if (!std::isfinite(o.c) || o.c < 0.0) bad("c must be finite and >= 0.");
    if (!std::isfinite(o.phi_min) || !(o.phi_min > 0.0)) bad("phi_min must be finite and > 0.");
    if (!std::isfinite(o.fixed_b)) bad("fixed_b must be finite.");
    if (!std::isfinite(o.b_min) || !std::isfinite(o.b_max) || !(o.b_min < o.b_max)) bad("b_min and b_max must be finite with b_min < b_max.");
    if (o.scan_points < 3) bad("scan_points must be >= 3.");
    if (o.max_iter < 1) bad("max_iter must be >= 1.");
    if (!(o.b_tol > 0.0) || !std::isfinite(o.b_tol)) bad("b_tol must be finite and > 0.");
    if (!(o.lambda_min > 0.0) || !(o.lambda_max > o.lambda_min) || !std::isfinite(o.lambda_max)) bad("lambda_min / lambda_max must satisfy 0 < lambda_min < lambda_max.");
    if (!(o.price_rel_tol > 0.0) || !(o.price_rel_tol <= 1e-6)) bad("price_rel_tol must lie in (0, 1e-6].");
    if (o.offsets_bp.empty()) bad("offsets_bp must not be empty.");
    for (std::size_t j = 0; j < o.offsets_bp.size(); ++j)
        if (!std::isfinite(o.offsets_bp[j])) bad("offsets_bp[" + std::to_string(j) + "] must be finite.");
    // strip and targets
    if (strip.empty()) bad("the strip is empty.");
    if (atm_vols.size() != strip.size()) bad("atm_vols must have one entry per strip instrument.");
    if (offset_vols.size() != strip.size()) bad("offset_vols must have one row per strip instrument.");

    std::vector<CellData> cells;
    cells.reserve(strip.size());
    double prev_t = 0.0;
    for (std::size_t k = 0; k < strip.size(); ++k) {
        const auto& sw = strip[k];
        sw.validate();
        if (!(sw.expiry > 0.0)) bad("strip expiry " + std::to_string(k) + " must be > 0.");
        if (k > 0 && !(sw.expiry > prev_t)) bad("strip expiries must be strictly increasing (index " + std::to_string(k) + ").");
        if (!std::isfinite(atm_vols[k]) || !(atm_vols[k] > 0.0)) bad("atm_vols[" + std::to_string(k) + "] must be finite and > 0.");
        if (offset_vols[k].size() != o.offsets_bp.size()) bad("offset_vols[" + std::to_string(k) + "] must have one entry per offset.");
        CellData cd;
        cd.leg = sw.leg;
        cd.expiry = sw.expiry;
        cd.tenor = sw.leg.end - sw.leg.start;
        const auto fa = trade::leg_par_rate(curve, sw.leg);
        cd.forward = fa.forward;
        cd.annuity = fa.annuity;
        cd.target_vol = atm_vols[k];
        cd.target_price = model::bachelier_price(cd.forward, cd.forward, cd.expiry, cd.target_vol, cd.annuity, true);
        for (std::size_t j = 0; j < o.offsets_bp.size(); ++j) {
            if (!std::isfinite(offset_vols[k][j]) || !(offset_vols[k][j] > 0.0))
                bad("offset_vols[" + std::to_string(k) + "][" + std::to_string(j) + "] must be finite and > 0.");
            const double K = cd.forward + 1e-4 * o.offsets_bp[j];
            cd.strikes.push_back(K);
            cd.target_vols.push_back(offset_vols[k][j]);
            cd.payer.push_back(K >= cd.forward ? 1 : 0);
        }
        cells.push_back(std::move(cd));
        prev_t = sw.expiry;
    }

    StripFit fit(curve, std::move(cells), o);
    std::size_t n_obj = 0;
    auto objective = [&](double b) {
        ++n_obj;
        return fit.run(b, nullptr, nullptr).objective;
    };

    double b = o.fixed_b;
    int outer_iters = 0;
    bool brent_converged = true;
    if (o.mode == CheyetteCalibMode::Full) {
        const int n = o.scan_points;
        std::vector<double> grid(static_cast<std::size_t>(n)), fg(static_cast<std::size_t>(n));
        std::size_t best = 0;
        for (int i = 0; i < n; ++i) {
            const auto s = static_cast<std::size_t>(i);
            grid[s] = i == n - 1 ? o.b_max : o.b_min + (o.b_max - o.b_min) * static_cast<double>(i) / static_cast<double>(n - 1);
            fg[s] = objective(grid[s]);
            if (fg[s] < fg[best]) best = s;
        }
        const double a_b = grid[best == 0 ? 0 : best - 1], b_b = grid[best + 1 < grid.size() ? best + 1 : best];
        const MinResult mr = brent_min(objective, a_b, b_b, grid[best], fg[best], 1e-9, o.b_tol, o.max_iter);
        b = mr.x;
        outer_iters = mr.iterations;
        brent_converged = mr.converged;
    }

    // final bootstrap at the chosen b with the cell details
    std::vector<CheyetteCalibCell> out_cells;
    std::vector<double> lambdas;
    ++n_obj;
    const auto ev = fit.run(b, &out_cells, &lambdas);
    model::CheyetteParams params;
    params.kappa1 = o.kappa1;
    params.kappa2 = o.kappa2;
    params.rho = o.rho;
    params.c = o.c;
    params.b = b;
    params.phi_min = o.phi_min;
    for (const auto& cd : fit.cells()) params.knots.push_back(cd.expiry);
    params.lambdas = lambdas;

    double sum_sq = 0.0;
    std::size_t count = 0;
    bool any_nan = false;
    for (const auto& c : out_cells)
        for (double e : c.errors_bp) {
            if (!std::isfinite(e)) any_nan = true;
            sum_sq += e * e;
            ++count;
        }
    CheyetteCalibrationResult r{model::CheyetteModel(curve, std::move(params)), std::move(out_cells), o.offsets_bp, b, ev.objective,
                                any_nan ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(sum_sq / static_cast<double>(count)),
                                ev.max_atm_error_bp, false, CheyetteCalibStatus::Converged, outer_iters, n_obj, fit.n_swaption_evaluations(), ev.violations};
    r.at_bound = o.mode == CheyetteCalibMode::Full && (std::abs(b - o.b_min) <= kBoundTol || std::abs(b - o.b_max) <= kBoundTol);
    if (!brent_converged) r.status = CheyetteCalibStatus::MaxIter;
    else if (!r.violations.empty()) r.status = CheyetteCalibStatus::Stalled;
    return r;
}

} // namespace

CheyetteCalibrationResult calibrate_cheyette_to_vols(const curve::DiscountCurve& curve, std::span<const trade::EuropeanSwaption> strip,
                                                     std::span<const double> atm_vols, const std::vector<std::vector<double>>& offset_vols,
                                                     const CheyetteCalibOptions& options) {
    return run_calibration(curve, strip, atm_vols, offset_vols, options);
}

CheyetteCalibrationResult calibrate_cheyette_strip(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                                   std::span<const trade::EuropeanSwaption> strip, const CheyetteCalibOptions& options) {
    std::vector<double> atm(strip.size());
    std::vector<std::vector<double>> off(strip.size());
    for (std::size_t k = 0; k < strip.size(); ++k) {
        strip[k].validate();
        const double tenor = strip[k].leg.end - strip[k].leg.start;
        const double F = trade::leg_par_rate(curve, strip[k].leg).forward;
        atm[k] = cube.normal_vol(strip[k].expiry, tenor, F);
        for (double d : options.offsets_bp) off[k].push_back(cube.normal_vol(strip[k].expiry, tenor, F + 1e-4 * d));
    }
    return run_calibration(curve, strip, atm, off, options);
}

CheyetteCalibrationResult calibrate_cheyette(const curve::DiscountCurve& curve, const vol::SabrCube& cube,
                                             const trade::BermudanSwaption& bermudan, const CheyetteCalibOptions& options) {
    bermudan.validate();
    std::vector<trade::EuropeanSwaption> strip;
    strip.reserve(bermudan.n_exercises());
    for (std::size_t k = 0; k < bermudan.n_exercises(); ++k) strip.push_back(bermudan.coterminal(k));
    return calibrate_cheyette_strip(curve, cube, strip, options);
}

} // namespace rvx::calib
