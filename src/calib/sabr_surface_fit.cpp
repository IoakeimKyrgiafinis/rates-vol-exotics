#include "rvx/calib/sabr_surface_fit.hpp"

// GCC 16 with -march=native (AVX512) reports a false -Wmaybe-uninitialized inside Eigen's GEMM kernel for the J'J product in
// levenberg_marquardt; the diagnostic is located in Eigen's header, so it is silenced around the Eigen includes (as in
// sabr_calibrator.cpp).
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
#include <utility>

namespace rvx::calib {

const char* to_string(SurfaceLoss l) noexcept { return l == SurfaceLoss::Huber ? "huber" : "least_squares"; }

const char* to_string(FillMethod m) noexcept {
    switch (m) {
    case FillMethod::Observed: return "observed";
    case FillMethod::Interp: return "interp";
    case FillMethod::Extrap: return "extrap";
    }
    return "unknown";
}

namespace {

constexpr double kPenaltyBp = 1e4;  // residual returned for parameter sets the model rejects (as in sabr_calibrator.cpp)
constexpr double kBoundFlag = 1e-3; // fraction of the (log-)box width counted as "at the bound"
constexpr double kEdgeTol = 1e-12;  // bucket window tolerance (companion counterparty-credit-risk project)
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
// Multi-start grid of the pooled smile (gamma outermost, then rho0, then nu0) and the cost / parameter tolerances of its report.
constexpr double kStartGamma[] = {0.1, 0.5, 0.9};
constexpr double kStartRho0[] = {-0.4, 0.0};
constexpr double kStartNu0[] = {0.3, 0.8};
constexpr double kStartCostRtol = 1e-6;  // a start "reaches the best cost" within this relative tolerance ...
constexpr double kStartCostAtol = 1e-12; // ... plus this absolute floor (noise-free data have costs near 0)
constexpr double kDistinctTol = 1e-3;    // two minima are distinct when any pooled parameter differs by more than this

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("fit_sabr_surface: " + what); }

double logistic(double t) { return t >= 0 ? 1.0 / (1.0 + std::exp(-t)) : std::exp(t) / (1.0 + std::exp(t)); }
double logit(double u) { return std::log(u / (1.0 - u)); }

// Positive parameter in [lo, hi] <-> theta (log-scale logistic), as in the SABR calibrator.
double pos_from(double t, double lo, double hi) {
    return std::clamp(std::exp(std::log(lo) + (std::log(hi) - std::log(lo)) * logistic(t)), lo, hi);
}
double pos_frac(double v, double lo, double hi) { return (std::log(v) - std::log(lo)) / (std::log(hi) - std::log(lo)); }
double pos_to(double v, double lo, double hi) { return logit(pos_frac(v, lo, hi)); }

bool flagged(double frac) { return frac < kBoundFlag || frac > 1.0 - kBoundFlag; }

// Smallest value whose cumulative weight (ascending values) is >= 50% of the total weight (the companion project's rule).
double weighted_median(std::vector<std::pair<double, double>> vw) {
    std::sort(vw.begin(), vw.end());
    double total = 0.0;
    for (const auto& p : vw) total += p.second;
    double acc = 0.0;
    for (const auto& p : vw) {
        acc += p.second;
        if (acc >= 0.5 * total - 1e-9 * total) return p.first;
    }
    return vw.back().first;
}

// Lower node index, upper node index and the weight of the upper node, flat outside the axis (same rule as SabrCube).
void locate_axis(const std::vector<double>& x, double v, std::size_t& lo, std::size_t& hi, double& w) {
    if (x.size() == 1 || v <= x.front()) {
        lo = hi = 0;
        w = 0.0;
    } else if (v >= x.back()) {
        lo = hi = x.size() - 1;
        w = 0.0;
    } else {
        hi = static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), v) - x.begin()); // x[hi - 1] <= v < x[hi]
        lo = hi - 1;
        w = (v - x[lo]) / (x[hi] - x[lo]);
    }
}

void check_axis(const std::vector<double>& x, const char* name) {
    if (x.empty()) bad(std::string(name) + " is empty.");
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i]) || !(x[i] > 0.0)) bad(std::string(name) + "[" + std::to_string(i) + "] must be finite and > 0.");
        if (i > 0 && !(x[i] > x[i - 1])) bad(std::string(name) + " must be strictly increasing (index " + std::to_string(i) + ").");
    }
}

} // namespace

void SurfaceFitOptions::validate() const {
    check_axis(expiries, "options.expiries");
    check_axis(tenors, "options.tenors");
    if (!std::isfinite(beta) || !(beta >= 0.0 && beta <= 1.0)) bad("options.beta must lie in [0, 1].");
    if (!std::isfinite(shift) || !(shift >= 0.0)) bad("options.shift must be finite and >= 0.");
    if (!std::isfinite(tenor_tolerance) || !(tenor_tolerance > 0.0)) bad("options.tenor_tolerance must be finite and > 0.");
    if (min_cell_trades < 1) bad("options.min_cell_trades must be >= 1.");
    if (!std::isfinite(atm_window_bp) || !(atm_window_bp > 0.0)) bad("options.atm_window_bp must be finite and > 0.");
    if (!(weight_cap_percentile > 0.0 && weight_cap_percentile <= 1.0)) bad("options.weight_cap_percentile must lie in (0, 1].");
    if (!std::isfinite(huber_delta_bp) || !(huber_delta_bp > 0.0)) bad("options.huber_delta_bp must be finite and > 0.");
    if (!std::isfinite(rho_clip) || !(rho_clip > 0.0 && rho_clip < 1.0)) bad("options.rho_clip must lie in (0, 1).");
    if (!(nu0_min > 0.0) || !(nu0_max > nu0_min) || !std::isfinite(nu0_max)) bad("options: need 0 < nu0_min < nu0_max.");
    if (!std::isfinite(rho0_init) || !std::isfinite(rho1_init)) bad("options.rho0_init / rho1_init must be finite.");
    if (!(nu0_init > nu0_min && nu0_init < nu0_max)) bad("options.nu0_init must lie strictly inside (nu0_min, nu0_max).");
    if (!(gamma_init > 0.0 && gamma_init < 1.0)) bad("options.gamma_init must lie strictly inside (0, 1).");
    if (max_iter <= 0) bad("options.max_iter must be > 0.");
    if (!(tol > 0.0) || !(gtol > 0.0) || !(fd_step > 0.0)) bad("options.tol, gtol and fd_step must be > 0.");
}

double PooledSmile::rho(double T) const { return std::clamp(rho0 + rho1 * std::log(T), -rho_clip, rho_clip); }
double PooledSmile::nu(double T) const { return nu0 * std::exp(-gamma * std::log(T)); }

std::size_t SurfaceFitResult::n_observed() const {
    return static_cast<std::size_t>(std::count_if(cells.begin(), cells.end(), [](const SurfaceCell& c) { return c.observed; }));
}

// ---------------------------------------------------------------------------------------------------------------------
// bucketing

double expiry_bucket_window(double bucket) { return std::max(std::min(0.25, bucket / 3.0), 0.15 * bucket); }

std::optional<std::size_t> assign_expiry_bucket(const std::vector<double>& expiries, double T) {
    std::optional<std::size_t> best;
    double best_d = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < expiries.size(); ++k) {
        const double b = expiries[k], d = std::abs(T - b);
        if (d > expiry_bucket_window(b) + kEdgeTol) continue;
        if (d < best_d || (d == best_d && b < expiries[*best])) {
            best = k;
            best_d = d;
        }
    }
    return best;
}

std::optional<std::size_t> assign_tenor_bucket(const std::vector<double>& tenors, double tenor, double tolerance) {
    std::optional<std::size_t> best;
    double best_d = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < tenors.size(); ++k) {
        const double d = std::abs(tenor - tenors[k]);
        if (d < best_d || (d == best_d && tenors[k] < tenors[*best])) {
            best = k;
            best_d = d;
        }
    }
    if (best && best_d <= tolerance + kEdgeTol) return best;
    return std::nullopt;
}

// ---------------------------------------------------------------------------------------------------------------------
// gap filling

const char* to_string(FillRule r) noexcept {
    switch (r) {
    case FillRule::Spec: return "spec";
    case FillRule::Nearest: return "nearest";
    case FillRule::Idw: return "idw";
    }
    return "unknown";
}

namespace {

// Alternatives to the spec rule (Nearest, Idw): distances in (ln T, ln tenor), Euclidean, from every unobserved cell to every observed
// cell. Ties of the nearest cell (squared distances within 1e-12 of each other) go to the lower expiry, then the lower tenor, because the
// observed cells are scanned in row-major order and only a strictly smaller distance replaces the incumbent. The method flag is Interp
// when the cell lies strictly inside the bounding box of the observed cells in (ln T, ln tenor), else Extrap.
void fill_alternative(FillRule rule, const std::vector<double>& ln_e, const std::vector<double>& ln_t, const std::vector<double>& observed_atm,
                      const std::vector<bool>& observed, AtmFill& out) {
    const std::size_t ne = ln_e.size(), nt = ln_t.size();
    std::vector<std::size_t> obs;
    for (std::size_t k = 0; k < ne * nt; ++k)
        if (observed[k]) obs.push_back(k);
    std::size_t imin = ne, imax = 0, jmin = nt, jmax = 0;
    for (const auto k : obs) {
        imin = std::min(imin, k / nt);
        imax = std::max(imax, k / nt);
        jmin = std::min(jmin, k % nt);
        jmax = std::max(jmax, k % nt);
    }
    for (std::size_t i = 0; i < ne; ++i)
        for (std::size_t j = 0; j < nt; ++j) {
            const std::size_t k = i * nt + j;
            if (observed[k]) continue;
            double best_d2 = std::numeric_limits<double>::infinity(), num = 0.0, den = 0.0;
            std::size_t best = obs.front();
            for (const auto o : obs) {
                const double de = ln_e[i] - ln_e[o / nt], dt = ln_t[j] - ln_t[o % nt], d2 = de * de + dt * dt;
                if (d2 < best_d2 - 1e-12) {
                    best_d2 = d2;
                    best = o;
                }
                const double w = 1.0 / d2; // d2 > 0: the cell is unobserved and the axes are strictly increasing
                num += w * observed_atm[o];
                den += w;
            }
            out.atm[k] = rule == FillRule::Nearest ? observed_atm[best] : num / den;
            const bool inside = i > imin && i < imax && j > jmin && j < jmax;
            out.method[k] = inside ? FillMethod::Interp : FillMethod::Extrap;
        }
}

} // namespace

AtmFill fill_atm_gaps(const std::vector<double>& expiries, const std::vector<double>& tenors, const std::vector<double>& observed_atm,
                      const std::vector<bool>& observed, FillRule rule) {
    const std::size_t ne = expiries.size(), nt = tenors.size();
    if (ne == 0 || nt == 0) throw std::invalid_argument("fill_atm_gaps: empty expiry or tenor axis.");
    if (observed_atm.size() != ne * nt || observed.size() != ne * nt)
        throw std::invalid_argument("fill_atm_gaps: observed_atm / observed must have expiries.size() * tenors.size() entries.");
    if (std::count(observed.begin(), observed.end(), true) == 0) throw std::invalid_argument("fill_atm_gaps: no observed cell.");
    std::vector<double> ln_e(ne), ln_t(nt);
    for (std::size_t i = 0; i < ne; ++i) ln_e[i] = std::log(expiries[i]);
    for (std::size_t j = 0; j < nt; ++j) ln_t[j] = std::log(tenors[j]);

    AtmFill out;
    out.atm.assign(ne * nt, kNan);
    out.method.assign(ne * nt, FillMethod::Extrap);
    for (std::size_t k = 0; k < ne * nt; ++k)
        if (observed[k]) {
            out.atm[k] = observed_atm[k];
            out.method[k] = FillMethod::Observed;
        }
    if (rule != FillRule::Spec) {
        fill_alternative(rule, ln_e, ln_t, observed_atm, observed, out);
        return out;
    }

    // pass 1: along tenor inside every row with >= 2 observed cells
    std::vector<bool> known(observed.begin(), observed.end()); // observed or filled so far
    for (std::size_t i = 0; i < ne; ++i) {
        std::vector<std::size_t> obs;
        for (std::size_t j = 0; j < nt; ++j)
            if (observed[i * nt + j]) obs.push_back(j);
        if (obs.size() < 2) continue;
        for (std::size_t j = 0; j < nt; ++j) {
            const std::size_t k = i * nt + j;
            if (observed[k]) continue;
            known[k] = true;
            if (j < obs.front()) { // flat to the left / right of the row's observed range
                out.atm[k] = observed_atm[i * nt + obs.front()];
                out.method[k] = FillMethod::Extrap;
            } else if (j > obs.back()) {
                out.atm[k] = observed_atm[i * nt + obs.back()];
                out.method[k] = FillMethod::Extrap;
            } else {
                const auto hi_it = std::upper_bound(obs.begin(), obs.end(), j); // first observed column > j
                const std::size_t hi = *hi_it, lo = *(hi_it - 1);
                const double w = (ln_t[j] - ln_t[lo]) / (ln_t[hi] - ln_t[lo]);
                out.atm[k] = (1.0 - w) * observed_atm[i * nt + lo] + w * observed_atm[i * nt + hi];
                out.method[k] = FillMethod::Interp;
            }
        }
    }

    // pass 2: along expiry in every tenor column, from the cells known after pass 1 (rows with >= 2 observed cells, completed, plus the
    // observed cells of rows with exactly 1): linear in ln T between the nearest known cells, flat outside. The fills of this pass are not
    // sources of this pass (snapshot `src`).
    const std::vector<bool> src = known;
    std::vector<bool> column_has_source(nt, false);
    for (std::size_t j = 0; j < nt; ++j) {
        std::vector<std::size_t> rows;
        for (std::size_t i = 0; i < ne; ++i)
            if (src[i * nt + j]) rows.push_back(i);
        if (rows.empty()) continue;
        column_has_source[j] = true;
        for (std::size_t i = 0; i < ne; ++i) {
            const std::size_t k = i * nt + j;
            if (src[k]) continue;
            known[k] = true;
            const auto hi_it = std::upper_bound(rows.begin(), rows.end(), i); // first source row > i
            if (hi_it == rows.begin()) { // below the lowest source row: flat
                out.atm[k] = out.atm[rows.front() * nt + j];
                out.method[k] = FillMethod::Extrap;
            } else if (hi_it == rows.end()) {
                out.atm[k] = out.atm[rows.back() * nt + j];
                out.method[k] = FillMethod::Extrap;
            } else {
                const std::size_t hi = *hi_it, lo = *(hi_it - 1);
                const double w = (ln_e[i] - ln_e[lo]) / (ln_e[hi] - ln_e[lo]);
                out.atm[k] = (1.0 - w) * out.atm[lo * nt + j] + w * out.atm[hi * nt + j];
                const bool flat = out.method[lo * nt + j] == FillMethod::Extrap || out.method[hi * nt + j] == FillMethod::Extrap;
                out.method[k] = flat ? FillMethod::Extrap : FillMethod::Interp;
            }
        }
    }

    // pass 3 (only when no row has >= 2 observed cells, so that some tenor columns had no source in pass 2): every row along tenor from
    // the columns completed by pass 2, linear in ln tenor, flat outside, same method propagation.
    std::vector<std::size_t> cols;
    for (std::size_t j = 0; j < nt; ++j)
        if (column_has_source[j]) cols.push_back(j);
    if (cols.size() < nt) {
        for (std::size_t i = 0; i < ne; ++i)
            for (std::size_t j = 0; j < nt; ++j) {
                if (column_has_source[j]) continue;
                const std::size_t k = i * nt + j;
                const auto hi_it = std::upper_bound(cols.begin(), cols.end(), j); // first completed column > j
                if (hi_it == cols.begin()) {
                    out.atm[k] = out.atm[i * nt + cols.front()];
                    out.method[k] = FillMethod::Extrap;
                } else if (hi_it == cols.end()) {
                    out.atm[k] = out.atm[i * nt + cols.back()];
                    out.method[k] = FillMethod::Extrap;
                } else {
                    const std::size_t hi = *hi_it, lo = *(hi_it - 1);
                    const double w = (ln_t[j] - ln_t[lo]) / (ln_t[hi] - ln_t[lo]);
                    out.atm[k] = (1.0 - w) * out.atm[i * nt + lo] + w * out.atm[i * nt + hi];
                    const bool flat = out.method[i * nt + lo] == FillMethod::Extrap || out.method[i * nt + hi] == FillMethod::Extrap;
                    out.method[k] = flat ? FillMethod::Extrap : FillMethod::Interp;
                }
            }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// the fit

namespace {

struct UsedTrade {
    std::size_t trade, cell, slot;
    double T, K, F, vol_bp, w;
};

// Independent per-cell smile fits (see CellDiagnostic).
std::vector<CellDiagnostic> run_diagnostics(const std::vector<market::SwaptionTrade>& trades, const SurfaceFitResult& res,
                                            const SurfaceFitOptions& opt, const std::vector<double>& weight_of_trade) {
    std::vector<CellDiagnostic> out;
    const std::size_t ntn = res.tenors.size();
    for (const auto& c : res.cells) {
        if (!c.observed || c.count < 0 || static_cast<std::size_t>(c.count) < opt.diagnostic_min_trades) continue;
        const std::size_t flat = c.i * ntn + c.j;
        std::vector<std::size_t> idx;
        for (std::size_t t = 0; t < trades.size(); ++t)
            if (res.trade_cell[t] == static_cast<int>(flat)) idx.push_back(t);

        CellDiagnostic d;
        d.i = c.i;
        d.j = c.j;
        d.n_trades = idx.size();
        std::vector<std::pair<double, double>> fw, tw;
        for (auto t : idx) {
            fw.emplace_back(trades[t].forward, trades[t].notional);
            tw.emplace_back(trades[t].expiry, trades[t].notional);
        }
        d.forward = weighted_median(fw);
        d.expiry = weighted_median(tw);
        d.pooled_rho = res.pooled.rho(d.expiry);
        d.pooled_nu = res.pooled.nu(d.expiry);

        // quotes at F + (K_i - F_i), sorted by strike, merged within 1e-12
        struct Q {
            double k, vol, notional, w2;
        };
        std::vector<Q> qs;
        for (auto t : idx)
            qs.push_back({d.forward + (trades[t].strike - trades[t].forward), trades[t].normal_vol, trades[t].notional,
                          weight_of_trade[t] * weight_of_trade[t]});
        std::sort(qs.begin(), qs.end(), [](const Q& a, const Q& b) { return a.k < b.k; });
        SmileQuotes q;
        q.expiry = d.expiry;
        q.tenor = res.tenors[c.j];
        q.forward = d.forward;
        for (std::size_t a = 0; a < qs.size();) {
            std::size_t b = a + 1;
            while (b < qs.size() && qs[b].k - qs[a].k <= 1e-12) ++b;
            std::vector<std::pair<double, double>> vv;
            double w2 = 0.0;
            for (std::size_t m = a; m < b; ++m) {
                vv.emplace_back(qs[m].vol, qs[m].notional);
                w2 += qs[m].w2;
            }
            q.strikes.push_back(qs[a].k);
            q.normal_vols.push_back(weighted_median(vv));
            q.weights.push_back(w2);
            a = b;
        }
        d.n_quotes = q.strikes.size();
        SabrCalibrationOptions co;
        co.beta = res.beta;
        co.shift = res.shift;
        co.alpha_mode = opt.diagnostic_alpha_mode;
        try {
            const auto r = calibrate_sabr(q, co);
            d.ok = true;
            d.params = r.params;
            d.weighted_rmse_bp = r.weighted_rmse_bp;
            d.status = r.status;
            d.at_bound = r.at_bound;
        } catch (const std::exception& e) {
            d.ok = false;
            d.message = e.what();
        }
        out.push_back(std::move(d));
    }
    return out;
}

} // namespace

SurfaceFitResult fit_sabr_surface(const std::vector<market::SwaptionTrade>& trades, const SurfaceFitOptions& opt) {
    opt.validate();
    if (trades.empty()) bad("trades is empty.");
    const std::size_t n_trades = trades.size();
    for (std::size_t i = 0; i < n_trades; ++i) {
        const auto& t = trades[i];
        const std::string at = "trades[" + std::to_string(i) + "].";
        if (!std::isfinite(t.expiry) || !(t.expiry > 0.0)) bad(at + "expiry must be finite and > 0.");
        if (!std::isfinite(t.tenor) || !(t.tenor > 0.0)) bad(at + "tenor must be finite and > 0.");
        if (!std::isfinite(t.strike)) bad(at + "strike must be finite.");
        if (!std::isfinite(t.forward)) bad(at + "forward must be finite.");
        if (!std::isfinite(t.normal_vol) || !(t.normal_vol > 0.0)) bad(at + "normal_vol must be finite and > 0.");
        if (!std::isfinite(t.notional) || !(t.notional > 0.0)) bad(at + "notional must be finite and > 0.");
        if (opt.beta > 0.0) {
            if (!(t.forward + opt.shift > 0.0)) bad(at + "forward + shift must be > 0 when beta > 0.");
            if (!(t.strike + opt.shift > 0.0)) bad(at + "strike + shift must be > 0 when beta > 0.");
        }
    }

    const std::size_t ne = opt.expiries.size(), ntn = opt.tenors.size(), ncell = ne * ntn;
    SurfaceFitResult res;
    res.expiries = opt.expiries;
    res.tenors = opt.tenors;
    res.beta = opt.beta;
    res.shift = opt.shift;
    res.loss = opt.loss;
    res.huber_delta_bp = opt.huber_delta_bp;
    res.fill_rule = opt.fill_rule;
    res.n_trades = n_trades;
    res.cells.resize(ncell);
    for (std::size_t i = 0; i < ne; ++i)
        for (std::size_t j = 0; j < ntn; ++j) {
            auto& c = res.cells[i * ntn + j];
            c.i = i;
            c.j = j;
            c.expiry = opt.expiries[i];
            c.tenor = opt.tenors[j];
        }

    // ---- bucketing ----
    res.trade_cell.assign(n_trades, -1);
    std::vector<double> raw_w(n_trades), assigned_w;
    for (std::size_t t = 0; t < n_trades; ++t) {
        raw_w[t] = std::sqrt(trades[t].notional);
        const auto ie = assign_expiry_bucket(opt.expiries, trades[t].expiry);
        const auto jt = assign_tenor_bucket(opt.tenors, trades[t].tenor, opt.tenor_tolerance);
        if (!ie || !jt) {
            ++res.n_unassigned;
            continue;
        }
        const std::size_t flat = *ie * ntn + *jt;
        res.trade_cell[t] = static_cast<int>(flat);
        auto& c = res.cells[flat];
        ++c.count;
        if (std::abs(trades[t].strike - trades[t].forward) * 1e4 <= opt.atm_window_bp + 1e-9) ++c.count_near_atm;
        assigned_w.push_back(raw_w[t]);
    }

    // ---- weights: sqrt(notional) capped at the nearest-rank percentile over the assigned trades ----
    if (!assigned_w.empty()) {
        std::sort(assigned_w.begin(), assigned_w.end());
        const auto n = static_cast<double>(assigned_w.size());
        auto rank = static_cast<std::size_t>(std::ceil(opt.weight_cap_percentile * n - 1e-9));
        rank = std::clamp<std::size_t>(rank, 1, assigned_w.size());
        res.weight_cap = assigned_w[rank - 1];
    }

    // ---- observed cells ----
    std::vector<std::size_t> slot_of_cell(ncell, static_cast<std::size_t>(-1));
    std::size_t n_obs = 0;
    for (std::size_t k = 0; k < ncell; ++k) {
        auto& c = res.cells[k];
        c.observed = static_cast<std::size_t>(c.count) >= opt.min_cell_trades && c.count_near_atm >= 1;
        if (c.observed) slot_of_cell[k] = n_obs++;
    }
    if (n_obs == 0)
        bad("no observed cell: no grid cell has >= " + std::to_string(opt.min_cell_trades) + " assigned trades with at least one within +-" +
            std::to_string(opt.atm_window_bp) + " bp of its forward (" + std::to_string(n_trades - res.n_unassigned) + " of " +
            std::to_string(n_trades) + " trades assigned to the grid).");
    if (n_obs < 2) bad("fewer than 2 observed cells (found 1): the pooled smile cannot be fitted.");

    std::vector<UsedTrade> used;
    std::vector<double> weight_of_trade(n_trades, 0.0); // capped (unnormalised) sqrt(notional), assigned trades
    double wsum = 0.0;
    for (std::size_t t = 0; t < n_trades; ++t) {
        if (res.trade_cell[t] < 0) continue;
        const auto flat = static_cast<std::size_t>(res.trade_cell[t]);
        weight_of_trade[t] = std::min(raw_w[t], res.weight_cap);
        if (!res.cells[flat].observed) {
            ++res.n_excluded;
            continue;
        }
        used.push_back({t, flat, slot_of_cell[flat], trades[t].expiry, trades[t].strike, trades[t].forward, 1e4 * trades[t].normal_vol,
                        weight_of_trade[t]});
        wsum += weight_of_trade[t];
    }
    res.n_used = used.size();
    const double wmean = wsum / static_cast<double>(used.size());
    for (auto& u : used) u.w /= wmean;
    for (auto& w : weight_of_trade) w /= wmean; // the diagnostics use the same normalised weights

    // ---- starts: the cells' ATM vols start from the data, the pooled smile from a deterministic grid + the user's guess ----
    const auto P = static_cast<Eigen::Index>(4 + n_obs);
    std::vector<double> atm_start(n_obs, 0.0); // ln of the start ATM vol in bp
    for (std::size_t k = 0; k < ncell; ++k) {
        if (!res.cells[k].observed) continue;
        std::vector<std::pair<double, double>> vw;
        for (std::size_t t = 0; t < n_trades; ++t)
            if (res.trade_cell[t] == static_cast<int>(k) &&
                std::abs(trades[t].strike - trades[t].forward) * 1e4 <= opt.atm_window_bp + 1e-9)
                vw.emplace_back(trades[t].normal_vol, trades[t].notional);
        atm_start[slot_of_cell[k]] = std::log(1e4 * weighted_median(vw));
    }
    struct Start {
        double rho0, rho1, nu0, gamma;
    };
    std::vector<Start> starts;
    if (opt.multi_start) // gamma outermost, then rho0, then nu0; grid nu0 outside the box (nu0_min, nu0_max) are skipped
        for (const double g : kStartGamma)
            for (const double r0 : kStartRho0)
                for (const double n0 : kStartNu0)
                    if (n0 > opt.nu0_min && n0 < opt.nu0_max) starts.push_back({r0, opt.rho1_init, n0, g});
    starts.push_back({opt.rho0_init, opt.rho1_init, opt.nu0_init, opt.gamma_init}); // the user's guess, last
    auto make_x0 = [&](const Start& st) {
        Eigen::VectorXd x0(P);
        x0(0) = st.rho0;
        x0(1) = st.rho1;
        x0(2) = pos_to(st.nu0, opt.nu0_min, opt.nu0_max);
        x0(3) = logit(st.gamma);
        for (std::size_t k = 0; k < n_obs; ++k) x0(static_cast<Eigen::Index>(4 + k)) = atm_start[k];
        return x0;
    };

    // ---- residuals ----
    auto pooled_from = [&](const Eigen::VectorXd& x) {
        PooledSmile p;
        p.rho0 = x(0);
        p.rho1 = x(1);
        p.nu0 = pos_from(x(2), opt.nu0_min, opt.nu0_max);
        p.gamma = logistic(x(3));
        p.rho_clip = opt.rho_clip;
        return p;
    };
    // model - market in bp per used trade; NaN where the model rejects the parameters.
    auto model_errors = [&](const Eigen::VectorXd& x, std::vector<double>* model_bp) {
        const PooledSmile p = pooled_from(x);
        Eigen::VectorXd e(static_cast<Eigen::Index>(used.size()));
        for (std::size_t k = 0; k < used.size(); ++k) {
            const auto& u = used[k];
            const double sigma = 1e-4 * std::exp(x(static_cast<Eigen::Index>(4 + u.slot)));
            double mv = kNan;
            if (std::isfinite(sigma) && sigma > 0.0) {
                try {
                    const double rho = p.rho(u.T), nu = p.nu(u.T);
                    const double alpha = vol::sabr_atm_alpha(u.F, u.T, sigma, opt.beta, rho, nu, opt.shift);
                    mv = 1e4 * vol::sabr_normal_vol(u.F, u.K, u.T, {alpha, opt.beta, rho, nu, opt.shift});
                } catch (const std::invalid_argument&) {
                    mv = kNan;
                }
            }
            if (model_bp) (*model_bp)[k] = mv;
            e(static_cast<Eigen::Index>(k)) = std::isfinite(mv) && mv > 0.0 ? mv - u.vol_bp : kNan;
        }
        return e;
    };
    const double delta = opt.huber_delta_bp;
    const bool huber = opt.loss == SurfaceLoss::Huber;
    auto residuals = [&](const Eigen::VectorXd& x) {
        Eigen::VectorXd r = model_errors(x, nullptr);
        for (std::size_t k = 0; k < used.size(); ++k) {
            double& v = r(static_cast<Eigen::Index>(k));
            if (!std::isfinite(v)) {
                v = used[k].w * kPenaltyBp;
                continue;
            }
            const double a = std::abs(v);
            if (huber && a > delta) v = std::copysign(std::sqrt(2.0 * delta * a - delta * delta), v);
            v *= used[k].w;
        }
        return r;
    };

    // ---- LM from every start; the lowest final cost wins (ties -> the first start in grid order) ----
    struct Run {
        math::OptimResult lm;
        PooledSmile pooled;
        bool finite;
    };
    std::vector<Run> runs;
    runs.reserve(starts.size());
    for (const auto& st : starts) {
        Run run{math::levenberg_marquardt(residuals, make_x0(st), opt.max_iter, opt.tol, opt.fd_step, opt.gtol), {}, false};
        const Eigen::VectorXd ek = model_errors(run.lm.x, nullptr);
        run.finite = std::isfinite(run.lm.fx);
        for (Eigen::Index k = 0; k < ek.size(); ++k) run.finite = run.finite && std::isfinite(ek(k));
        run.pooled = pooled_from(run.lm.x);
        runs.push_back(std::move(run));
    }
    std::size_t best = runs.size();
    for (std::size_t k = 0; k < runs.size(); ++k)
        if (runs[k].finite && (best == runs.size() || runs[k].lm.fx < runs[best].lm.fx)) best = k;
    if (best == runs.size()) throw std::runtime_error("fit_sabr_surface: the LM ended at parameters the SABR model rejects (no finite fit).");
    const double best_cost = runs[best].lm.fx;
    res.n_starts = static_cast<int>(runs.size());
    std::size_t second = runs.size();
    for (std::size_t k = 0; k < runs.size(); ++k) {
        if (!runs[k].finite) {
            ++res.n_starts_failed;
            continue;
        }
        if (runs[k].lm.fx <= best_cost * (1.0 + kStartCostRtol) + kStartCostAtol) ++res.n_starts_at_best;
        const auto& a = runs[k].pooled;
        const auto& w = runs[best].pooled;
        const bool distinct = std::abs(a.rho0 - w.rho0) > kDistinctTol || std::abs(a.rho1 - w.rho1) > kDistinctTol ||
                              std::abs(a.nu0 - w.nu0) > kDistinctTol || std::abs(a.gamma - w.gamma) > kDistinctTol;
        if (distinct && (second == runs.size() || runs[k].lm.fx < runs[second].lm.fx)) second = k;
    }
    if (second != runs.size()) {
        res.has_second_minimum = true;
        res.second_cost = runs[second].lm.fx;
        res.second_pooled = runs[second].pooled;
        res.second_status = runs[second].lm.converged ? CalibrationStatus::Converged
                            : runs[second].lm.stalled ? CalibrationStatus::Stalled
                                                      : CalibrationStatus::MaxIter;
    }
    const auto& lm = runs[best].lm;
    std::vector<double> model_bp(used.size());
    const Eigen::VectorXd e = model_errors(lm.x, &model_bp);

    res.pooled = runs[best].pooled;
    res.status = lm.converged ? CalibrationStatus::Converged : lm.stalled ? CalibrationStatus::Stalled : CalibrationStatus::MaxIter;
    res.converged = lm.converged;
    res.iterations = lm.iterations;
    res.gradient_measure = lm.gradient_measure;
    res.cost = lm.fx;
    if (flagged(pos_frac(res.pooled.nu0, opt.nu0_min, opt.nu0_max))) res.at_bound.emplace_back("nu0");
    if (res.pooled.gamma < kBoundFlag || res.pooled.gamma > 1.0 - kBoundFlag) res.at_bound.emplace_back("gamma");

    // ---- per-trade residuals, per-cell RMSE ----
    std::vector<double> cell_ss(ncell, 0.0), cell_w2(ncell, 0.0);
    double tot_ss = 0.0, tot_w2 = 0.0;
    for (std::size_t k = 0; k < used.size(); ++k) {
        const auto& u = used[k];
        const double err = e(static_cast<Eigen::Index>(k));
        res.residuals.push_back({u.trade, u.cell, model_bp[k], u.vol_bp, err, u.w});
        cell_ss[u.cell] += u.w * u.w * err * err;
        cell_w2[u.cell] += u.w * u.w;
        tot_ss += u.w * u.w * err * err;
        tot_w2 += u.w * u.w;
        if (std::abs(res.pooled.rho0 + res.pooled.rho1 * std::log(u.T)) > opt.rho_clip) ++res.n_rho_clipped;
    }
    res.weighted_rmse_bp = std::sqrt(tot_ss / tot_w2);

    // ---- cells: fitted ATM, then gap filling ----
    std::vector<double> obs_atm(ncell, kNan);
    std::vector<bool> obs_flag(ncell, false);
    for (std::size_t k = 0; k < ncell; ++k) {
        auto& c = res.cells[k];
        if (!c.observed) continue;
        obs_atm[k] = 1e-4 * std::exp(lm.x(static_cast<Eigen::Index>(4 + slot_of_cell[k])));
        obs_flag[k] = true;
        c.rmse_bp = std::sqrt(cell_ss[k] / cell_w2[k]);
    }
    const AtmFill fill = fill_atm_gaps(opt.expiries, opt.tenors, obs_atm, obs_flag, opt.fill_rule);
    for (std::size_t k = 0; k < ncell; ++k) {
        auto& c = res.cells[k];
        c.atm_vol = fill.atm[k];
        c.method = fill.method[k];
        c.rho = res.pooled.rho(c.expiry);
        c.nu = res.pooled.nu(c.expiry);
    }

    res.diagnostics = run_diagnostics(trades, res, opt, weight_of_trade);
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// fit statistics

SurfaceFitStats surface_fit_stats(const SurfaceFitResult& fit, double gross_threshold_bp) {
    if (!std::isfinite(gross_threshold_bp) || !(gross_threshold_bp > 0.0))
        throw std::invalid_argument("surface_fit_stats: gross_threshold_bp must be finite and > 0.");
    SurfaceFitStats st;
    st.gross_threshold_bp = gross_threshold_bp;
    st.n_used = fit.residuals.size();
    st.rmse_pooled_bp = fit.weighted_rmse_bp;
    if (fit.residuals.empty()) return st;

    std::vector<double> abs_res;
    abs_res.reserve(fit.residuals.size());
    double sse = 0.0, sse_gross = 0.0, sse_other = 0.0, w2_other = 0.0;
    for (const auto& r : fit.residuals) {
        const double a = std::abs(r.residual_bp), q = r.weight * r.weight * r.residual_bp * r.residual_bp;
        abs_res.push_back(a);
        sse += q;
        if (a > gross_threshold_bp) {
            ++st.n_gross;
            sse_gross += q;
        } else {
            sse_other += q;
            w2_other += r.weight * r.weight;
        }
    }
    std::sort(abs_res.begin(), abs_res.end());
    const std::size_t n = abs_res.size();
    st.median_abs_residual_bp = n % 2 == 1 ? abs_res[n / 2] : 0.5 * (abs_res[n / 2 - 1] + abs_res[n / 2]);
    const auto rank = std::clamp<std::size_t>(static_cast<std::size_t>(std::ceil(0.9 * static_cast<double>(n) - 1e-9)), 1, n);
    st.p90_abs_residual_bp = abs_res[rank - 1];
    st.gross_sse_share = sse > 0.0 ? sse_gross / sse : 0.0;
    st.rmse_ex_gross_bp = w2_other > 0.0 ? std::sqrt(sse_other / w2_other) : kNan;

    // flat-ATM-per-cell baseline: one flat vol per cell, same loss and delta as the fit
    std::vector<std::vector<const SurfaceTradeResidual*>> by_cell(fit.cells.size());
    for (const auto& r : fit.residuals)
        if (r.cell < by_cell.size()) by_cell[r.cell].push_back(&r);
    const bool huber = fit.loss == SurfaceLoss::Huber;
    const double delta = fit.huber_delta_bp;
    double sse_flat = 0.0, w2_flat = 0.0;
    for (const auto& rs : by_cell) {
        if (rs.empty()) continue;
        double lo = rs.front()->market_vol_bp, hi = lo, wsum = 0.0, wv = 0.0;
        for (const auto* r : rs) {
            lo = std::min(lo, r->market_vol_bp);
            hi = std::max(hi, r->market_vol_bp);
            wsum += r->weight * r->weight;
            wv += r->weight * r->weight * r->market_vol_bp;
        }
        double sigma = wv / wsum; // least squares
        if (huber) {              // d/dsigma of sum w^2 h(sigma - v)^2 = 2 sum w^2 clamp(sigma - v, -delta, delta), nondecreasing in sigma
            for (int it = 0; it < 200 && hi - lo > 1e-12; ++it) {
                const double mid = 0.5 * (lo + hi);
                double g = 0.0;
                for (const auto* r : rs) g += r->weight * r->weight * std::clamp(mid - r->market_vol_bp, -delta, delta);
                (g < 0.0 ? lo : hi) = mid;
            }
            sigma = 0.5 * (lo + hi);
        }
        for (const auto* r : rs) {
            const double e = sigma - r->market_vol_bp;
            sse_flat += r->weight * r->weight * e * e;
            w2_flat += r->weight * r->weight;
        }
    }
    st.rmse_flat_atm_bp = w2_flat > 0.0 ? std::sqrt(sse_flat / w2_flat) : kNan;
    return st;
}

// ---------------------------------------------------------------------------------------------------------------------
// cube

vol::SabrCube build_real_cube(const curve::DiscountCurve& curve, const SurfaceFitResult& fit, const RealCubeOptions& options) {
    if (fit.cells.size() != fit.expiries.size() * fit.tenors.size() || fit.cells.empty())
        throw std::invalid_argument("build_real_cube: the fit result has no full grid.");
    std::vector<vol::SabrCubeCell> cells;
    cells.reserve(fit.cells.size());
    for (const auto& c : fit.cells) {
        const double F = vol::swap_forward_annuity(curve, c.expiry, c.tenor, options.fixed_freq).forward;
        vol::SabrParams p;
        try {
            p = {vol::sabr_atm_alpha(F, c.expiry, c.atm_vol, fit.beta, c.rho, c.nu, fit.shift), fit.beta, c.rho, c.nu, fit.shift};
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("build_real_cube: cell (expiry " + std::to_string(c.expiry) + ", tenor " + std::to_string(c.tenor) +
                                        "): " + e.what());
        }
        cells.push_back({c.expiry, c.tenor, p, F, CalibrationStatus::Converged});
    }
    return vol::SabrCube(curve, std::move(cells), options.fixed_freq);
}

// ---------------------------------------------------------------------------------------------------------------------
// data support

double data_support(const std::vector<double>& expiries, const std::vector<double>& tenors, const std::vector<bool>& observed,
                    const trade::BermudanSwaption& b) {
    if (expiries.empty() || tenors.empty()) throw std::invalid_argument("data_support: empty expiry or tenor axis.");
    if (observed.size() != expiries.size() * tenors.size())
        throw std::invalid_argument("data_support: observed must have expiries.size() * tenors.size() entries.");
    b.validate();
    const std::size_t nt = tenors.size();
    double total = 0.0;
    for (double t : b.exercise_times) {
        std::size_t i0, i1, j0, j1;
        double wi, wj;
        locate_axis(expiries, t, i0, i1, wi);
        locate_axis(tenors, b.end - t, j0, j1, wj);
        const double s = ((observed[i0 * nt + j0] ? (1.0 - wi) * (1.0 - wj) : 0.0) + (observed[i0 * nt + j1] ? (1.0 - wi) * wj : 0.0)) +
                         ((observed[i1 * nt + j0] ? wi * (1.0 - wj) : 0.0) + (observed[i1 * nt + j1] ? wi * wj : 0.0));
        total += s;
    }
    return std::clamp(total / static_cast<double>(b.exercise_times.size()), 0.0, 1.0);
}

double data_support(const SurfaceFitResult& fit, const trade::BermudanSwaption& b) {
    std::vector<bool> obs;
    obs.reserve(fit.cells.size());
    for (const auto& c : fit.cells) obs.push_back(c.observed);
    return data_support(fit.expiries, fit.tenors, obs, b);
}

double data_support(const SurfaceFitResult& fit, const vol::SabrCube& cube, const trade::BermudanSwaption& b) {
    if (cube.expiries() != fit.expiries || cube.tenors() != fit.tenors)
        throw std::invalid_argument("data_support: the cube grid differs from the fit's grid.");
    return data_support(fit, b);
}

} // namespace rvx::calib
