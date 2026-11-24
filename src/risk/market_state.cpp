#include "rvx/risk/market_state.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>

namespace rvx::risk {

const char* to_string(SmileDynamics d) noexcept {
    switch (d) {
    case SmileDynamics::StickyAtm: return "sticky_atm";
    case SmileDynamics::SabrBackbone: return "sabr_backbone";
    case SmileDynamics::StickyStrike: return "sticky_strike";
    }
    return "unknown";
}

std::size_t RebaseReport::n_failed() const noexcept {
    return static_cast<std::size_t>(std::count_if(cells.begin(), cells.end(), [](const CellRebase& c) { return c.failed; }));
}

std::size_t RebaseReport::n_not_converged() const noexcept {
    return static_cast<std::size_t>(std::count_if(
        cells.begin(), cells.end(), [](const CellRebase& c) { return !c.failed && c.status != calib::CalibrationStatus::Converged; }));
}

double RebaseReport::rmse_bp() const noexcept {
    double s = 0.0;
    std::size_t n = 0;
    for (const auto& c : cells)
        if (!c.failed) {
            s += c.rmse_bp * c.rmse_bp;
            ++n;
        }
    return n ? std::sqrt(s / static_cast<double>(n)) : 0.0;
}

double RebaseReport::max_abs_err_bp() const noexcept {
    double m = 0.0;
    for (const auto& c : cells)
        if (!c.failed) m = std::max(m, c.max_abs_err_bp);
    return m;
}

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

void check_offsets(const std::vector<double>& offs) {
    if (offs.empty()) bad("rebase_cube: strike_offsets_bp is empty.");
    for (std::size_t k = 0; k < offs.size(); ++k) {
        if (!std::isfinite(offs[k])) bad("rebase_cube: strike_offsets_bp must be finite.");
        if (k > 0 && !(offs[k] > offs[k - 1])) bad("rebase_cube: strike_offsets_bp must be strictly increasing.");
    }
}

// StickyStrike refit of one cell around its new forward; the quotes are the base cube's vols at the base absolute strikes.
CellRebase refit_cell(const vol::SabrCube& base, const vol::SabrCubeCell& c, double f_new, const RebaseOptions& opt, vol::SabrCubeCell& out) {
    CellRebase rep;
    rep.expiry = c.expiry;
    rep.tenor = c.tenor;
    const double f_old = base.forward(c.expiry, c.tenor);
    std::vector<double> strikes;
    for (double off : opt.strike_offsets_bp) {
        const double k = f_old + 1e-4 * off;
        if (base.beta() > 0.0 && !(k + base.shift() > 0.0)) continue; // beta > 0 needs K + shift > 0
        strikes.push_back(k);
    }
    // ATM anchor: the base cube's vol at the new forward (skipped when a quoted strike is within 1e-9 of it: that quote is the anchor).
    const bool has_anchor = std::any_of(strikes.begin(), strikes.end(), [&](double k) { return std::abs(k - f_new) < 1e-9; });
    if (!has_anchor) strikes.insert(std::upper_bound(strikes.begin(), strikes.end(), f_new), f_new);
    calib::SmileQuotes q;
    q.expiry = c.expiry;
    q.tenor = c.tenor;
    q.forward = f_new;
    q.strikes = strikes;
    for (double k : strikes) q.normal_vols.push_back(base.normal_vol(c.expiry, c.tenor, k));
    calib::SabrCalibrationOptions o = opt.sabr;
    o.beta = base.beta();
    o.shift = base.shift();
    o.alpha_mode = calib::AlphaMode::AtmExact;
    try {
        const auto r = calib::calibrate_sabr(q, o);
        out.params = r.params;
        out.status = r.status;
        rep.status = r.status;
        rep.rmse_bp = r.rmse_bp;
        rep.max_abs_err_bp = r.max_abs_err_bp;
    } catch (const std::exception& e) {
        rep.failed = true;
        rep.status = calib::CalibrationStatus::MaxIter;
        rep.message = e.what();
    }
    return rep;
}

} // namespace

vol::SabrCube rebase_cube(const vol::SabrCube& base, const curve::DiscountCurve& new_curve, SmileDynamics dynamics, const RebaseOptions& options,
                          RebaseReport* report) {
    if (new_curve.empty()) bad("rebase_cube: new_curve is empty.");
    if (dynamics == SmileDynamics::StickyStrike) check_offsets(options.strike_offsets_bp);
    std::vector<vol::SabrCubeCell> cells;
    cells.reserve(base.expiries().size() * base.tenors().size());
    RebaseReport rep;
    for (std::size_t i = 0; i < base.expiries().size(); ++i)
        for (std::size_t j = 0; j < base.tenors().size(); ++j) {
            const vol::SabrCubeCell& c = base.cell(i, j);
            vol::SabrCubeCell out = c;
            out.forward = vol::swap_forward_annuity(new_curve, c.expiry, c.tenor, base.fixed_freq()).forward;
            const auto sticky_atm = [&] {
                out.params.alpha = vol::sabr_atm_alpha(out.forward, c.expiry, base.cell_atm_vol(i, j), c.params.beta, c.params.rho, c.params.nu,
                                                       c.params.shift);
            };
            switch (dynamics) {
            case SmileDynamics::StickyAtm: sticky_atm(); break;
            case SmileDynamics::SabrBackbone: break; // (alpha, beta, rho, nu) kept
            case SmileDynamics::StickyStrike: {
                CellRebase r = refit_cell(base, c, out.forward, options, out);
                if (r.failed) sticky_atm();
                rep.cells.push_back(std::move(r));
                break;
            }
            }
            cells.push_back(out);
        }
    if (report) *report = std::move(rep);
    return vol::SabrCube(new_curve, std::move(cells), base.fixed_freq());
}

namespace {

// The coupon frequency in use: ParCurveQuotes::coupon_freq and MarketStateOptions::coupon_freq both default to 2; a non-default one wins.
market::ParCurveQuotes with_coupon_freq(market::ParCurveQuotes par, int option_freq) {
    if (par.coupon_freq != 2 && option_freq != 2 && par.coupon_freq != option_freq)
        bad("MarketState: par.coupon_freq (" + std::to_string(par.coupon_freq) + ") and options.coupon_freq (" + std::to_string(option_freq) +
            ") disagree.");
    if (par.coupon_freq == 2) par.coupon_freq = option_freq;
    return par;
}

MarketStateOptions with_coupon_freq(MarketStateOptions options, int freq) {
    options.coupon_freq = freq;
    return options;
}

vol::SabrCube build_cube(const market::ParCurveQuotes& par, std::vector<vol::SabrCubeCell> cells, int fixed_freq) {
    if (par.tenors.size() != par.par_yields.size()) bad("MarketState: par tenors and par_yields must have the same size.");
    if (par.tenors.empty()) bad("MarketState: no par quotes.");
    return vol::SabrCube(curve::bootstrap_par_curve(par.tenors, par.par_yields, par.coupon_freq), std::move(cells), fixed_freq);
}

void check_finite(double h, const char* who) {
    if (!std::isfinite(h)) bad(std::string("MarketState::") + who + ": the bump must be finite.");
}

} // namespace

MarketState::MarketState(market::ParCurveQuotes par, std::vector<vol::SabrCubeCell> cells, SmileDynamics dynamics, int fixed_freq,
                         MarketStateOptions options)
    : par_(with_coupon_freq(std::move(par), options.coupon_freq)), cube_(build_cube(par_, std::move(cells), fixed_freq)), dynamics_(dynamics),
      options_(with_coupon_freq(std::move(options), par_.coupon_freq)) {}

MarketState::MarketState(market::ParCurveQuotes par, vol::SabrCube cube, SmileDynamics dynamics, MarketStateOptions options, RebaseReport report)
    : par_(std::move(par)), cube_(std::move(cube)), dynamics_(dynamics), options_(std::move(options)), report_(std::move(report)) {}

MarketState MarketState::with_dynamics(SmileDynamics d) const { return MarketState(par_, cube_, d, options_, RebaseReport{}); }

MarketState MarketState::with_cube(vol::SabrCube cube) const { return MarketState(par_, std::move(cube), dynamics_, options_, RebaseReport{}); }

MarketState MarketState::from_par(market::ParCurveQuotes par) const {
    const curve::DiscountCurve c = curve::bootstrap_par_curve(par.tenors, par.par_yields, par.coupon_freq);
    RebaseReport rep;
    vol::SabrCube cube = rebase_cube(cube_, c, dynamics_, options_.rebase, &rep);
    return MarketState(std::move(par), std::move(cube), dynamics_, options_, std::move(rep));
}

MarketState MarketState::bumped_pillar(std::size_t i, double h) const {
    check_finite(h, "bumped_pillar");
    if (i >= par_.par_yields.size())
        bad("MarketState::bumped_pillar: pillar index " + std::to_string(i) + " out of range (" + std::to_string(par_.par_yields.size()) + " pillars).");
    market::ParCurveQuotes p = par_;
    p.par_yields[i] += h;
    return from_par(std::move(p));
}

MarketState MarketState::bumped_parallel(double h) const {
    check_finite(h, "bumped_parallel");
    market::ParCurveQuotes p = par_;
    for (double& y : p.par_yields) y += h;
    return from_par(std::move(p));
}

void MarketState::check_cell(std::size_t i, std::size_t j, const char* who) const {
    if (i >= cube_.expiries().size() || j >= cube_.tenors().size())
        bad(std::string("MarketState::") + who + ": unknown cell (" + std::to_string(i) + ", " + std::to_string(j) + ") in a " +
            std::to_string(cube_.expiries().size()) + " x " + std::to_string(cube_.tenors().size()) + " cube.");
}

MarketState MarketState::bumped_atm_vol(std::size_t i, std::size_t j, double h) const {
    check_finite(h, "bumped_atm_vol");
    check_cell(i, j, "bumped_atm_vol");
    return with_cube(cube_.bumped_atm_vol(i, j, h));
}

MarketState MarketState::bumped_all_atm_vol(double h) const {
    check_finite(h, "bumped_all_atm_vol");
    vol::SabrCube c = cube_;
    for (std::size_t i = 0; i < cube_.expiries().size(); ++i)
        for (std::size_t j = 0; j < cube_.tenors().size(); ++j) c = c.bumped_atm_vol(i, j, h);
    return with_cube(std::move(c));
}

MarketState MarketState::bumped_rho(std::size_t i, std::size_t j, double h) const {
    check_finite(h, "bumped_rho");
    check_cell(i, j, "bumped_rho");
    return with_cube(cube_.bumped_rho(i, j, h));
}

MarketState MarketState::bumped_nu(std::size_t i, std::size_t j, double h) const {
    check_finite(h, "bumped_nu");
    check_cell(i, j, "bumped_nu");
    return with_cube(cube_.bumped_nu(i, j, h));
}

MarketState MarketState::bumped_all_rho(double h) const {
    check_finite(h, "bumped_all_rho");
    vol::SabrCube c = cube_;
    for (std::size_t i = 0; i < cube_.expiries().size(); ++i)
        for (std::size_t j = 0; j < cube_.tenors().size(); ++j) c = c.bumped_rho(i, j, h);
    return with_cube(std::move(c));
}

MarketState MarketState::bumped_all_nu(double h) const {
    check_finite(h, "bumped_all_nu");
    vol::SabrCube c = cube_;
    for (std::size_t i = 0; i < cube_.expiries().size(); ++i)
        for (std::size_t j = 0; j < cube_.tenors().size(); ++j) c = c.bumped_nu(i, j, h);
    return with_cube(std::move(c));
}

} // namespace rvx::risk
