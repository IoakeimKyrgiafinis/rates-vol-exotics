#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvx::vol {

SwapForwardAnnuity swap_forward_annuity(const curve::DiscountCurve& curve, double expiry, double tenor, int fixed_freq) {
    if (!std::isfinite(expiry) || !(expiry >= 0.0)) throw std::invalid_argument("swap_forward_annuity: expiry must be finite and >= 0.");
    if (!std::isfinite(tenor) || !(tenor > 0.0)) throw std::invalid_argument("swap_forward_annuity: tenor must be finite and > 0.");
    if (fixed_freq < 1) throw std::invalid_argument("swap_forward_annuity: fixed_freq must be >= 1.");
    const double period = 1.0 / fixed_freq, end = expiry + tenor;
    double annuity = 0.0, prev = expiry;
    for (int k = 1;; ++k) {
        double t = expiry + k * period;
        if (t >= end - 1e-9) t = end;
        annuity += (t - prev) * curve.df(t);
        prev = t;
        if (t == end) break;
    }
    return {(curve.df(expiry) - curve.df(end)) / annuity, annuity};
}

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("SabrCube: " + what); }

std::vector<double> sorted_unique(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// Lower node index, upper node index and the weight of the upper node, flat outside the axis.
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

} // namespace

SabrCube::SabrCube(curve::DiscountCurve curve, std::vector<SabrCubeCell> cells, int fixed_freq)
    : curve_(std::move(curve)), fixed_freq_(fixed_freq) {
    if (curve_.empty()) bad("curve is empty.");
    if (fixed_freq_ < 1) bad("fixed_freq must be >= 1.");
    if (cells.empty()) bad("no cells.");
    std::vector<double> es, ts;
    for (const auto& c : cells) {
        if (!std::isfinite(c.expiry) || !(c.expiry > 0.0)) bad("every cell needs expiry > 0.");
        if (!std::isfinite(c.tenor) || !(c.tenor > 0.0)) bad("every cell needs tenor > 0.");
        if (!std::isfinite(c.forward)) bad("every cell needs a finite forward.");
        c.params.validate();
        es.push_back(c.expiry);
        ts.push_back(c.tenor);
    }
    expiries_ = sorted_unique(std::move(es));
    tenors_ = sorted_unique(std::move(ts));
    const std::size_t ne = expiries_.size(), nt = tenors_.size();
    if (cells.size() != ne * nt) {
        // find a missing pair for the message
        for (double e : expiries_)
            for (double t : tenors_) {
                const auto n = std::count_if(cells.begin(), cells.end(), [&](const SabrCubeCell& c) { return c.expiry == e && c.tenor == t; });
                if (n == 0) bad("missing cell for expiry " + std::to_string(e) + " x tenor " + std::to_string(t) + " (the grid must be complete).");
                if (n > 1) bad("duplicate cell for expiry " + std::to_string(e) + " x tenor " + std::to_string(t) + ".");
            }
        bad("cells do not form a complete expiry x tenor grid.");
    }
    cells_.assign(ne * nt, SabrCubeCell{});
    std::vector<bool> seen(ne * nt, false);
    for (auto& c : cells) {
        const auto i = static_cast<std::size_t>(std::lower_bound(expiries_.begin(), expiries_.end(), c.expiry) - expiries_.begin());
        const auto j = static_cast<std::size_t>(std::lower_bound(tenors_.begin(), tenors_.end(), c.tenor) - tenors_.begin());
        if (seen[i * nt + j]) bad("duplicate cell for expiry " + std::to_string(c.expiry) + " x tenor " + std::to_string(c.tenor) + ".");
        seen[i * nt + j] = true;
        cells_[i * nt + j] = c;
    }
    beta_ = cells_.front().params.beta;
    shift_ = cells_.front().params.shift;
    for (const auto& c : cells_)
        if (c.params.beta != beta_ || c.params.shift != shift_) bad("all cells must share beta and shift.");
    for (const auto& c : cells_) {
        atm_.push_back(sabr_normal_vol(c.forward, c.forward, c.expiry, c.params));
        rho_.push_back(c.params.rho);
        nu_.push_back(c.params.nu);
        if (!(atm_.back() > 0.0)) bad("a cell has a non-positive ATM vol.");
    }
}

SabrCube::Weights SabrCube::locate(double expiry, double tenor) const {
    if (!std::isfinite(expiry) || !(expiry > 0.0)) throw std::invalid_argument("SabrCube: expiry must be finite and > 0.");
    if (!std::isfinite(tenor) || !(tenor > 0.0)) throw std::invalid_argument("SabrCube: tenor must be finite and > 0.");
    Weights w{};
    locate_axis(expiries_, expiry, w.i0, w.i1, w.wi);
    locate_axis(tenors_, tenor, w.j0, w.j1, w.wj);
    return w;
}

double SabrCube::blend(const Weights& w, const std::vector<double>& v) const {
    const std::size_t nt = tenors_.size();
    const double a = (1.0 - w.wj) * v[w.i0 * nt + w.j0] + w.wj * v[w.i0 * nt + w.j1];
    const double b = (1.0 - w.wj) * v[w.i1 * nt + w.j0] + w.wj * v[w.i1 * nt + w.j1];
    return (1.0 - w.wi) * a + w.wi * b;
}

SabrParams SabrCube::params_at(double expiry, double tenor, double fwd) const {
    const Weights w = locate(expiry, tenor);
    const double rho = blend(w, rho_), nu = blend(w, nu_), atm = blend(w, atm_);
    return {sabr_atm_alpha(fwd, expiry, atm, beta_, rho, nu, shift_), beta_, rho, nu, shift_};
}

SabrParams SabrCube::params(double expiry, double tenor) const { return params_at(expiry, tenor, forward(expiry, tenor)); }

double SabrCube::normal_vol(double expiry, double tenor, double strike) const {
    const double fwd = forward(expiry, tenor);
    return sabr_normal_vol(fwd, strike, expiry, params_at(expiry, tenor, fwd));
}

double SabrCube::atm_vol(double expiry, double tenor) const { return blend(locate(expiry, tenor), atm_); }

double SabrCube::forward(double expiry, double tenor) const {
    return swap_forward_annuity(curve_, expiry, tenor, fixed_freq_).forward;
}

double SabrCube::annuity(double expiry, double tenor) const {
    return swap_forward_annuity(curve_, expiry, tenor, fixed_freq_).annuity;
}

const SabrCubeCell& SabrCube::cell(std::size_t i, std::size_t j) const {
    if (i >= expiries_.size() || j >= tenors_.size()) throw std::invalid_argument("SabrCube::cell: index out of range.");
    return cells_[i * tenors_.size() + j];
}

double SabrCube::cell_atm_vol(std::size_t i, std::size_t j) const {
    if (i >= expiries_.size() || j >= tenors_.size()) throw std::invalid_argument("SabrCube::cell_atm_vol: index out of range.");
    return atm_[i * tenors_.size() + j];
}

SabrCube SabrCube::with_cell(std::size_t i, std::size_t j, const SabrParams& p) const {
    SabrCube out = *this;
    const std::size_t k = i * tenors_.size() + j;
    out.cells_[k].params = p;
    out.atm_[k] = sabr_normal_vol(out.cells_[k].forward, out.cells_[k].forward, out.cells_[k].expiry, p);
    out.rho_[k] = p.rho;
    out.nu_[k] = p.nu;
    return out;
}

SabrCube SabrCube::bumped_atm_vol(std::size_t i, std::size_t j, double h) const {
    const auto& c = cell(i, j);
    const double target = cell_atm_vol(i, j) + h;
    if (!(target > 0.0) || !std::isfinite(target)) throw std::invalid_argument("SabrCube::bumped_atm_vol: the bumped ATM vol must be > 0.");
    SabrParams p = c.params;
    p.alpha = sabr_atm_alpha(c.forward, c.expiry, target, p.beta, p.rho, p.nu, p.shift);
    return with_cell(i, j, p);
}

SabrCube SabrCube::bumped_rho(std::size_t i, std::size_t j, double h) const {
    const auto& c = cell(i, j);
    SabrParams p = c.params;
    p.rho += h;
    if (!(std::abs(p.rho) < 1.0)) throw std::invalid_argument("SabrCube::bumped_rho: the bumped |rho| must stay below 1.");
    p.alpha = sabr_atm_alpha(c.forward, c.expiry, cell_atm_vol(i, j), p.beta, p.rho, p.nu, p.shift);
    return with_cell(i, j, p);
}

SabrCube SabrCube::bumped_nu(std::size_t i, std::size_t j, double h) const {
    const auto& c = cell(i, j);
    SabrParams p = c.params;
    p.nu += h;
    if (!(p.nu >= 0.0) || !std::isfinite(p.nu)) throw std::invalid_argument("SabrCube::bumped_nu: the bumped nu must be >= 0.");
    p.alpha = sabr_atm_alpha(c.forward, c.expiry, cell_atm_vol(i, j), p.beta, p.rho, p.nu, p.shift);
    return with_cell(i, j, p);
}

} // namespace rvx::vol
