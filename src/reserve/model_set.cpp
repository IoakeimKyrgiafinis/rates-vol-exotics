#include "rvx/reserve/model_set.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace rvx::reserve {

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

std::string fmt_g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%g", v);
    return buf;
}

} // namespace

const char* to_string(Family f) noexcept {
    switch (f) {
    case Family::SabrEuropean: return "sabr";
    case Family::Lgm: return "lgm";
    case Family::Cheyette: return "cheyette";
    }
    return "?";
}

const char* to_string(Group g) noexcept {
    switch (g) {
    case Group::Desk: return "desk";
    case Group::KappaBand: return "kappa_band";
    case Group::KappaGrid: return "kappa_grid";
    case Group::Calibration: return "calibration";
    case Group::Factor: return "factor";
    case Group::Floor: return "floor";
    }
    return "?";
}

void McSettings::validate() const {
    if (n_rules < 2) bad("McSettings: n_rules must be >= 2 (the s.e. is a sample s.d. over the rules).");
    if (n_regression == 0) bad("McSettings: n_regression must be > 0.");
    if (n_pricing == 0) bad("McSettings: n_pricing must be > 0.");
    if (pricing_replicates == 0 || n_pricing % pricing_replicates != 0) bad("McSettings: pricing_replicates must be > 0 and divide n_pricing.");
    if (!(steps_per_year > 0.0) || !std::isfinite(steps_per_year)) bad("McSettings: steps_per_year must be finite and > 0.");
    if (n_threads < 0) bad("McSettings: n_threads must be >= 0.");
    if (ab_outer == 0 || ab_inner == 0) bad("McSettings: ab_outer and ab_inner must be > 0.");
    if (!(max_ab_gap > 0.0) || !std::isfinite(max_ab_gap)) bad("McSettings: max_ab_gap must be finite and > 0.");
}

std::string ModelSet::cheyette_name(double rho, double kappa2) { return "cheyette_r" + fmt_g(rho) + "_k" + fmt_g(kappa2); }

ModelSet::ModelSet(ModelSetOptions options) : options_(std::move(options)) {
    const auto& o = options_;
    if (!std::isfinite(o.default_kappa)) bad("ModelSetOptions: default_kappa must be finite.");
    for (double k : o.lgm_kappa_grid)
        if (!std::isfinite(k)) bad("ModelSetOptions: lgm_kappa_grid must be finite.");
    if (o.n_band_points == 1) bad("ModelSetOptions: n_band_points must be 0 (no band variants) or >= 2 (both ends of the band).");
    if (!std::isfinite(o.cheyette_kappa1)) bad("ModelSetOptions: cheyette_kappa1 must be finite.");
    if (!std::isfinite(o.cheyette_c)) bad("ModelSetOptions: cheyette_c must be finite.");
    for (double r : o.cheyette_rho)
        if (!(std::abs(r) < 1.0)) bad("ModelSetOptions: cheyette_rho must lie in (-1, 1).");
    for (double k : o.cheyette_kappa2)
        if (!(k > 0.0) || !std::isfinite(k)) bad("ModelSetOptions: cheyette_kappa2 must be finite and > 0.");
    if (!(std::abs(o.default_rho) < 1.0)) bad("ModelSetOptions: default_rho must lie in (-1, 1).");
    if (!(o.default_kappa2 > 0.0) || !std::isfinite(o.default_kappa2)) bad("ModelSetOptions: default_kappa2 must be finite and > 0.");
    if (!o.cheyette_rho.empty() && !o.cheyette_kappa2.empty()) {
        bool has_r = false, has_k = false;
        for (double r : o.cheyette_rho) has_r = has_r || r == o.default_rho;
        for (double k : o.cheyette_kappa2) has_k = has_k || k == o.default_kappa2;
        if (!has_r || !has_k) bad("ModelSetOptions: the default Cheyette (default_rho, default_kappa2) must belong to the grid cheyette_rho x cheyette_kappa2.");
    }
    if (o.cheyette_rho.empty() != o.cheyette_kappa2.empty()) bad("ModelSetOptions: cheyette_rho and cheyette_kappa2 must both be empty or both non-empty.");
    for (std::size_t i = 0; i < o.cheyette_extra.size(); ++i) {
        const auto& [r, k] = o.cheyette_extra[i];
        if (!(std::abs(r) < 1.0)) bad("ModelSetOptions: cheyette_extra rho must lie in (-1, 1).");
        if (!(k > 0.0) || !std::isfinite(k)) bad("ModelSetOptions: cheyette_extra kappa2 must be finite and > 0.");
        bool dup = false;
        for (double rg : o.cheyette_rho)
            for (double kg : o.cheyette_kappa2) dup = dup || (rg == r && kg == k);
        for (std::size_t j = 0; j < i; ++j) dup = dup || o.cheyette_extra[j] == o.cheyette_extra[i];
        if (dup) bad("ModelSetOptions: a cheyette_extra entry duplicates the grid or another extra variant.");
    }
    o.mc.validate();
    const bool any_alt = o.n_band_points >= 2 || o.lgm_atm || !o.cheyette_rho.empty() || !o.cheyette_extra.empty() || o.cheyette_fixed_skew;
    if (!any_alt) bad("ModelSetOptions: the model set is empty (no kappa band, no Atm variant, no Cheyette variant): there is nothing to compare the desk model with.");
}

std::vector<Variant> ModelSet::cheyette_variants() const {
    std::vector<Variant> out;
    auto base = [&](double rho, double kappa2) {
        Variant v;
        v.family = Family::Cheyette;
        v.group = Group::Factor;
        v.cheyette.kappa1 = options_.cheyette_kappa1;
        v.cheyette.kappa2 = kappa2;
        v.cheyette.rho = rho;
        v.cheyette.c = options_.cheyette_c;
        return v;
    };
    for (double r : options_.cheyette_rho)
        for (double k : options_.cheyette_kappa2) {
            Variant v = base(r, k);
            v.name = cheyette_name(r, k);
            v.cheyette.mode = calib::CheyetteCalibMode::Full;
            v.ab_bound = r == options_.default_rho && k == options_.default_kappa2;
            out.push_back(std::move(v));
        }
    for (const auto& [r, k] : options_.cheyette_extra) {
        Variant v = base(r, k);
        v.name = cheyette_name(r, k);
        v.cheyette.mode = calib::CheyetteCalibMode::Full;
        out.push_back(std::move(v));
    }
    if (options_.cheyette_fixed_skew) {
        Variant v = base(options_.default_rho, options_.default_kappa2);
        v.name = fixed_skew_name();
        v.cheyette.mode = calib::CheyetteCalibMode::FixedSkew;
        v.cheyette.fixed_b = 0.0;
        out.push_back(std::move(v));
    }
    if (options_.cheyette_mc_default_only) {
        const std::string def = default_cheyette_name();
        for (auto& v : out)
            if (v.name != def) v.run_mc = v.in_reserve = false;
    }
    return out;
}

std::string ModelSet::default_cheyette_name() const { return cheyette_name(options_.default_rho, options_.default_kappa2); }

std::vector<Variant> ModelSet::variants(double desk_kappa, const std::optional<std::pair<double, double>>& band) const {
    if (!std::isfinite(desk_kappa)) bad("ModelSet::variants: desk_kappa must be finite.");
    std::vector<Variant> out;
    {
        Variant v;
        v.name = "desk";
        v.family = Family::Lgm;
        v.group = Group::Desk;
        v.kappa = desk_kappa;
        out.push_back(v);
    }
    if (band && options_.n_band_points >= 2) {
        if (!(band->first <= band->second)) bad("ModelSet::variants: the kappa band must satisfy lo <= hi.");
        const std::size_t n = options_.n_band_points;
        for (std::size_t i = 0; i < n; ++i) {
            Variant v;
            v.name = "lgm_band_" + std::to_string(i);
            v.family = Family::Lgm;
            v.group = Group::KappaBand;
            v.kappa = i + 1 == n ? band->second : band->first + (band->second - band->first) * static_cast<double>(i) / static_cast<double>(n - 1);
            out.push_back(v);
        }
    }
    for (double k : options_.lgm_kappa_grid) {
        Variant v;
        v.name = "lgm_grid_" + fmt_g(k);
        v.family = Family::Lgm;
        v.group = Group::KappaGrid;
        v.in_reserve = false;
        v.kappa = k;
        out.push_back(v);
    }
    if (options_.lgm_atm) {
        Variant v;
        v.name = "lgm_atm";
        v.family = Family::Lgm;
        v.group = Group::Calibration;
        v.kappa = desk_kappa;
        v.lgm_mode = calib::LgmCalibMode::Atm;
        out.push_back(v);
    }
    for (auto& v : cheyette_variants()) out.push_back(std::move(v));
    return out;
}

ModelSet ModelSet::cheyette_default_only() const {
    ModelSetOptions o = options_;
    if (!o.cheyette_rho.empty()) {
        o.cheyette_rho = {o.default_rho};
        o.cheyette_kappa2 = {o.default_kappa2};
    }
    o.cheyette_extra.clear();
    o.cheyette_fixed_skew = false;
    return ModelSet(std::move(o));
}

ModelSet ModelSet::mc_default_only() const {
    ModelSetOptions o = options_;
    o.cheyette_mc_default_only = true;
    return ModelSet(std::move(o));
}

ModelSet ModelSet::without_cheyette() const {
    ModelSetOptions o = options_;
    o.cheyette_rho.clear();
    o.cheyette_kappa2.clear();
    o.cheyette_extra.clear();
    o.cheyette_fixed_skew = false;
    return ModelSet(std::move(o));
}

} // namespace rvx::reserve
