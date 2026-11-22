#include "rvx/vol/sabr_risk.hpp"

#include "rvx/math/normal.hpp"
#include "rvx/model/bachelier.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rvx::vol {

SabrRisk sabr_risk(double F, double K, double T, double annuity, const SabrParams& p, bool is_payer) {
    if (!std::isfinite(annuity) || !(annuity > 0.0)) throw std::invalid_argument("sabr_risk: annuity must be finite and > 0.");
    if (!(T > 0.0)) throw std::invalid_argument("sabr_risk: T must be > 0.");
    SabrRisk r;
    r.normal_vol = sabr_normal_vol(F, K, T, p);
    if (!(r.normal_vol > 0.0)) throw std::invalid_argument("sabr_risk: the SABR normal vol is not positive for these parameters.");
    r.price = model::bachelier_price(F, K, T, r.normal_vol, annuity, is_payer);

    const double f = F + p.shift;
    auto vol = [&](const SabrParams& q, double Fq) { return sabr_normal_vol(Fq, K, T, q); };

    {
        const double h = 1e-4 * p.alpha;
        SabrParams up = p, dn = p;
        up.alpha += h;
        dn.alpha -= h;
        r.dvol_dalpha = (vol(up, F) - vol(dn, F)) / (2.0 * h);
    }
    {
        const double h = std::min(1e-4, 0.5 * (1.0 - std::abs(p.rho)));
        SabrParams up = p, dn = p;
        up.rho += h;
        dn.rho -= h;
        r.dvol_drho = (vol(up, F) - vol(dn, F)) / (2.0 * h);
    }
    {
        SabrParams up = p;
        if (p.nu < 2e-6) {
            const double h = 1e-6;
            up.nu += h;
            r.dvol_dnu = (vol(up, F) - r.normal_vol) / h;
        } else {
            const double h = 1e-4 * p.nu;
            SabrParams dn = p;
            up.nu += h;
            dn.nu -= h;
            r.dvol_dnu = (vol(up, F) - vol(dn, F)) / (2.0 * h);
        }
    }
    {
        double h = 1e-4 * std::max(std::abs(f), 1e-2);
        if (p.beta > 0.0) h = std::min(h, 0.5 * f);
        r.dvol_dF = (vol(p, F + h) - vol(p, F - h)) / (2.0 * h);
    }

    const double s = r.normal_vol * std::sqrt(T);
    const double d = (F - K) / s;
    r.normal_vega = annuity * std::sqrt(T) * math::norm_pdf(d);
    r.bachelier_delta = annuity * (is_payer ? math::norm_cdf(d) : math::norm_cdf(d) - 1.0);
    r.vega_alpha = r.normal_vega * r.dvol_dalpha;
    r.rho_risk = r.normal_vega * r.dvol_drho;
    r.volvol_risk = r.normal_vega * r.dvol_dnu;
    r.delta_sticky_params = r.bachelier_delta + r.normal_vega * r.dvol_dF;
    const double backbone = p.beta == 0.0 ? 1.0 : std::pow(f, p.beta);
    r.delta_bartlett = r.delta_sticky_params + r.normal_vega * r.dvol_dalpha * (p.rho * p.nu / backbone);
    return r;
}

} // namespace rvx::vol
