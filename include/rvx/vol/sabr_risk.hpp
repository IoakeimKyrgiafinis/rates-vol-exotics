#pragma once
#include "rvx/vol/sabr.hpp"

namespace rvx::vol {

// Sensitivities of one SABR-priced European option (F, K, T, annuity, params, payer / receiver).
// Prices and price sensitivities are in the price units of the input annuity (annuity = 1 gives the
// undiscounted, per-unit-annuity value); vol derivatives are in absolute vol units per unit of the bump.
struct SabrRisk {
    double normal_vol{};           // sigma_N(F, K, T, params)
    double price{};                // annuity * Bachelier(F, K, sigma_N, T)
    // d sigma_N / d(alpha, rho, nu, F): central differences on sabr_normal_vol (see sabr_risk() for the steps).
    double dvol_dalpha{};
    double dvol_drho{};
    double dvol_dnu{};
    double dvol_dF{};
    double normal_vega{};          // dV / d sigma_N = annuity sqrt(T) phi(d), d = (F - K) / (sigma_N sqrt(T))
    double bachelier_delta{};      // dV / dF at fixed sigma_N: annuity Phi(d) (payer) or annuity (Phi(d) - 1) (receiver)
    double vega_alpha{};           // dV / d alpha     = normal_vega * dvol_dalpha
    double rho_risk{};             // dV / d rho       = normal_vega * dvol_drho
    double volvol_risk{};          // dV / d nu        = normal_vega * dvol_dnu
    double delta_sticky_params{};  // Hagan delta: dV / dF holding alpha, rho, nu = bachelier_delta + normal_vega * dvol_dF
    // Bartlett (2006) delta: alpha co-moves with F along the SABR backbone, d alpha = (rho nu / f^beta) dF,
    // f = F + shift:  delta_sticky_params + normal_vega * dvol_dalpha * rho nu / f^beta.
    double delta_bartlett{};
};

// Vol derivatives by central differences on sabr_normal_vol with these steps (truncation error O(h^2),
// rounding error O(eps sigma / h); both are far below 1e-8 relative for the steps below):
//   alpha: h = 1e-4 alpha;  rho: h = min(1e-4, (1 - |rho|) / 2);
//   nu:    h = 1e-4 nu (a forward difference with h = 1e-6 when nu < 2e-6, where nu - h would leave nu >= 0);
//   F:     h = 1e-4 max(|F + shift|, 1e-2), at most (F + shift) / 2 when beta > 0 so that f - h stays positive.
// Throws std::invalid_argument on invalid inputs (as sabr_price) or a non-positive SABR vol.
[[nodiscard]] SabrRisk sabr_risk(double F, double K, double T, double annuity, const SabrParams& p, bool is_payer);

} // namespace rvx::vol
