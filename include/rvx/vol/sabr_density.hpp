#pragma once
#include "rvx/vol/sabr.hpp"

#include <vector>

namespace rvx::vol {

// Butterfly-arbitrage diagnostic of a SABR smile: the risk-neutral density implied by the expansion,
// p(K) = d2C/dK2 of the undiscounted call price C(K) = Bachelier(F, K, sigma_N(K), T) (annuity 1), must be >= 0.
// The Hagan expansion is not arbitrage-free: at long expiry and high nu the wings dip below zero. This only
// diagnoses the problem (no Obloj / PDE-SABR fix).
struct DensityCheck {
    // Interior nodes of the uniform grid K_lo + i h, h = (K_hi - K_lo)/(n - 1), i = 1 .. n - 2, where the central
    // second difference p_i = (C_{i-1} - 2 C_i + C_{i+1}) / h^2 is defined.
    std::vector<double> strikes;
    std::vector<double> density;
    double min_density{};         // min p_i
    double min_density_strike{};  // strike of the minimum
    double max_density{};         // max p_i (the peak)
    double tolerance{};           // p_i < -tolerance counts as negative
    std::vector<double> negative_strikes; // strikes with p_i < -tolerance
    int n_negative{};
    // Riemann sum h * sum p_i over the interior nodes, i.e. the probability mass the density puts on
    // [K_lo + h/2, K_hi - h/2] ...
    double integral{};
    // ... and the same mass computed independently from the slope of the price, G(K) = -dC/dK
    // = Phi(d) - sqrt(T) phi(d) dsigma/dK (dsigma/dK by a central difference of the formula):
    // G(K_lo + h/2) - G(K_hi - h/2). integral and expected_mass agree to O(h^2).
    double expected_mass{};
};

// n >= 5 grid points on [K_lo, K_hi], K_lo < K_hi. For beta > 0 the grid must satisfy K_lo + shift > 0.
// tolerance (absolute, in density units 1/rate) defaults to 1e-6, about 1e-7 of a typical peak (1 / (sqrt(2 pi) sigma sqrt(T))),
// far above the rounding noise of the second difference (~ eps C / h^2 ~ 1e-9 or less on the grids used).
// Throws std::invalid_argument on invalid params, K_lo >= K_hi, n < 5, T <= 0 or when the SABR vol is not positive at a grid node.
[[nodiscard]] DensityCheck density_check(double F, double T, const SabrParams& params, double K_lo, double K_hi, int n,
                                         double tolerance = 1e-6);

} // namespace rvx::vol
