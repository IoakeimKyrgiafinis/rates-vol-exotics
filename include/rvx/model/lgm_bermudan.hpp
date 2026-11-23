#pragma once
#include "rvx/model/lgm.hpp"
#include "rvx/trade/swaption.hpp"

#include <cstddef>
#include <limits>
#include <vector>

namespace rvx::model {

// Deterministic Bermudan swaption pricer in the 1-factor LGM model: backward induction on a uniform grid of the state x
// with deflated values (the benchmark for the Phase 4 Longstaff-Schwartz engine).
//
// Grid: x_j = -L + j h, j = 0..n_x-1, L = n_sd sqrt(zeta(t_m)) (t_m the last exercise). With exercise dates t_1 < ... < t_m
// and G_k(x) = notional * (+-) sum_i S_i exp(-H_i x - H_i^2 zeta(t_k) / 2) the deflated exercise value (the payer / receiver
// underlying of the swap entered at t_k, see LgmSwaptionPricer), the deflated value function is V_m = max(G_m, 0),
// V_k = max(G_k, C_k) with the continuation C_k(x) = E[V_{k+1}(x + sqrt(dz) Z)], dz = zeta(t_{k+1}) - zeta(t_k), and the price is
// V_0 = E[V_1(x(t_1))] with x(t_1) ~ N(0, zeta(t_1)) (N(0, 0) = 1, so the deflated value at time 0 is the value).
//
// Numerics:
//  * G_k and C_k are interpolated SEPARATELY with natural cubic splines on the grid and V_{k+1}(y) = max(S_G(y), S_C(y)) is
//    evaluated at the quadrature points, so the kink of the max sits where the two smooth interpolants cross (O(h^4)) instead of
//    being smeared over a grid cell (a spline through max(G, C) itself converges only like h^2 near the boundary).
//  * C_k(x_j) is a Gaussian quadrature of V_{k+1} at x_j + sqrt(dz) z, see LgmQuadrature below (dz = 0 copies V).
//  * The last convolution (from x(0) = 0) integrates max(S_G, S_C) * Gaussian exactly piece by piece: every grid cell is cut at
//    the crossing of the two splines and each piece is integrated with 8-point Gauss-Legendre.
//  * Outside [-L, L]: on the in-the-money side (right for a payer, left for a receiver) V is extrapolated linearly from its end
//    value and end slope (floored at 0); on the other side it is 0. The mass beyond L is below 2 Phi(-n_sd) (2.6e-12 at 7 sd).
//  * Known limitation: a step with dzeta = 0 (a Floored calibration cell, or a flat zeta segment) copies V_{k+1} as the continuation, so C_k then
//    carries a kink that the single spline of C_k smears and the crossing bookkeeping no longer sees; accuracy drops from ~1e-9 to ~1e-6 .. 1e-4
//    relative on those trades (tracking the upper envelope of several splines would restore it).
// Zero volatility (zeta(t_m) = 0) is handled without a grid: the price is the max over exercise dates of the deterministic
// swap values (floored at 0).
//
// Quadrature of the continuation. KinkSplit (default): composite 8-point Gauss-Legendre panels against the normal density on [-8.5, 8.5] (n_quad / 8 panels, 6 by default),
// with the panel that contains the exercise boundary (the crossing of S_G and S_C) replaced by sub-panels cut at it, so every panel integrates a
// smooth function: spectral convergence in n_quad. GaussHermite: plain n_quad-point Gauss-Hermite on the kinked max; the kink limits it to
// O(1 / n_quad) (about 1e-6 of the price at n_quad = 48 for a 10nc1), kept as the textbook alternative and for the convergence test.
enum class LgmQuadrature { KinkSplit, GaussHermite };

struct LgmGridOptions {
    double n_sd{7.0};
    int n_x{401};
    int n_quad{48};
    LgmQuadrature quadrature{LgmQuadrature::KinkSplit};
};

enum class LgmBoundaryStatus {
    Found,           // x* with G = C located on the grid
    AlwaysExercise,  // exercise is optimal everywhere on the grid (also: zero vol, exercise now beats waiting)
    NeverExercise    // continuing is better even at the in-the-money edge of the grid (also: zero vol, never optimal)
};
[[nodiscard]] const char* to_string(LgmBoundaryStatus s) noexcept;

// Exercise boundary at one exercise date: payer exercises for x > x_star, receiver for x < x_star. swap_rate is the co-terminal
// swap rate (P(t_k, t_k) - P(t_k, T_n)) / sum_i tau_i P(t_k, T_i) at (t_k, x_star); NaN unless status == Found.
struct LgmExerciseBoundary {
    double time{};
    LgmBoundaryStatus status{LgmBoundaryStatus::NeverExercise};
    double x_star{std::numeric_limits<double>::quiet_NaN()};
    double swap_rate{std::numeric_limits<double>::quiet_NaN()};
};

struct LgmBermudanResult {
    double price{};                       // includes notional
    std::vector<double> european;         // closed-form price of every co-terminal European (notional included)
    double max_european{};
    std::size_t argmax_european{};        // index of the most valuable co-terminal
    double switch_premium{};              // price - max_european
    std::vector<LgmExerciseBoundary> boundary; // one per exercise date
    double grid_half_width{};             // L (0 for zero vol)
};

// Throws std::invalid_argument naming the input: invalid swaption, strike < 0, n_x < 3, n_gh < 1, n_sd not finite or <= 0.
[[nodiscard]] LgmBermudanResult lgm_bermudan_price(const LgmModel& model, const trade::BermudanSwaption& bermudan,
                                                   const LgmGridOptions& options = {});

} // namespace rvx::model
