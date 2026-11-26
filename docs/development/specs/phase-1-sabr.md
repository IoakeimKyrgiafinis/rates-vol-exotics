# Phase 1: SABR smile model, calibration loop and SABR cube

Read `docs/development/PLAN.md` (conventions) and the Phase 0 core first: `rvx/math/optimize.hpp`
(`levenberg_marquardt`, `nelder_mead`), `rvx/math/normal.hpp`, `rvx/model/bachelier.hpp`,
`rvx/curve/discount_curve.hpp`, `rvx/market/market_data.hpp`.

## Goal
A SABR engine that turns a swaption smile (expiry x tenor x strike, normal vols) into calibrated
(alpha, beta, rho, nu) per cell, a cube that returns a normal vol at any (expiry, tenor, strike),
and the parameter sensitivities that Phase 5 bucketing and Phase 6 reserves build on.

## 1. SABR formulas: `rvx/vol/sabr.hpp`
Dynamics (shifted SABR, shift s >= 0): dF = alpha_t (F + s)^beta dW, d alpha_t = nu alpha_t dZ,
dW dZ = rho dt, alpha_0 = alpha.

- `struct SabrParams { double alpha, beta, rho, nu; double shift{0.0}; }` with `validate()`:
  alpha > 0, 0 <= beta <= 1, |rho| < 1, nu >= 0, shift >= 0, all finite.
- `double sabr_normal_vol(double F, double K, double T, const SabrParams&)`: Hagan et al. (2002,
  "Managing smile risk", appendix B) normal-vol expansion. With f = F + s, k = K + s,
  f_av = sqrt(f k):

  sigma_N = alpha * (1 - beta) (f - k) / (f^(1-beta) - k^(1-beta)) * zeta / xhat(zeta)
            * [1 + ( -beta (2 - beta) alpha^2 / (24 f_av^(2-2 beta))
                     + rho alpha nu beta / (4 f_av^(1-beta))
                     + (2 - 3 rho^2) nu^2 / 24 ) T]

  zeta = nu (f - k) / (alpha f_av^beta),
  xhat(zeta) = ln( (sqrt(1 - 2 rho zeta + zeta^2) + zeta - rho) / (1 - rho) ).

  Required limits, each evaluated by a series / alternative form, not by dividing near-zeros:
  (a) k -> f: (1-beta)(f-k)/(f^(1-beta)-k^(1-beta)) -> f^beta; (b) beta -> 1: that factor ->
  (f-k)/ln(f/k); (c) zeta -> 0: zeta/xhat -> 1 - rho zeta/2 + ... (use a series for |zeta| < 1e-5);
  (d) nu = 0: zeta/xhat = 1; (e) the log argument of xhat for rho close to +1 and zeta < 0
  loses precision: use the equivalent form
  xhat = ln( (1 + rho) / (sqrt(1 - 2 rho zeta + zeta^2) - zeta + rho) ), which follows from
  (sqrt(D) + zeta - rho)(sqrt(D) - zeta + rho) = 1 - rho^2 with D = 1 - 2 rho zeta + zeta^2. Use
  whichever form avoids the cancellation (the first when zeta - rho >= 0, the second otherwise) and
  test both branches.
  For beta = 0 no positivity is needed (negative F and K allowed); for beta > 0 require f > 0 and
  k > 0, else throw `std::invalid_argument`.
- `double sabr_lognormal_vol(...)`: Hagan's Black-vol formula (for reporting / comparison only),
  same limit handling. beta = 1, nu -> 0 must give alpha.
- `double sabr_atm_alpha(double F, double T, double sigma_atm, double beta, double rho, double nu, double shift)`:
  the alpha that reproduces sigma_atm at K = F exactly. At K = F the formula is
  sigma_atm = alpha f^beta [1 + (c2 alpha^2 + c1 alpha + c0) T], a cubic in alpha; return the
  smallest positive real root (closed-form cubic or a safeguarded Newton from sigma_atm / f^beta
  bracketed on the monotone branch; document which). Throw if none exists.
- Price helpers: `sabr_price(F, K, T, annuity, params, is_payer)` = annuity * Bachelier(F, K,
  sigma_N, T) using `rvx::model` Bachelier.

## 2. Sensitivities: `rvx/vol/sabr_risk.hpp`
For a single option (F, K, T, annuity, params, payer/receiver):
- `dvol_dalpha, dvol_drho, dvol_dnu, dvol_dF` of sigma_N (central differences on the formula with
  relative steps; document the steps and check them against a Richardson / analytic value in a test).
- Price sensitivities: `vega_alpha = dV/dalpha`, `rho_risk = dV/drho`, `volvol_risk = dV/dnu`,
  `delta_sticky_params` (dV/dF holding alpha, rho, nu: Hagan delta) and **Bartlett delta**:
  dV/dF + dV/dsigma * (dsigma/dalpha) * (rho nu / f^beta), the delta when alpha co-moves with F along
  the SABR backbone (Bartlett 2006). Bachelier normal vega dV/dsigma_N is also returned.
- Return a struct; all values per unit annuity-scaled notional (i.e. in price units of the input).

## 3. Calibration loop: `rvx/calib/sabr_calibrator.hpp`
Input `SmileQuotes { double expiry, tenor, forward; std::vector<double> strikes, normal_vols; std::vector<double> weights; }`
(vols in absolute units; weights optional, default 1).

- beta is fixed by the caller (`SabrCalibrationOptions::beta`, default **0**, the normal-SABR desk
  convention; any value in [0, 1] allowed), shift fixed (default 0).
- Two modes (`AlphaMode`):
  - `Free`: LM over (alpha, rho, nu).
  - `AtmExact` (default): LM over (rho, nu) only; alpha = `sabr_atm_alpha` from the ATM vol, so the
    ATM quote is matched exactly. The ATM vol is the quote at K = F if present (within 1e-10),
    otherwise linear interpolation of vol in strike between the two neighbouring quotes; throw if
    F is outside the quoted strikes.
- Parameters live in a box through smooth maps (same idea as the `ParamBounds` of the companion counterparty-credit-risk project):
  `SabrBounds { alpha_min 1e-8, alpha_max 10, nu_min 1e-4, nu_max 5, rho_max 0.999 }`;
  rho = rho_max tanh(theta), positive parameters via the log-logistic map. LM cannot leave the box.
- Residuals: sqrt(w_i) * (sigma_model(K_i) - sigma_mkt(K_i)) in **bp** (scale so LM tolerances are
  meaningful). Use `rvx::math::levenberg_marquardt` (this is the "LM calibration loop in C++").
- Starting points: at least 3 (rho in {-0.3, 0, 0.3}, nu from a curvature estimate or {0.2, 0.5}),
  plus caller-provided starts; the lowest cost wins.
- Result: params, rmse_bp, max_abs_err_bp, per-strike model vols and errors, status
  (`Converged` / `Stalled` / `MaxIter`, the LM gradient test like the companion project), `at_bound` list,
  iterations, number of starts tried.
- Input checks: >= 3 strikes for `AtmExact`, >= 4 for `Free` (number of quotes >= free params + 1),
  strictly increasing strikes, vols > 0 and finite, T > 0, for beta > 0 all K + s > 0 and F + s > 0.
- Budget: 24 smiles x 9 strikes calibrate in < 50 ms total in Release (report the time in
  `rvx_bench`).

## 4. SABR cube: `rvx/vol/sabr_cube.hpp`
- Built from a list of calibrated cells (expiry, tenor, SabrParams, forward, status) on a full
  rectangular expiry x tenor grid (throw on a missing cell: the fixture is complete; Phase 7 handles
  gaps).
- `normal_vol(T, tenor, K)`: forward S(T, tenor) from the curve (annual fixed leg, PLAN conventions),
  parameters interpolated **bilinearly in (expiry, tenor)** for alpha (interpolate alpha in the
  form of the ATM normal vol, i.e. interpolate sigma_ATM and re-solve alpha with `sabr_atm_alpha`, so
  ATM vols interpolate linearly), rho, nu; flat extrapolation outside the grid; then the SABR formula.
  Document this choice in the header.
- `forward(T, tenor)` and `annuity(T, tenor)` helpers from the curve, plus `cell(i, j)` access.
- `bumped(...)` helpers that return a new cube: (a) one cell's ATM vol +h (alpha re-solved, rho / nu
  kept) and (b) one cell's rho or nu +h (alpha re-solved so the ATM vol is kept). Phase 5 vega
  bucketing and SABR risk use these.

## 5. Arbitrage / density diagnostic: `rvx/vol/sabr_density.hpp`
- `density_check(F, T, params, K_lo, K_hi, n)`: on a uniform strike grid compute undiscounted call
  prices C(K) = Bachelier(F, K, sigma_N(K), T) and the density p(K) = d2C/dK2 by central second
  differences; report min density, the strikes where p < -tol (negative density = butterfly
  arbitrage), and the integral of p over the grid (should be close to the mass inside the grid).
- This diagnoses the known breakdown of the Hagan expansion at long expiry / high nu; it does not
  fix it (no Obloj, no PDE-SABR: out of scope).

## 6. MC validation of the expansion (test-only helper in `tests/`)
For beta = 0 (no shift needed) use the conditional representation: simulate alpha_t exactly
(alpha_t = alpha exp(nu W_t - nu^2 t / 2)) on a fine grid, accumulate I = int alpha_t^2 dt (trapezoid)
and alpha_T; then F_T | path is normal with mean F + (rho / nu)(alpha_T - alpha) and variance
(1 - rho^2) I, so the call price is a conditional Bachelier price averaged over paths (low variance).
Implied normal vol from the MC price, compared with `sabr_normal_vol`.

## 7. Market fixture and loaders
- `market/sample_swaption_smiles.csv`: columns `expiry_years,tenor_years,strike_offset_bp,normal_vol_bp`,
  expiries {0.5, 1, 2, 5, 10, 20} x tenors {1, 2, 5, 10} x offsets {-200, -100, -50, -25, 0, 25, 50,
  100, 200}. Generated by `python/make_smile_fixture.py` (stdlib only) from a smooth, documented
  SABR parameter surface (beta = 0; ATM vols 80-120 bp; rho from -0.1 at short expiry to -0.4
  at long; nu from 0.6 to 0.25) **plus** a deterministic perturbation (e.g. 0.3 bp x sin of the
  offset index) so the fit is not exact. The script header and the CSV `#` header say exactly how.
  Forwards come from the curve, not the CSV.
- Loader `load_swaption_smiles_csv` in `rvx::market` (same style as `load_swaption_vols_csv`).
- `market/sample_par_curve.csv` (from Phase 0) is the curve.

## 8. Demo, bench, bindings
- `rvx_sabr_demo`: bootstrap curve, load smiles, calibrate every cell (`AtmExact`, beta = 0), build the
  cube, write `results/sabr_fit.csv` (expiry, tenor, forward, alpha, rho, nu, rmse_bp, max_err_bp,
  status, at_bound) and `results/sabr_smiles.csv` (market vs model vol per strike), plus the density
  check per cell (min density, n negative). Paths come from compile definitions
  `RVX_MARKET_DIR` / `RVX_RESULTS_DIR` like the companion project.
- `rvx_bench`: calibration time of the 24-cell cube and single-formula evaluation time (ns).
- Bindings: `sabr_normal_vol`, `sabr_atm_alpha`, `calibrate_smile` (dict in / dict out).
- `python/plot_smiles.py`: one SVG per tenor with market dots and model lines across expiries
  (stdlib only).

## Acceptance tests
1. Limits: beta = 0, nu -> 0 gives sigma_N = alpha (to 1e-12 relative at nu = 1e-8); beta = 1,
   nu -> 0 lognormal vol = alpha; K = F continuity: |sigma(F(1 +- 1e-9)) - sigma(F)| tiny and the
   ATM branch equals the general branch's limit to 1e-10 relative; beta -> 1 (beta = 1 - 1e-9)
   continuity; zeta series vs closed form agree at the switch point; rho = +-0.999 with zeta
   of both signs is finite and continuous.
2. Hagan normal vs lognormal formulas agree when converted (Bachelier price of sigma_N vs Black
   price of sigma_LN) to the expansion's order (state and justify the tolerance) for beta = 0.5.
3. `sabr_atm_alpha` round trip: sigma_N(F, F, T, alpha*) = sigma_atm to 1e-12 relative over a grid of
   (beta, rho, nu, T), including beta = 0 (linear) and beta = 1.
4. MC validation (section 6): beta = 0, T = 1, alpha = 0.01, rho = -0.3, nu = 0.4, strikes F +-
   {0, 50, 100, 200} bp: Hagan vs MC implied vol within max(4 s.e., expansion error bound you
   justify) and the observed gap < 0.5 bp; at T = 10, nu = 0.5 the gap is reported (expected larger)
   and must be at least as large as at T = 1 (shows the expansion error grows with nu^2 T).
5. Calibration recovers parameters from noise-free synthetic smiles (generated by the formula in the
   test) to 1e-6 (rho, nu) and 1e-8 relative (alpha) in both modes, from all starts; on the
   perturbed fixture every cell `Converged`, RMSE < 0.5 bp, ATM error < 1e-8 bp in `AtmExact`.
6. Box: a smile that wants |rho| -> 1 or nu -> 0 (e.g. a perfectly linear smile) ends at the bound
   with `at_bound` set and an honest status, no NaN.
7. Sensitivities: FD derivatives vs a Richardson-extrapolated reference to 1e-6 relative; Bartlett
   delta equals the numerically computed dV/dF when alpha is bumped together with F by
   d alpha = (rho nu / f^beta) dF (check the identity numerically).
8. Cube: at grid nodes the cube reproduces each cell's calibrated vols exactly; between nodes ATM vol
   is the bilinear interpolation of the node ATM vols; `bumped` ATM keeps rho / nu and moves only
   that cell's ATM vol by h; `bumped` rho / nu keeps the ATM vol.
9. Density: a long-expiry, high-nu set (beta = 0, T = 20, alpha = 0.01, rho = -0.5, nu = 0.8 or
   whatever you show is negative, documented) is flagged with negative density; a benign set
   (T = 1, nu = 0.3) is not; the density of beta = 0, nu -> 0 matches the normal pdf to 1e-6.
10. Input validation throws `std::invalid_argument` naming the input (bad params, non-increasing
    strikes, too few quotes, F outside strikes for `AtmExact`, beta > 0 with non-positive k).
11. Budget (bench): 24-cell calibration < 50 ms.

## Out of scope
Arbitrage-free SABR (PDE / Obloj / Antonov), stochastic-beta, time-dependent SABR, real data
(Phase 7), cube gap filling.
