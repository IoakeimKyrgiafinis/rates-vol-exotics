# Results and per-phase write-up

This is the full technical write-up of `rvx`, one section per development phase: what the phase builds,
the commands that reproduce it, the headline numbers, and the notes and limits. The short version
(highlights, charts, build and run instructions) is in the [top-level README](../README.md); the way the
project was developed (specs, independent reviews, the phase log) is under [`development/`](development/).

Conventions used below: file paths in backticks are relative to the repository root; demo executables are
built into `build/` (see the README); numbers were measured in a Release build on a 16-thread machine, so
timings vary between machines and by up to 1.5x between runs, while Monte Carlo prices and reports are
deterministic and bit-identical for any thread count. The numerical core (Sobol, Brownian bridge, LM / Nelder-Mead,
quadrature, discount curve and par bootstrap, Bachelier, G2++ oracle) and the Eris / DTCC download pipeline come
from [the companion counterparty-credit-risk project](https://github.com/IoakeimKyrgiafinis/counterparty-credit-risk-xva).

## Contents

- [Overview of the phases](#overview-of-the-phases)
- [Phase 1: SABR](#phase-1-sabr)
- [Phase 2: 1-factor LGM](#phase-2-1-factor-lgm)
- [Phase 3: 2-factor Cheyette](#phase-3-2-factor-cheyette)
- [Phase 4: Longstaff-Schwartz Bermudans with an Andersen-Broadie upper bound](#phase-4-longstaff-schwartz-bermudans-with-an-andersen-broadie-upper-bound)
- [Phase 5: Bump-and-revalue rates and vol risk](#phase-5-bump-and-revalue-rates-and-vol-risk)
- [Phase 6: Model uncertainty, reserve sizing, desk limits and stress tests](#phase-6-model-uncertainty-reserve-sizing-desk-limits-and-stress-tests)
- [Phase 7: The Phase 6 reserve study on real data (Eris SOFR curve, DTCC swaption trades)](#phase-7-the-phase-6-reserve-study-on-real-data-eris-sofr-curve-dtcc-swaption-trades)

## Overview of the phases

| Phase | Component | Status |
|---|---|---|
| 0 | Scaffold: CMake, GoogleTest, pybind11; numerical core copied from the companion counterparty-credit-risk project (Sobol, Brownian bridge, normal, LM / Nelder-Mead, Gauss-Kronrod, discount curve + par bootstrap, Bachelier, G2++ as test oracle) renamed to `rvx` | done |
| 1 | SABR (Hagan normal-vol expansion, any beta, shifted), ATM-exact alpha, LM calibration loop per smile, SABR cube over expiry x tenor, parameter sensitivities, Bartlett delta, density / arbitrage check, MC validation | done |
| 2 | 1-factor LGM: H(t), zeta(t), closed-form ZCB / Jamshidian European swaption, co-terminal bootstrap calibration (strike-matched to the SABR cube), exact simulation, 1-D grid rollback Bermudan (benchmark) | done |
| 3 | 2-factor Cheyette (quasi-Gaussian) with linear local-vol skew: state x (2), y (2x2), ZCB reconstruction, Euler simulator, frozen-gradient displaced-diffusion swaption approximation, calibration of lambda(t) and skew; G2++ limit check | done |
| 4 | Longstaff-Schwartz Bermudan swaption engine on any path generator (LGM, Cheyette): regression basis, two-pass low-biased estimator, Andersen-Broadie dual upper bound, exercise boundary output; validated against the LGM grid | done |
| 5 | Risk: bump-and-revalue engine through par curve -> cube -> calibration -> price: bucketed DV01 per par pillar, parallel DV01 and gamma, bucketed vega over the swaption grid, SABR rho / nu risk per cell, sticky-ATM / SABR-backbone / sticky-strike smile dynamics, recalibrated vs held-zeta DV01, Cheyette risk by LSM with CRN and a frozen rule, CSV report + SVG charts | done |
| 6 | Model uncertainty: book valued under SABR-normal, LGM (ATM- and strike-calibrated), Cheyette 2F (parameter grid); divergence per trade, reserve sizing, vega-normalised desk limits, stress tests, markdown + SVG report | done |
| 7 (optional) | Real smiles: Eris SOFR curve + DTCC public swaption trades (pipeline from the companion counterparty-credit-risk project, ACT/360 conversion, repeated-print merge) -> pooled SABR surface fit with gap filling and data support, and the Phase 6 reserve study on the real cube (20 vs 5 business days, synthetic vs real) | done |

## Phase 1: SABR

What is in it (`rvx::vol`, `rvx::calib`; spec in [`docs/development/specs/phase-1-sabr.md`](development/specs/phase-1-sabr.md)):

- `vol/sabr.hpp`: shifted SABR, Hagan et al. (2002) **normal-vol** expansion for any beta in [0, 1] with the limits handled by
  series and `sinhc` / `log1p` forms, never dividing near-zeros (k -> f, beta -> 1, zeta -> 0, nu = 0, rho -> +-1 via two equivalent forms of xhat), the
  lognormal expansion for comparison, `sabr_atm_alpha` (smallest positive root of the ATM cubic: critical-point bracketing plus
  safeguarded Newton, closed form for beta = 0) and `sabr_price`.
- `vol/sabr_risk.hpp`: d(vol)/d(alpha, rho, nu, F) by central differences, vega / rho / volvol risk, Hagan (sticky-parameter) and
  **Bartlett** delta.
- `calib/sabr_calibrator.hpp`: Levenberg-Marquardt per smile on (rho, nu) with the ATM vol matched exactly (`AlphaMode::AtmExact`,
  default) or on (alpha, rho, nu) (`Free`); beta fixed (default 0); residuals in bp; parameters in a box through smooth maps;
  4 built-in starts plus caller starts, lowest cost wins; honest status (`Converged` / `Stalled` / `MaxIter`) and an `at_bound` list.
- `vol/sabr_cube.hpp`: cube over expiry x tenor (forward and annuity from the bootstrapped curve, annual fixed leg), bilinear in
  ATM vol / rho / nu with alpha re-solved, flat extrapolation, `bumped_atm_vol` / `bumped_rho` / `bumped_nu` for Phase 5.
- `vol/sabr_density.hpp`: butterfly-arbitrage diagnostic (second difference of the Bachelier call prices), no fix.
- `market/sample_swaption_smiles.csv` (synthetic, generated by `python/make_smile_fixture.py`), `rvx::market::load_swaption_smiles_csv`.

Run it:

```bash
./build/rvx_sabr_demo                              # writes results/sabr_fit.csv, sabr_smiles.csv, sabr_smiles_dense.csv
python python/plot_smiles.py  # results/sabr_smiles_tenor_<t>y.svg, one per tenor
./build/rvx_bench                                  # calibration budget and formula timings
```

Headline numbers (Release, this machine):

- **Fit** of the 24 fixture cells (beta = 0, ATM-exact, 9 strikes each, 0.3 bp deterministic perturbation on top of an exact SABR
  surface): all 24 `Converged`, none at a bound, RMSE 0.207 - 0.325 bp, worst single-strike error 0.58 bp, ATM error 0 (below 1e-8 bp
  by test). The fitted rho runs from -0.10 (6 months) to -0.40 (20 years) and nu from 0.60 to 0.25, i.e. the generating surface is
  recovered. `Free` mode: RMSE 0.175 - 0.207 bp, all `Converged`.
- **Speed**: the 24-cell calibration takes about 0.8 ms (budget 50 ms); one `sabr_normal_vol` call ~22 ns (beta = 0), ~74 ns (beta = 0.5).
- **MC validation** (beta = 0, alpha = 1%, rho = -0.3, conditional Monte Carlo on the exact alpha path, OTM options): at T = 1, nu = 0.4
  Hagan minus MC is 0.01 bp at the money, within 0.3 bp for |K - F| <= 100 bp and 0.55 +- 0.02 bp at -200 bp (it grows like nu^3-4:
  0.008 / 0.066 / 0.23 / 0.56 bp at -200 bp for nu = 0.1 / 0.2 / 0.3 / 0.4); at T = 10, nu = 0.5 the gap reaches 10 bp at -200 bp and
  1.7 bp at the money.
- **Density**: none of the 24 fixture smiles has a negative density on F +- 5 ATM standard deviations (lowest density 0.016 per unit
  rate, 6m x 1y). The textbook failure case does: beta = 0, T = 20, alpha = 1%, rho = -0.5, nu = 0.8 has minimum density -1.8 (peak
  80) at K - F = -340 bp, 1699 of 1999 grid nodes below -1e-6 and total mass 1.24 over +-5 ATM standard deviations (the sign of rho
  flips the wing); T = 10 / nu = 0.8 and T = 20 / nu = 0.6 are negative too, T = 1 / nu = 0.3 and the fixture are not. The
  Hagan expansion's error grows with nu^2 T, which is exactly where the density turns negative; arbitrage-free SABR is out of scope.

Notes and limits: a smile that wants nu -> 0 or |rho| -> 1 (flat, concave or perfectly linear smiles) ends at the box edge with
`at_bound` set; LM's gradient test runs in the unconstrained parameters, so such a boundary fit can still report `Converged` (check
`at_bound` and the RMSE). Bindings: `_rvx.sabr_normal_vol`, `_rvx.sabr_atm_alpha`, `_rvx.calibrate_smile` (dict in, dict out).

## Phase 2: 1-factor LGM

What is in it (`rvx::trade`, `rvx::model`, `rvx::calib`, `rvx::mc`; spec in [`docs/development/specs/phase-2-lgm.md`](development/specs/phase-2-lgm.md)):

- `trade/swaption.hpp`: `FixedLeg` schedule (same convention as `vol::swap_forward_annuity`, so the cube's forward / annuity are the leg's),
  `EuropeanSwaption`, `BermudanSwaption` (exercise dates must be fixed-leg dates of the swap), `make_bermudan_nc(end, lockout, freq, ...)`.
- `model/lgm.hpp`: Hagan's LGM, numeraire `N(t, x) = exp(H x + H^2 zeta / 2) / D(t)`, `H = (1 - exp(-kappa t)) / kappa` (kappa any real, series near 0),
  piecewise-linear `zeta`; closed-form bonds `P(t, T | x)`, deflated bonds, `LgmZcbCoeffs` for the simulator / grid. Hull-White equivalence documented
  (the bank-account state differs from the LGM state by a constant shift) and checked against the G2++ oracle to rounding.
- `model/lgm_swaption.hpp`: Jamshidian closed form (root of the concave increasing `g / a_0` by safeguarded Newton, `+-40 sd` window, exact parity),
  implied normal vol.
- `calib/lgm_calibrator.hpp`: co-terminal bootstrap, one Brent solve per exercise (`zeta` knots = exercise times); `StrikeMatched` (default, the cube's smile at the
  Bermudan's strike) or `Atm`; `Floored` status where a target needs negative forward variance; also `calibrate_lgm_to_vols` / `calibrate_lgm_strip` for general strips.
- `model/lgm_bermudan.hpp`: grid rollback (`n_x = 401`, 7 sd) with the continuation integrated against the normal density by kink-split Gauss-Legendre
  (the exercise boundary is the crossing of two cubic splines and the quadrature is cut there); plain Gauss-Hermite is available (`LgmQuadrature::GaussHermite`).
  Returns price, closed-form Europeans, switch premium and the exercise boundary per date (state and co-terminal swap rate).
- `mc/path_model.hpp`, `mc/lgm_simulator.hpp`: model-agnostic `RatePaths` (`inv_numeraire(k)`, `zcb(k, maturities, out)`) and the exact LGM simulator (pseudo or Sobol +
  Brownian bridge on the zeta clock with a random digital shift per replicate, antithetics, OpenMP over path blocks, bit-identical for any thread count).

Run it:

```bash
./build/rvx_lgm_demo   # writes results/lgm_bermudans.csv, lgm_kappa_scan.csv, lgm_boundary.csv
./build/rvx_bench      # Phase 1 + Phase 2 budgets
```

Headline numbers (Release, 16 threads, kappa = 0.03, price in bp of notional; strikes relative to the forward of the swap that starts at the first exercise):

- **Bermudan vs best co-terminal European** (StrikeMatched): 10nc1 ATM payer 545.9 vs 398.6 (switch premium 147.3 = 37.0% of the best European, best date 3y),
  10nc2 ATM payer 512.7 vs 375.2 (137.5, 36.7%), 10nc5 ATM payer 355.5 vs 307.3 (48.2, 15.7%), 20nc5 ATM payer 984.8 vs 698.8 (286.0, 40.9%). The premium
  grows when the option goes out of the money (10nc1 payer at ATM + 100 bp: 50.6%) and shrinks when it is in the money (ATM - 100 bp: 22.5%).
- **StrikeMatched minus Atm calibration** (same trade, same kappa): at the money the two calibrations differ by 0.8 - 7.2 bp of notional, but at ATM - 100 bp the
  strike-matched model is worth 24 - 85 bp more (the fixture smile has higher normal vols at low strikes) and at ATM + 100 bp 7 - 39 bp less; the largest gap is 84.8 bp
  (20nc5 payer ATM - 100 bp, 1516.6 vs 1431.8).
- **kappa scan** (10nc2 ATM payer, co-terminal strip refitted for each kappa so the Europeans are unchanged at 375.2): the price rises with mean reversion,
  489.4 (kappa = -0.02), 498.7 (0), 503.4 (0.01), 512.7 (0.03), 522.1 (0.05), 545.5 (0.10), i.e. the switch premium goes from 114.2 to 170.3 bp (30.4% to 45.4% of the best European).
- **Accuracy**: a one-exercise Bermudan equals the European closed form to 2e-11 relative; doubling `n_x` and the quadrature nodes (401, 48) -> (802, 96) moves the 10nc1 price
  by 1.7e-9 (cubic-spline interpolation gives about 4th order in `n_x`, the quadrature is spectral); plain Gauss-Hermite on the kinked max moves it by 1.4e-6 (O(1 / n)).
  A two-exercise Bermudan matches an independent nested adaptive integral to better than 1e-6.
- **Speed**: calibration of the 9-exercise 10nc1 strip 0.03 ms (budget 2 ms), grid Bermudan 0.36 ms for 10nc1 and 0.57 ms for 20nc5 (budget 5 ms), exact simulation of
  10,000 paths x 40 dates 2.7 ms on 16 threads, 16 ms on one thread (budget 10 ms).

Notes and limits: kappa is an input (no kappa calibration); strike >= 0 is required by the closed form; no notice lags or cash settlement. A step with zero forward variance
(a `Floored` cell) lowers the grid accuracy to about 1e-6 - 1e-4 relative (documented in `lgm_bermudan.hpp`). Binding: `_rvx.lgm_bermudan(dict)`.

## Phase 3: 2-factor Cheyette

What is in it (`rvx::model`, `rvx::mc`, `rvx::calib`; spec in [`docs/development/specs/phase-3-cheyette.md`](development/specs/phase-3-cheyette.md)):

- `model/cheyette.hpp`: 2-factor quasi-Gaussian model (Andersen & Piterbarg ch. 13), bank-account numeraire, state `x` (2) and `y` (2x2), bond formula
  `P(t, T | x, y)`, local vol `sigma_r = phi(x_1 + x_2) diag(lambda(t) (1, c)) Cchol` with `phi = max(1 + b (x_1 + x_2), phi_min)`; `lambda` piecewise constant,
  `b` the skew (`b = 0` is the Gaussian model = G2++ with constant lambda, checked against the G2++ oracle). `y_bar(t)` (the y of the `phi = 1` model) in closed form.
- `mc/cheyette_simulator.hpp`: Euler simulator implementing `RatePaths` (exact update of `y` for frozen vol, trapezoid numeraire), pseudo or Sobol + Brownian bridge
  with a random digital shift per replicate, antithetics, OpenMP over path blocks, bit-identical for any thread count; reports the phi-floor hit count.
- `model/cheyette_swaption.hpp`: approximate European swaption (frozen gradient of the swap rate, Markovian projection of the skew, annuity-measure centring,
  Piterbarg skew averaging, priced as a displaced diffusion with total variance `V` and constant skew `b_bar`), a few microseconds per swaption.
- `calib/cheyette_calibrator.hpp`: strip calibration with the approximate formula. Fixed desk inputs `kappa = (0.03, 0.60)`, `rho = -0.6`, `c = 0.8`, `phi_min = 0.05`;
  calibrated `lambda_k` on the co-terminal expiries (knots = expiries) and the scalar `b`. Inner: sequential exact ATM bootstrap of `lambda_k` (the approximate price
  increases with `lambda_k` except for large positive b x lambda^2 x T: Newton-like step, secant bracket, Brent to 1e-12 relative price); an expiry whose target is below what the earlier segments already carry
  (or above `lambda_max`) is flagged `NoRoot`. Outer: `b` by a coarse scan on [-20, 40] then Brent, minimising the squared vol error over the strip and the offsets
  -200 / -100 / +100 / +200 bp (the OTM side of the formula, ATM errors added so a failed bootstrap cannot hide); `at_bound` flag; `FixedSkew` mode (e.g. `b = 0`) skips
  the outer loop. Status `Converged` / `Stalled` (some expiry `NoRoot`) / `MaxIter`. `calibrate_cheyette` (Bermudan strip), `calibrate_cheyette_strip` (cube targets),
  `calibrate_cheyette_to_vols` (any targets, used by the synthetic round trip).

Run it:

```bash
./build/rvx_cheyette_demo   # writes results/cheyette_fit.csv, cheyette_smile_check.csv, cheyette_param_scan.csv (about 1.5 s)
./build/rvx_bench           # Phase 1 + 2 + 3 budgets
```

Headline numbers (Release, 16 threads; SABR-cube fixture, strips of 10nc1 / 10nc2 / 20nc5, annual; vols in bp):

- **Fit (kappa = 0.03 / 0.60, rho = -0.6, c = 0.8)**: every ATM co-terminal vol is repriced exactly (max error 5e-11 bp). The skew comes out at **b = -9.63 (10nc1), -9.87 (10nc2),
  -10.14 (20nc5)** (vol falls as rates rise, as the fixture's smile has higher vols on the low-strike side), all `Converged`, none at a bound, and it is the global minimum on a grid of 1 over
  [-20, 40]. Fit RMSE across the four offsets: **6.45 / 5.76 / 4.29 bp** against 9.32 / 9.03 / 8.58 bp for the Gaussian `b = 0` model. Residuals (model minus cube) are
  -12.6 to -6.1 bp at -200, -4.0 to -2.1 at -100, -4.2 to -0.8 at +100 and -15.6 to -5.3 at +200 (10nc1, largest at the 1y expiry, shrinking with expiry).
- **Approximate formula vs the same model's Monte Carlo** (Sobol, 8 x 2^14 paths, 24 steps / year, calibrated models, every cell in `results/cheyette_smile_check.csv`): worst
  |approx - MC| is **0.61 / 0.58 / 0.88 bp** for |offset| <= 100 bp (10nc1 / 10nc2 / 20nc5) and 1.51 / 1.29 / 1.67 bp at +-200 bp (the gap is odd in the offset: the formula is a little
  too steep, +1.4 at -200, -1.5 at +200). The calibrated lambdas here (100 - 160 bp, ATM vols 89 - 103 bp) are larger than the test fixtures' (65 - 80 bp), which is why the +-200 bp gap is above the
  ~1.0 bp measured in `tests/test_mc_cheyette.cpp` (b in -10..25, expiries 1 - 10y, tenors 5 / 10). Against the G2++ closed form at `b = 0`: 0.58 bp at +-100, 1.02 bp at +-200.
- **How the models differ on the wings** (mean over the 10nc1 expiries, model minus SABR cube, bp):

  | offset | -200 | -100 | +100 | +200 |
  |---|---|---|---|---|
  | SABR cube minus its ATM vol | +16.6 | +7.0 | -2.6 | -0.3 |
  | LGM (kappa 0.03, ATM-calibrated) | -17.7 | -7.6 | +3.1 | +1.4 |
  | Cheyette MC | -9.5 | -3.4 | -1.1 | -7.2 |

  The 1-factor LGM is Gaussian: its normal vol is flat in strike (up to the small curve-induced slope), so it misses the whole left wing and sits above the cube on the right. The Cheyette skew
  `b = -10` recovers about half of the left wing but, being a single monotone slope, steepens the right wing too (-7.2 at +200, where the SABR smile is flat): a local-vol skew cannot
  produce the curvature of a SABR smile (that needs stochastic vol, out of scope). RMS error over the four offsets (strip average): LGM 9.4 - 10.0 bp, Cheyette 4.3 - 6.5 bp (35 - 54 % lower).
- **rho / kappa2 scan** (`results/cheyette_param_scan.csv`, rho in {-0.9, -0.6, -0.3}, kappa2 in {0.3, 0.6, 1.0}): b moves between -7.9 and -12.4 (more negative for stronger
  anti-correlation) but the fit RMSE hardly changes (10nc1 6.43 - 6.51, 10nc2 5.76 - 5.79, 20nc5 4.29 - 4.31 bp): b absorbs the choice of rho / kappa2, so the smile fit does not pin them down.
- **Speed**: calibration of the 9-expiry 10nc1 strip 7.0 ms with the outer loop (budget 50 ms; 0.24 ms for the `FixedSkew` bootstrap alone, 16.5 ms for the 15-expiry 20nc5), approximate swaption
  5.7 us for 10y10y and 2.8 us for 1y5y including one implied vol (budget 20 us), simulation of 10,000 paths to 10y at 24 steps / year 22.6 ms on 16 threads (Sobol; 237 ms on one thread; budget 100 ms).
- **Tests**: 140 tests in total, 2.6 s on all threads and 25.8 s single-threaded. The calibrator tests use the approximate formula only: ATM repricing to 1e-10 relative price (inner tolerance 1e-12), synthetic
  round trip (b to 4e-9, lambda to 2e-11 relative, spec 1e-6 / 1e-8), `NoRoot` and `at_bound` flags, input validation.

Notes and limits: kappa, rho and c are inputs (no calibration; Phase 6 treats them as model-uncertainty dimensions); one scalar skew for the whole strip, no stochastic vol, so the smile curvature is not
fitted; the calibration inverts the approximate formula, whose error against the model's own Monte Carlo (above) is part of the fit error; the phi floor is ignored by the formula (never active in the demo
simulations). Bindings: `_rvx.cheyette_calibrate(dict)` and `_rvx.cheyette_swaption_vol(dict)`.

## Phase 4: Longstaff-Schwartz Bermudans with an Andersen-Broadie upper bound

What is in it (`rvx::mc`; spec in [`docs/development/specs/phase-4-lsm.md`](development/specs/phase-4-lsm.md)):

- `mc/path_generator.hpp`: `PathGenerator` = fresh paths (`simulate`) + `branch` (n_inner sub-paths started from path p of an outer set at its date k, with a **relative**
  numeraire N(t_k) / N(t_j)). `LgmGenerator` branches exactly (independent increments); `CheyetteGenerator` restarts the Euler recursion of `simulate_cheyette` from the state
  (x_1, x_2, y_11, y_12, y_22) and restarts the numeraire integral at t_k. Inner paths are pseudo-random, seeded by a pure function of (seed, k, p), so nothing depends on the thread
  count or the evaluation order. `RatePaths` is unchanged; `LgmPaths` / `CheyettePaths` only gained a `friend` declaration for their generator (to fill the state arrays of a branched set).
- `mc/lsm.hpp`: model-agnostic Longstaff-Schwartz on any `RatePaths`. Exercise value from the bonds `P(t_k, T_i)` of the swap entered; basis `{1, u, ..., u^degree}` in the standardised
  co-terminal swap rate (degree 3), optionally the annuity, the short rate `r = -ln P(t, t + 0.25) / 0.25` and the cross term `u r` (ON for 2-factor paths, OFF for 1-factor); regression
  on in-the-money paths only with `Eigen::ColPivHouseholderQR` on the standardised design matrix; fewer than 4 x (basis size) ITM paths at a date -> no regression, no exercise there.
  The regression target is the value **at t_k** of the later cash flows of the current strategy (deflated cash flow / `inv_numeraire(k)`), which is a function of the Markov state alone; this
  is also what lets the frozen rule run on branched sub-paths whose numeraire is relative. **Low-biased price: the frozen rule applied to an independent pricing set** (s.e. from the
  replicates of the Sobol set, or the sample s.d.). That `low_se` is the error of the pricing-set mean **given the rule**; it does not include the noise of the rule itself (the regression
  draw), which has a heavy lower tail (see the notes below). `lsm_price_rule_replicated` repeats regression + pricing on `n_rules` independent pairs of path sets (the pricing set of each rule
  is its own, so the rule lows are i.i.d. and the sample s.d. across rules / sqrt(n_rules) is a total s.e. with no covariance model) and returns the mean low with that s.e.; the
  in-sample estimate on the regression set is reported as a diagnostic. Diagnostics per exercise date: exercise probability, ITM fraction,
  regression R^2, ITM count, the critical co-terminal swap rate of a 1-D rule (root of fitted exercise value minus fitted continuation); plus the co-terminal Europeans from the same paths,
  their maximum and the switch premium (with the paired s.e.).
- `mc/lsm_upper.hpp`: Andersen-Broadie dual. On `n_outer` fresh outer paths, at every exercise date and path the value of following the frozen rule from the later dates is the average over
  `n_inner` branched paths (C_k); the policy value L_k is the exercise value where the rule exercises and C_k otherwise, the martingale increments are L_k - C_{k-1}, the dual is
  `max_k (Z_k - pi_k)` and `upper = low + mean(dual - L_0)`. With one exercise date the gap is exactly 0. The finite `n_inner` biases the gap **upward** (Jensen on the max of noisy terms; a
  test shows the gap falling by more than half from 8 to 128 inner paths) and the bound stays valid; `gap_se` is the outer-path s.e. Defaults 500 x 200, OpenMP over outer paths, bit-identical
  for any thread count.

Run it:

```bash
./build/rvx_lsm_demo   # writes results/lsm_bermudans.csv and lsm_exercise.csv (about 40 s on 16 threads)
./build/rvx_bench      # Phase 1 - 4 budgets
```

Headline numbers (Release, 16 threads; 24 trades = 10nc1 / 10nc2 / 10nc5 / 20nc5 annual, payer and receiver, ATM and ATM +- 100 bp; upper bound 500 x 200; LGM kappa 0.03 StrikeMatched;
Cheyette = Phase 3 defaults with fitted lambda(t) and b, Euler 24 steps / year; prices in bp of notional, s.e. in brackets). **LGM LSM rows: the low price is the mean of 8 independent rules**
(each with its own 2^15 Sobol regression paths and its own 2^15 Sobol pricing paths in 8 replicates), its s.e. is the spread across the rules / sqrt(8), so it **includes the rule noise**; the
upper bound, its gap and the exercise diagnostics are those of the first rule. **Cheyette rows: one rule** (2^15 + 2^15 Sobol paths), s.e. of the pricing set only (rule noise not included; read
it against the AB gap, which is shown for every row that has an upper bound):

- **LSM vs the LGM grid** (ATM rows; every row is in `results/lsm_bermudans.csv`; the AB gap is the gap of the first rule, `1-rule sd` the s.d. of one rule's low across the 8 rules):

  | trade (ATM) | grid | LSM low, 8 rules (total s.e.) | upper (s.e.) | AB gap, bp (% of price) | 1-rule sd |
  |---|---|---|---|---|---|
  | 10nc1 payer | 545.93 | 545.93 (0.22) | 546.86 (0.53) | 1.25 (0.23 %) | 0.62 |
  | 10nc1 receiver | 454.20 | 454.32 (0.29) | 456.27 (0.94) | 1.49 (0.33 %) | 0.81 |
  | 10nc2 payer | 512.74 | 512.71 (0.14) | 513.03 (0.53) | 0.73 (0.14 %) | 0.40 |
  | 10nc2 receiver | 455.23 | 455.64 (0.29) | 455.70 (0.73) | 0.98 (0.22 %) | 0.83 |
  | 10nc5 payer | 355.45 | 355.43 (0.05) | 355.62 (0.19) | 0.18 (0.05 %) | 0.14 |
  | 10nc5 receiver | 344.65 | 344.89 (0.09) | 345.46 (0.36) | 0.18 (0.05 %) | 0.25 |
  | 20nc5 payer | 984.78 | 984.20 (0.31) | 985.60 (0.51) | 1.24 (0.13 %) | 0.87 |
  | 20nc5 receiver | 882.86 | 883.03 (0.28) | 886.85 (1.28) | 2.81 (0.32 %) | 0.80 |

  Over all 24 LGM trades: mean low / grid - 1 = -0.017 % (the one-sided regression bias), the largest |low / grid - 1| is 0.16 % (10nc1 receiver ATM - 100, -1.8 s.e.), the largest
  (low - grid) / s.e. is +2.7 (10nc5 receiver ATM, +0.07 %) and the most negative -3.4 (20nc5 payer ATM + 100, -0.07 %: the s.e. measures noise, not the bias, and the bias is one-sided), and the
  largest AB gap is 0.39 % of the price (20nc5 receiver ATM - 100). The grid price lies within [low - 2 s.e., upper + 2 s.e.] in 23 of 24 trades (the exception is the +2.7 s.e. one above, with
  the s.e. carrying 7 degrees of freedom). **Regression bias** (scratch probe with the same code, 12 cells of 10nc1 / 10nc5, 12 regression seeds against a fixed 2^19 pricing set): -0.08 % worst
  single run with 2^13 regression paths, 0.021 % with 2^20; the tests allow 0.15 %.
  **Rule noise is not in a single `low_se`** (Phase 4 review, reproduced and diagnosed here): for the 20nc5 receiver at ATM - 100 bp (LGM, kappa 0.03) with 2^15 Sobol regression paths and a fixed
  2^19 pricing set (8 replicates), regression seed 714 gives low / grid - 1 = -1.13 % with a reported s.e. of 0.07 %, while 57 of the 60 seeds 700 - 759 give -0.02 .. -0.12 % (the other two
  outliers: seed 712 -1.48 %, seed 730 -0.83 %); over 200 further Sobol seeds (2^17 pricing set) the median is -0.04 % and 4 % of the seeds are 0.25 - 1.25 % low, and 7.5 % of 200 pseudo-random
  regression sets are 0.25 - 1.9 % low (so it is not a Sobol artefact); with 2^17 Sobol regression paths none of 120 seeds is worse than -0.29 %. Diagnosis of seed 714: no rank deficiency (condition number
  of the standardised design 14 - 19, 2.3k - 7.6k in-the-money paths per date), no extrapolation (at most 0.06 % of the in-the-money pricing paths lie outside the in-the-money range of the regression
  set and none of them exercises there); instead one far-tail regression path (S = -2.9 %, 5.5 standard deviations of the in-the-money sample below its mean) whose realised later cash flow is 120,000 bp
  against a fitted continuation of 24,000 bp (the LGM numeraire ratio is lognormal) is an influential point of the cubic: the 20 largest residuals carry 39 % of the squared residuals at the first date (6 % for
  a typical seed), R^2 falls from 0.42 to 0.33, the u^3 coefficient moves from -0.0004 to -0.011 and the exercise boundary moves by 8 - 34 bp over the first eleven dates (against the rule of a 2^20-path regression). Dropping the single largest-residual path
  at each date restores the price (seed 714: -1.24 % -> -0.03 %). This is estimator fragility, not a coding error: the least-squares fit is what the spec asks for, and a robust variant (trimming,
  winsorising, Huber, a lower degree) changes what is estimated, so none is applied. What the library offers is the rule-replicated price above (the table: 1-rule sd 0.14 - 1.57 bp against a total s.e. of
  0.05 - 0.56 bp) and the AB gap, which bounds the suboptimality of the rule.
- **LGM vs Cheyette 2F vs Gaussian 2F** (LSM low; ATM rows; the LGM column is the grid; the Cheyette / Gaussian s.e. are pricing-set only; b = -9.6 / -9.9 / -10.1 / -10.1 for 10nc1 / 10nc2 / 10nc5 / 20nc5):

  | trade (ATM) | LGM | Cheyette 2F | Gaussian 2F | Cheyette - LGM | Cheyette AB gap, bp (%) | switch premium LGM / Cheyette |
  |---|---|---|---|---|---|---|
  | 10nc1 payer | 545.93 | 527.62 (0.80) | 523.77 (0.98) | -18.3 (-3.4 %) | 0.93 (0.18 %) | 147.3 / 130.0 |
  | 10nc1 receiver | 454.20 | 434.83 (0.61) | 435.88 (0.45) | -19.4 (-4.3 %) | 1.84 (0.42 %) | 134.9 / 115.8 |
  | 10nc2 payer | 512.74 | 496.59 (0.67) | 494.04 (0.75) | -16.2 (-3.1 %) | 0.71 (0.14 %) | 137.5 / 121.8 |
  | 10nc2 receiver | 455.23 | 440.49 (0.67) | 442.17 (0.68) | -14.7 (-3.2 %) | 1.58 (0.36 %) | 114.1 / 99.2 |
  | 10nc5 payer | 355.45 | 350.04 (0.45) | 349.29 (0.32) | -5.4 (-1.5 %) | 0.12 (0.03 %) | 48.2 / 42.5 |
  | 10nc5 receiver | 344.65 | 338.66 (0.39) | 339.53 (0.19) | -6.0 (-1.7 %) | 0.17 (0.05 %) | 37.6 / 30.5 |
  | 20nc5 payer | 984.78 | 958.02 (1.41) | 955.73 (1.52) | -26.8 (-2.7 %) | 1.52 (0.16 %) | 285.5 / 260.2 |
  | 20nc5 receiver | 882.86 | 855.89 (2.20) | 864.36 (2.10) | -27.0 (-3.1 %) | 2.36 (0.28 %) | 184.4 / 155.8 |

  The co-terminal Europeans (maximum over the dates, from the pricing paths) agree between LGM and Cheyette to within 1.5 bp at ATM (3.3 bp including the Gaussian 2F, e.g. 398.6 / 397.6 / 395.3 for the
  10nc1 payer), so the ATM Bermudan difference is almost all **switch premium**: the 2-factor models give 9 - 19 % less optionality than the 1-factor LGM (the Gaussian 2F has nearly the same
  premium as the skewed Cheyette, so this is the factor structure, not the skew). Across all 24 trades the Cheyette price is below the LGM grid by 5 - 63 bp (1.4 - 12.2 % of the price; the
  largest relative gap is the 10nc1 receiver at ATM - 100, 31.5 bp of 258). **Read the 12.2 % with care:** the off-ATM rows mix in a European mismatch, because the Cheyette has one skew `b` per
  structure (fitted to the co-terminal ATM smile) while the StrikeMatched LGM matches each co-terminal European at the trade's own strike (10nc1 receiver ATM - 100: max European -8.2 % against
  Bermudan -12.2 %, the review's exact Europeans give -8.3 %). The clean model comparison is at ATM, where the Europeans agree (within 0.5 bp in the review's exact comparison) and the Bermudan is
  1.5 - 4.3 % lower (1.5 - 3.2 % for 10nc2 / 10nc5 / 20nc5, 3.4 - 4.3 % for 10nc1). Mechanism (measured in the Phase 4 review): the calibrated 2-factor model raises the mean
  pairwise correlation of the co-terminal swap rates S_k(t_k) (10nc5: 0.838 against 0.823 for the 1-factor model; 10nc2: 0.726 against 0.705), which lowers the switch value; a 1-factor LGM with
  kappa = 0.003 reproduces the 2F deficit (-2.5 % for 10nc2, -1.6 % for 10nc5).
  The skew `b = -10` moves the Bermudan relative to the Gaussian 2F with the same ATM calibration by **+17 .. +19 bp at ATM - 100, within +-4 bp at ATM and -14 .. -16 bp at ATM + 100** for 10nc1
  (20nc5: +31 .. +44, -8 .. +2, -43 .. -46 bp), on both sides: the calibrated vol is higher on the low-strike wing. This is a preview of the Phase 6 model-uncertainty study.
- **Exercise diagnostics** (10nc2 ATM payer, strike 4.79 %, `results/lsm_exercise.csv`): the 1-factor rule exercises at the first date (t = 2) only above a swap rate of **6.10 %** (131 bp
  above the strike), the critical rate falling to 5.78 % at t = 5, 5.15 % at t = 8 and 4.79 % (the strike) at the last date; per-date exercise probability 0.20 / 0.13 / 0.10 / 0.08 / 0.08 / 0.06 / 0.06 / 0.06
  (t = 2 .. 9), 78 % of the paths exercise at some date, expected exercise time 4.5 y (Cheyette 2F: 76 %, 4.4 y; 10nc2 receiver 56 % / 3.9 y); all from the first LGM rule. The critical rates agree with the exercise boundary
  of the LGM grid to within 4 bp (largest difference 3.8 bp with 2^14 paths, tested to 10 bp). The regression R^2 rises from 0.39 (t = 2) to 0.815 (t = 8) (it is low early because the target is a
  realised cash flow, not its conditional mean). On Cheyette paths the two-factor basis (short rate and S r added) lifted the 10nc1 low prices by 0.07 - 0.5 % relative to the polynomial in S alone
  (single probe run with 2^15 paths, s.e. 0.1 - 0.2 %).
- **Speed** (all threads, best of several; timings on this machine vary by up to 1.5x between runs): LSM 10nc1 on LGM paths, simulation of 2 x 50,000 paths + regression + pricing **41 ms**
  (budget 500 ms; 74 ms on one thread), on Cheyette 2F paths (24 steps / year) **189 ms** (budget 3 s; 1.5 s on one thread), Andersen-Broadie bound on LGM with 500 x 200 **20 ms** (budget 2 s;
  208 ms on one thread), on Cheyette 0.55 s (6.5 s on one thread).
- **Tests**: 161 tests in total (21 new in `tests/test_mc_path_generator.cpp`, `test_mc_lsm.cpp`, `test_mc_lsm_upper.cpp`), 3.5 s on all threads and **13.7 s single-threaded** (19.9 s in a
  first, busier run; 25.8 s after Phase 3 before the trim below): the Phase 4 tests add about 2.5 s single-threaded (0.8 s of it the three rule-replicated tests) and the Phase 1 SABR Monte Carlo test was cut to a quarter of its pairs
  (11.9 s -> 1.8 s single-threaded; the gaps against Hagan and the new s.e. are in its comments). They cover the one-exercise-date identities (LSM low = closed-form European, gap exactly 0), LSM vs grid on 12 LGM cells, the 1-factor Gaussian Cheyette against the Hull-White LGM grid
  (Euler bias allowance 0.2 %, measured by step doubling), the branching laws, the noise-free regression, determinism for 1 vs all threads, dominance (with the AB gap asserted >= 0 exactly: it is
  non-negative pathwise), the rule-replicated s.e. (it covers the scatter of independent replicated runs, 1.2 bp against 0.9 bp reported, while one rule's own s.e. is 0.65 bp against a 2.75 bp spread
  of the lows) and input validation.

Notes and limits: the low price is a lower bound only up to Monte Carlo error (the rule is frozen on an independent set, so it is unbiased for the policy's value, which is at most the price); the
upper bound is valid up to MC error but loose by the inner-sample bias (gap 0.01 - 0.4 % of the price at 500 x 200, see above); the regression is on the state of the current date only (no
path-dependent regressors), degree 3, one rule per date; `LsmResult::low_se` excludes the noise of the rule (use `lsm_price_rule_replicated` and the AB gap, see above), and the Cheyette
rows of the demo are single-rule prices; the Euler bias of the Cheyette paths, measured on the exact 1-factor Gaussian Cheyette equivalent (Hull-White LGM grid) at 24 steps / year, is
+0.10 % to +0.50 % of the price for 20nc5 (+0.29 % at the receiver ATM, falling to +0.11 % at 48 steps / year), upward (the true prices are slightly lower); notice lags, cash settlement and Greeks are not implemented. Binding: `_rvx.lsm_bermudan(dict)` (LGM or Cheyette, low, upper
and the per-date diagnostics).

## Phase 5: Bump-and-revalue rates and vol risk

What is in it (`rvx::risk`; spec in [`docs/development/specs/phase-5-risk.md`](development/specs/phase-5-risk.md)). The engine runs the whole chain par curve -> bootstrapped discount curve -> SABR cube -> model calibration -> price for every scenario:

- `risk/market_state.hpp`: `MarketState` = par quotes + the discount curve bootstrapped from them + the SABR cube on that curve + the smile dynamics. Curve scenarios (`bumped_pillar(i, h)`, `bumped_parallel(h)`) re-bootstrap the
  par curve and **rebase the cube** with `rebase_cube` (a free function on the public cube API: `SabrCube` itself is unchanged) according to `SmileDynamics`: **StickyAtm** (default; every cell keeps its ATM vol, rho
  and nu, alpha is re-solved at the new forward: what the cube already does on a new curve), **SabrBackbone** (every cell keeps (alpha, beta, rho, nu), the ATM vol moves along the backbone; for beta = 0 this is
  StickyAtm exactly, because the normal-SABR ATM vol does not depend on F) and **StickyStrike** (every cell is refitted, `AtmExact`, to the base cube's vols at the base absolute strikes F_old + {-200 .. +200} bp; the ATM
  anchor of the fit is the base cube's vol at the new forward, an extra quote, because interpolating the ATM vol linearly between quotes 25 bp apart is off by ~0.03 bp, as large as the skew effect a 1 bp bump measures; the
  per-cell refit status, RMSE and any failure are in `RebaseReport`, and a cell whose refit throws falls back to StickyAtm and is flagged). Vol scenarios: cell ATM vol, all cells (parallel), cell rho / nu (alpha re-solved
  to keep the ATM vol), with the existing `bumped_*` helpers.
- `risk/pricer.hpp`: `BookPricer::price(trade, state)` with `SabrEuropeanPricer` (Bachelier on the cube vol at the strike, the leg's own forward and annuity), `LgmBermudanPricer` (co-terminal strip read from the cube,
  `StrikeMatched`, kappa fixed, `Recalibrate::Yes`; `Recalibrate::No` keeps the zeta of a calibration on the base state and moves only the curve; a European is calibrated to itself) and `CheyetteBermudanPricer`
  (calibrated 2F Cheyette, LSM with **common random numbers** and the **base exercise rule frozen**: the regression runs once on the base state with 2^17 paths and is cached per trade, every scenario applies it to Sobol
  pricing paths with the same seeds; replicate-wise prices give the s.e. of a difference). The frozen-rule derivative is the pathwise-consistent estimator: the rule is optimal at the base scenario, so its first-order change under a
  bump does not matter and the bumped payoff along fixed paths with the fixed rule differentiates the price; the price is a low bound by a second-order amount, and the **second difference (gamma) of a frozen rule is
  therefore biased and noisy: indicative only**. `Trade` = `std::variant<EuropeanSwaption, BermudanSwaption>`; a `Book` is a list of (id, trade, **signed quantity**, pricer); the trade's notional stays > 0.
- `risk/risk_engine.hpp`: per trade and for the book (sum of quantity x trade risk): bucketed DV01 per par pillar (central +-1 bp), parallel DV01 and gamma (+-10 bp parallel; gamma = change of DV01 per 1 bp), sum of buckets
  minus parallel, bucketed vega on the expiry x tenor grid (central 1 bp), parallel vega, rho and nu risk per cell (central 0.01, ATM vol kept), parallel delta under each smile dynamics, and for the LGM Bermudans the DV01 and
  gamma with zeta held. OpenMP over scenarios (market states and revaluations are independent jobs written to fixed slots), so reports are bit-identical for any thread count; Monte Carlo pricers run their
  scenarios one after the other (the simulator is parallel inside). Four CSVs: `risk_dv01.csv` (trade x pillar), `risk_vega.csv` (trade x expiry x tenor), `risk_sabr.csv` (trade x cell: rho, nu) and `risk_summary.csv`.
  **DV01 convention**: DV01 = (V(+1 bp) - V(-1 bp)) / 2 for a 1 bp bump of the par rates (curve re-bootstrapped), in price units (notional included) per unit quantity; payers are positive, receivers negative. For
  trades with a calibration to hold (the LGM Bermudans) `dv01_held_calibration` is the same difference with the model calibration held; for trades with nothing to hold (the SABR Europeans) it **equals the ordinary DV01**, and
  the `has_held` column of `risk_summary.csv` says which is which. **Edge cells**: a rho or nu bump of a cell whose central +-h would leave the SABR domain (|rho| < 1, nu >= 0; the cube helpers still throw there) is
  differenced one-sided on the feasible side with the same h (forward or backward) and flagged in the `rho_bump` / `nu_bump` columns of `risk_sabr.csv` (`TradeRisk::rho_bump` / `nu_bump`: `central`, `forward`, `backward`,
  `skipped`); a cell with no feasible side is `skipped` with NaN risk and left out of the sums, so one extreme cell no longer aborts a run. **Standard errors** are 0 for deterministic pricers and NaN when the
  Monte Carlo pricer has a single replicate (`pricing_replicates = 1`: no spread between replicates to measure).
  Binding: `_rvx.risk_report(dict)` (par quotes, smiles, trades -> the same numbers as lists / dicts).

Run it:

```bash
./build/rvx_risk_demo                          # prints the tables below, writes results/risk_*.csv (about 1.5 s on 16 threads)
python python/plot_risk.py  # SVG: vega heatmaps (book, each Bermudan), DV01 bars (book; recalibrated vs held per Bermudan)
./build/rvx_bench                              # Phase 1 - 5 budgets
```

Headline numbers (Release; fixture curve and smiles; 100m notional per position, DV01 and vega per 1 bp, rho / nu risk per 0.01, in currency units per unit quantity; long 5y10y payer ATM, short 2y10y receiver ATM - 50 bp,
long 10y10y payer ATM + 100 bp on the SABR cube; long 10nc2 payer ATM, short 20nc5 receiver ATM, long 10nc5 payer ATM + 100 bp on LGM with kappa 0.03, StrikeMatched, recalibrated in every scenario; all LGM strip
calibrations Exact, no floored zeta cell):

- **Book risk profile**:

  | position | qty | price (bp of notional) | DV01 | gamma | parallel vega | rho / nu risk (sum over cells) |
  |---|---|---|---|---|---|---|
  | 5y10y payer ATM | +1 | 521.31 | 30,280 | 90.3 | 55,545 | 0 / 0 (ATM: rho, nu leave the ATM price unchanged) |
  | 2y10y receiver ATM - 50 | -1 | 258.20 | -25,877 | 238.2 | 37,982 | -3,933 / 3,505 |
  | 10y10y payer ATM + 100 | +1 | 313.32 | 14,593 | 54.7 | 55,922 | 9,548 / -3,825 |
  | 10nc2 payer ATM | +1 | 512.74 | 28,343 | 106.9 | 48,949 | -1,323 / 1,508 |
  | 20nc5 receiver ATM | -1 | 882.86 | -47,517 | 274.4 | 93,902 | -1,183 / 1,953 |
  | 10nc5 payer ATM + 100 | +1 | 199.39 | 11,088 | 53.5 | 31,942 | 5,661 / -1,554 |
  | **book** (quantity-weighted) | | 4,057,030 | **157,697** | -207.1 | **60,474** | 19,002 / -9,328 |

  Book DV01 by par pillar (per 1 bp): 0.5y -17, 1y -61, 2y -10,156, 3y -5,788, 5y -56,316, 7y -31,556, **10y +108,495, 20y +153,093**, 30y 0 (the 10y and 20y pillars carry the book). Sum of the 13 bucket DV01s minus the parallel DV01: -2.97 on 157,697 (per trade the second-order bound 0.5 |gamma| h n_pillars is 550 - 700 against
  measured differences of 0.05 - 2: the difference is third order because both sides are central); sum of cell vegas minus parallel vega: +0.72 on 60,474.
- **Where the Bermudan vega sits** (`results/risk_vega_*.svg`; the SABR cube interpolates ATM vol, rho and nu bilinearly between the nodes, and the LGM is calibrated to the strip of co-terminal swaptions
  (t_k, end - t_k) at the strike, so only the cells whose bilinear stencil touches that strip carry vega): 10nc2 payer ATM has vega in **9 of the 24 cells**, the largest 5y x 5y 17,025, 2y x 5y 8,755, 2y x 10y 7,730,
  5y x 2y 5,039, 10y x 2y 3,958 (total 48,949 = the parallel vega); the 20nc5 receiver in 9 cells (5y x 10y 41,497, 10y x 10y 31,549, 10y x 5y 8,435, 20y x 5y 5,397); the 10nc5 payer ATM + 100 in 6 (5y x 5y 14,897,
  5y x 2y 6,331, 10y x 2y 5,053). **The vega outside the stencil is exactly 0** (a cell with interpolation weight 0 leaves the calibrated model, so the price is bit-identical). The book's vega grid has its mass on
  5y x 5y (31,923), 2y x 10y (-30,252: the short receiver / long payer mix), 10y x 10y (24,373) and 5y x 10y (16,209). The vega is spread along the co-terminal diagonal (expiry + tenor = end) and its cells
  neighbours, not on one cell: a Bermudan is a basket of its co-terminals, weighted by the exercise probabilities and the switch option.
- **Recalibrated vs held-zeta DV01** (market sensitivity vs model sensitivity): 10nc2 payer 28,343 recalibrated against 25,700 held (+2,642, the calibration chain adds 10 %: under StickyAtm the smile moves with the forward, so
  the strike-matched vols of the strip, hence zeta, change with the curve), 20nc5 receiver -47,517 against -52,637 (+5,119: the recalibration shrinks the receiver's DV01 by 10 %), 10nc5 payer ATM + 100
  11,088 against 10,729 (+359). In the bucketed
  10nc2 DV01 the held version loses most at 5y and 7y (-7,171 / -8,940 against -8,293 / -12,713) and at the 10y pillar (50,909 against 58,781). With zeta held the **vega is exactly zero by construction** (zeta does not
  respond to the cube), so there is no held vega column.
- **Sticky dynamics** (parallel delta, per 1 bp): StickyAtm = SabrBackbone on this beta = 0 cube; **StickyStrike moves each delta by 5 - 11 %: payers lower, receivers more negative** (5y10y payer ATM 30,280 -> 27,265, -3,015; 10nc2 payer
  28,343 -> 25,501; 20nc5 receiver -47,517 -> -52,915; 10nc5 payer ATM + 100 only -4.9 %) and the book DV01 moves from 157,697 to 158,425 (+728: the long and short skew terms nearly cancel). The StickyStrike refit
  (48 cells in the two states of a +-1 bp bump) has 0 failures, all Converged, worst RMSE 0.005 bp and worst single-strike error 0.007 bp; at the old ATM strike the refit reproduces the base vol to 1.3e-4 bp, against
  0.057 bp for StickyAtm (the skew x 1 bp). The SabrBackbone vs StickyAtm identity (difference = vega x d sigma_ATM/dF along the backbone) is tested on a synthetic beta = 0.5 cube.
- **Cheyette vs LGM risk** (10nc2 payer ATM, calibrated 2F Cheyette with its fitted skew, the lambda(t) recalibrated per scenario with b held, LSM with 2^17 regression paths and 8 x 2^12 Sobol pricing paths, CRN, frozen
  rule; Euler 24 steps / year):

  | | price | parallel DV01 | gamma | parallel vega |
  |---|---|---|---|---|
  | LGM grid | 5,127,430 | 28,343 | 106.9 | 48,949 |
  | Cheyette LSM (s.e.) | 4,965,829 (5,350, pricing set only) | 27,579 (1,158) | 29.6 (43.8) | 48,273 (1,374) |
  | Cheyette / LGM - 1 | -3.2 % | -2.7 % | -72 % | -1.4 % |

  DV01 and vega agree with the LGM within 0.7 s.e. and 0.5 s.e.; the price is 3.2 % lower, the Phase 4 model effect (the 2-factor calibration raises the inter-temporal correlation of the co-terminal swap rates). **The
  Cheyette gamma is indicative only**: a frozen rule that is optimal at the base scenario is not optimal at +-10 bp, so the second difference carries a rule bias on top of a 150 % s.e.

- **Speed** (all threads, best of several; timings on this machine vary by up to 1.5x between runs): the full LGM / SABR risk of the six-position book (181 market scenarios, 1,179 revaluations: bucketed DV01, gamma, bucketed
  vega, rho / nu, three dynamics, held zeta) **64 ms** (budget 3 s; 0.59 s on one thread); the Cheyette parallel DV01 + parallel vega of one 10nc2, rule construction included, **1.2 s** (budget 10 s; 10 s on one thread).
- **Tests**: 180 tests in total (19 new in `tests/test_risk_market_state.cpp`, `test_risk_engine.cpp`, `test_risk_cheyette.cpp`); the new ones take **1.5 s single-threaded** (the Cheyette test 1.0 s of it: the rule on 2^17
  paths). The whole suite takes 5.9 - 6.2 s on all threads and 30.6 - 30.8 s single-threaded **on this machine in its current state, where the 161 earlier tests alone take 27 - 28 s (13.7 s when Phase 4 was measured)**. They cover:
  bucketed vega of an ATM European entirely in its cell (1e-8) and on the bilinear weights off a node (1e-6); rho / nu risk against an independent finite difference of the SABR formula (1e-6); the StickyAtm delta against
  independent curve bumps (1e-9) and a closed form (1e-5); SabrBackbone - StickyAtm against vega x the backbone slope (error 1.3e-5 / 3.2e-6 / 8.0e-7 for h = 1 / 0.5 / 0.25 bp: O(h^2) truncation of the 1 bp central
  difference, 1e-5 reached at h <= 0.5 bp); StickyStrike at the old ATM strike (1.3e-4 bp); the LGM European risk equal to the SABR European's (1e-6); additivity within the second-order bound and book = sum of quantity x
  trade; central differences O(h^2) (ratio 4.000 for DV01, 4.025 for vega); the strip stencil (vega outside = 0 exactly); the Cheyette frozen-rule DV01 within 4 s.e. + 1.5 % of the held-zeta grid DV01 with a CRN s.e. of 3.6 %
  of it (2.6 - 4.6 % over six runs with 2^15 pricing paths, other seeds and step counts; 1 - 2 % with 2^18); bit-identical reports for 1, 3 and all threads; validation (bad pillar / cell / bump, h <= 0, a refit failure reported, zero and negative quantity,
  empty book).

Notes and limits: single curve (no OIS / SOFR basis), no cross gammas beyond the parallel gamma, no AAD, no P&L explain. DV01 and vega are central differences with 1 bp (rho / nu 0.01); the h^2 truncation is small
(Richardson ratio above) but the StickyStrike delta difference is a difference of two refits and carries the 0.005 bp refit error. The LGM risks assume the strip calibrates Exact in every scenario (a vol bump that floors a
zeta cell would make the flat-zeta segment accurate only to ~1e-5, Phase 2 note): `LgmBermudanPricer::calibration` exposes `all_exact()`, and none of the demo's 181 scenarios floors a cell. **Build change in this phase**: the
library, tests, bench, demo and bindings are compiled with `-ffp-contract=off`. At `-O3 -march=native` GCC vectorised the loops of `LgmSwaptionPricer` and contracted multiply-adds into FMAs differently in the vector
body and in the scalar peel, which elements land where depending on the heap alignment of the vectors, so two pricer objects built from identical data priced differently in the last ulps, and the machine-precision Brent solves
of the calibrators amplified that (137 - 280 of ~300 repeated LGM calibrations of one strip returned a different zeta); the flag removes it (0 of 300) and makes the bit-identical reports of acceptance 9 possible. One earlier test
asserted `phi(-0.038) == 0.05` to 4 ulps, which held only through FMA contraction (the raw value 1 + 25 s cancels): it now asserts 2e-16. The bench is 3 - 8 % slower.

## Phase 6: Model uncertainty, reserve sizing, desk limits and stress tests

What is in it (`rvx::reserve`; spec in [`docs/development/specs/phase-6-reserve.md`](development/specs/phase-6-reserve.md)). The question: how far apart are 1-factor LGM, 2-factor Cheyette and SABR-normal on a Bermudan / European book, how much of that is the unobservable switch option rather than smile-calibration error, and what reserve and limits does it justify?

- `reserve/model_set.hpp`: a variant = (name, family, parameters, calibration choice). **SabrEuropean** (the market mark; for a Bermudan only the *European floor* = the largest co-terminal European at the Bermudan's strike, priced on the cube); **Lgm** (StrikeMatched, grid Bermudan; the desk model is LGM StrikeMatched at the market-implied kappa*; five variants spread over the kappa band, the grid {-0.02, 0, 0.01, 0.03, 0.05, 0.10} as *reference rows only*, and one `Atm`-calibrated variant at the desk kappa); **Cheyette** (the Phase 3 calibration, skew b fitted, over rho {-0.9, -0.6, -0.3} x kappa2 {0.3, 0.6, 1.0} with kappa1 0.03 and c 0.8, plus FixedSkew b = 0; Longstaff-Schwartz with `lsm_price_rule_replicated`: 4 independent rules x (2^17 regression + 2^15 Sobol pricing paths, 8 replicates), 24 steps / year; the Andersen-Broadie bound for the default variant rho -0.6 / kappa2 0.6 only, and a variant whose AB gap exceeds 1% of its price is inadmissible).
- `reserve/kappa_implied.hpp`: kappa is **not identified by the co-terminal strip** (zeta absorbs it). For each kappa of a fine grid (-0.05 .. 0.20 in 0.005 steps, golden-section refined) the LGM is calibrated to the Bermudan's strip and a secondary set (the cube's 1y and 2y tenors at the strip expiries, at the forward; the co-terminal tenor is left out) is priced; kappa* minimises the RMSE of the model's normal vols against the cube (bp), and the **admissible band** is {kappa : RMSE <= RMSE* + delta}, delta = 0.5 bp (ends by bisection on the exact RMSE). The band, not the reference grid, drives the LGM part of the reserve. **The strip is calibrated in `Atm` mode** (every instrument at its own forward, like the secondary set), so kappa* is a property of the market and not of the trade's strike; the first version calibrated the strip at the trade's strike (StrikeMatched, still selectable as `KappaImpliedOptions::mode`), which let kappa* absorb the smile of an off-ATM trade (10nc2 payer struck at -300 .. +500 bp: kappa* from -0.05, the scan edge, to +0.049, while the Atm fit gives 0.0357 at every strike). The desk model itself stays the StrikeMatched LGM at the trade's strike with that kappa*. A fit with kappa* on the scan edge or a band open on either side is **flagged, never silent**: `TradeValuation::kappa_flags`, the `kappa_flags` column of `reserve_models.csv`, `reserve_trades.csv`, `reserve_limits.csv`, `reserve_stress.csv` and `reserve_delta_sensitivity.csv`, and the report.
- `reserve/divergence.hpp`: per trade and variant the price, s.e., the variant's *own* largest co-terminal European, the switch premium (Bermudan minus that European) and the **normalised value V_norm = SABR European floor + switch premium**, which swaps each model's European error for the market's and leaves the switch-option (inter-temporal correlation, mean reversion) uncertainty. Divergence from the desk is reported raw and normalised in price units, bp of notional, relative, and vega-normalised (divided by the desk's parallel vega per 1 bp: "the equivalent parallel vol move in bp"). A European trade is valued as the Bermudan with its single exercise (premium 0, so V_norm is the cube price for every variant). **Admissibility** (every family, per trade): a clean calibration (LGM all Exact; Cheyette Converged, no NoRoot expiry, b not at a bound), **and the secondary-fit rule** `secondary RMSE <= reference + delta`, where the secondary RMSE of a variant is its RMSE (bp of normal vol) against the cube on the trade's secondary set (the same 1y / 2y-tenor Europeans inside the strip's expiry range, at the forward, co-terminal excluded; LGM variants are scored with the Atm metric of the kappa fit at their kappa, Cheyette variants after their own calibration with the approximate swaption formula, the SABR floor row is not a model variant), `reference` = the minimum secondary RMSE over the variants with a clean calibration for that trade, and `delta` = the kappa-band delta (default 0.5 bp, **one shared option**: the band is the LGM application of the same rule), and the AB-gap rule (< 1% of the price, default Cheyette variant). A variant rejected by the rule has the reason `secondary fit`; an LGM variant stays priced (cheap, visible), a Cheyette variant is **not priced** (the Monte Carlo is skipped). The desk model (the reference) and single-exercise trades (no kappa to identify; their normalised value is the cube price for every model) are exempt. Inadmissible variants are reported with the reason and excluded (a Cheyette variant whose calibration is not clean is not priced). The reserve's sensitivity to delta (0.5, 2, 5 bp) is in `reserve_delta_sensitivity.csv` (`reserve/sensitivity.hpp`; the Cheyette prices are cached across deltas).
- `reserve/reserve.hpp`: for a position of signed quantity q, `reserve = |q| (max(0, shortfall) + [shortfall > 0] k_se s.e.(extreme variant))` with shortfall = the largest of sign(q) (V_desk - V_v) over the admissible in-reserve variants, k_se = 2; also the half-range and the raw (un-normalised) reserve. The book reserve is the **sum of the trade reserves (no netting)**; the netted alternative applies each variant to the whole book jointly (by variant name). **Attribution** is incremental in the order kappa band -> factor structure / skew -> calibration choice, then the MC buffer (the standalone numbers are in the CSV too, because a max over variants is order dependent). A trade with no admissible alternative variant (or an inadmissible desk) gets a flagged **undefined** reserve (NaN), never 0, and the book is flagged incomplete.
- `reserve/limits.hpp`: per-trade model-risk score = normalised reserve / |desk parallel vega| in bp of vol (flag above 2 bp); book limits (reserve / net and gross PV, reserve / book vega in bp of vol, share of the reserve in the 3 largest trades); a **structure table** (ATM Bermudans, maturities {5, 10, 15, 20} x lockouts {1, 2, 5} where lockout < maturity, payer / receiver, long / short): reserve per unit notional and the maximum notional a 1m reserve budget buys. It uses the full model set: the ten Cheyette variants are scored on every structure's secondary set and the Monte Carlo runs for the admitted ones only.
- `reserve/stress.hpp`: scenarios revalue the book under the desk model (kappa* and its band re-estimated on the stressed cube) and recompute the reserve: parallel ATM vol +-20 bp, smile nu x {0.5, 1.5} and rho +-0.2 (clipped to +-0.99) with ATM kept, curve steepener / flattener (+-25 bp at 30y, -+25 bp at 2y, linear in between on the par quotes, flat outside), desk kappa and band shifted by +-0.02; P&L, reserve, and whether the min / max variant of a trade changes. Cost control: only the default Cheyette variant is priced again (and not for single-exercise trades, whose normalised reserve is 0), the LGM side in full; the whole Cheyette grid is still scored on the secondary set so the secondary-fit rule uses the full-set reference (the kappa scenarios do not apply the rule to the deliberately shifted LGM variants). The stress base row is therefore the reduced-set reserve; `reserve_stress.csv` has a `model_set` column ("full" / "reduced") and a separate `base (full set)` row.
- Outputs: `results/reserve_models.csv` (trade x variant), `reserve_trades.csv`, `reserve_book.csv`, `reserve_limits.csv` (structure table), `reserve_stress.csv`, `reserve_delta_sensitivity.csv` (trade x delta -> reserve, admitted variants), `kappa_implied.csv` (RMSE curve and band per Bermudan); `python/run_reserve_report.py` (stdlib) writes `results/reserve_report.md` and SVGs (divergence by variant per Bermudan, kappa RMSE curves with the band, reserve by structure).

Run it:

```bash
./build/rvx_reserve_demo                              # about 5 minutes on all threads (book 51 s, structure table 3 min, stress 3 s, delta sensitivity 1 min; prints progress; --quick = small path counts, ~15 s smoke test); deterministic
python python/run_reserve_report.py   # results/reserve_report.md + SVGs
```

### What the numbers say (fixture market, Release; 100m notional per position)

Two review findings changed the answer materially (first-version numbers are quoted where they differ): the kappa fit calibrated the strip at the trade's strike while the secondary set sits at the forward, so kappa* absorbed the smile of off-ATM trades; and the reserve was set by Cheyette variants that the cube rejects (the secondary-set RMSE of the rho -0.9 / kappa2 0.3 corner is 15.7 bp for the 10nc2, against 1.0 bp for the fitted LGM). The first version's book reserve was 626,756; it is now 143,792.

**Market-implied kappa** (Atm strip calibration; no kappa-fit flag anywhere). The secondary set identifies kappa well: the RMSE rises by 33 / 63 / 18 bp over the scanned range for the three book Bermudans and the bands are closed for all 25 Bermudans valued (none has kappa* on the scan edge or a band open on a side). 10nc2 payer ATM kappa* = 0.0357 (band 0.0300 - 0.0413, RMSE* 1.00 bp); 20nc5 receiver ATM 0.0271 (0.0222 - 0.0319, RMSE* 2.60 bp); the 22 ATM structures 0.021 - 0.048. kappa* no longer depends on the strike: the 10nc5 payer ATM + 100 bp gets 0.0438 (0.0372 - 0.0505, RMSE* 0.33 bp), the same as the ATM 10nc5 (the strike-matched first version gave 0.0723). kappa* is not stable under market shifts: +20 bp of parallel vol moves the 10nc2's from 0.0357 to 0.0297, -20 bp to 0.0446.

**Raw versus normalised divergence** (max - min over the admissible in-reserve variants, bp of notional; in brackets bp of parallel vol = spread / desk vega):

| trade | raw spread | normalised spread | admissible alternatives |
|---|---|---|---|
| E 5y10y payer ATM | 1.1 (0.2) | 0 | 11 |
| E 2y10y receiver ATM - 50 bp | 13.1 (3.4) | 0 | 11 |
| E 10y10y payer ATM + 100 bp | 28.9 (5.2) | 0 | 11 |
| B 10nc2 payer ATM | 9.3 (1.9) | 8.7 (1.8) | 7 |
| B 20nc5 receiver ATM | 23.4 (2.5) | 19.6 (2.1) | 9 |
| B 10nc5 payer ATM + 100 bp | 13.5 (4.2) | 3.4 (1.0) | 6 |

(first version: 10nc2 40.4 / 40.0, 20nc5 64.8 / 62.2, 10nc5 33.3 / 21.2; the spreads are smaller because the variants that do not fit the secondary set are no longer in the set.) On the Europeans the models disagree only through their smile-calibration error and normalisation removes all of it. On the ATM Bermudans 84 - 94% of the raw divergence is switch-option uncertainty; on the off-ATM 10nc5 a quarter. For the 10nc2 (desk 515.4 bp) the kappa band moves the value by -2.7 / +2.7 bp and the Atm calibration by -3.3 bp (normalised); the only Cheyette variant that fits the secondary set (rho -0.3 / kappa2 0.3, RMSE 1.38 bp against the best fit's 1.00) sits 6.1 bp below (509.3). The nine others miss the cube's 1y / 2y tenors by 2.4 - 15.7 bp (default rho -0.6 / kappa2 0.6: 6.8; corner rho -0.9 / kappa2 0.3: 15.7) and are no longer priced or reserved for; in the first version they set the reserve (default 497.4, corner 476.7). For the 10nc5 payer ATM + 100 bp no Cheyette variant is admitted (best 1.30 bp against 0.33 + 0.5): its reserve is the LGM band alone.

**Reserve** (currency units, position level; k_se = 2):

| trade | qty | reserve | bp of notional | binding variant | kappa band / factor-skew / calibration / MC | score (bp vol) |
|---|---|---|---|---|---|---|
| E 5y10y payer ATM | +1 | 0 (raw 11,950) | 0 | | | 0 |
| E 2y10y receiver ATM - 50 | -1 | 0 (raw 0) | 0 | | | 0 |
| E 10y10y payer ATM + 100 | +1 | 0 (raw 44,699) | 0 | | | 0 |
| B 10nc2 payer ATM | +1 | 64,885 | 6.5 | Cheyette rho -0.3 / kappa2 0.3 | 26,644 / 34,172 / 0 / 4,069 | 1.3 |
| B 20nc5 receiver ATM | -1 | 67,971 | 6.8 | top of the LGM kappa band | 67,971 / 0 / 0 / 0 | 0.73 |
| B 10nc5 payer ATM + 100 | +1 | 10,936 | 1.1 | bottom of the LGM kappa band | 10,936 / 0 / 0 / 0 | 0.34 |

(first version: 10nc2 376,710, 20nc5 61,337, 10nc5 188,709.) **Book reserve 143,792** (sum, no netting) = 3.5% of the book's net PV (4.15m; 0.53% of the gross PV 26.9m); the netted alternative, every variant applied to the whole book jointly, is 30,581 (79% diversification: a long 10nc2 and a short 20nc5 are hurt by different models); the raw un-normalised sum is 208,228. Attribution of the sum: kappa band 73%, factor structure / skew 24%, calibration choice 0%, MC buffer 2.8%. The reserve equals 2.3 bp of parallel vol on the book's parallel vega (61,441 per bp), and the three Bermudans hold all of it.

**Sensitivity to delta** (the tolerance shared by the kappa band and the admissibility of every variant; the book is revalued at each delta, so the band widens as well as more Cheyette variants being admitted; reserve in currency units, in brackets the admitted alternatives):

| trade | delta = 0.5 bp | delta = 2 bp | delta = 5 bp |
|---|---|---|---|
| B 10nc2 payer ATM | 64,885 (7) | 105,429 (9) | 189,644 (11) |
| B 20nc5 receiver ATM | 67,971 (9) | 152,125 (11) | 284,357 (15) |
| B 10nc5 payer ATM + 100 | 10,936 (6) | 35,899 (8) | 77,961 (13) |
| **Book (sum)** | **143,792** | **293,453** | **551,963** |

The three Europeans are 0 at every delta. The 10nc2's band runs [0.0300, 0.0413] -> [0.0212, 0.0500] -> [0.0052, 0.0654] and its admitted Cheyette variants 1 -> 3 -> 5 of 10 (20nc5: 3 -> 5 -> 9; 10nc5: 0 -> 2 -> 7). The reserve is therefore as much a statement about how much secondary-fit error the desk tolerates as about the models: it doubles at 2 bp and almost quadruples at 5 bp (`results/reserve_delta_sensitivity.csv` has the band, the binding variant and the admitted list per trade and delta).

**Desk limits.** None of the three Bermudans is above the 2 bp score threshold (10nc2 1.3; first version 7.7 and 5.7 for 10nc2 and 10nc5). Structure table (reserve per unit notional of an ATM Bermudan, normalised, conservative side, +2 s.e.; full model set, Monte Carlo for the admitted Cheyette variants only): long positions 0.5 - 20.2 bp of notional (5nc2 receiver 0.5, 10nc2 payer 6.5, 20nc2 payer 20.2; it grows with maturity and falls with lockout), score 0.3 - 1.8 bp of vol, none above 2 bp (first version 6.9 - 68.1 bp, all 22 above); short positions 0.5 - 10.8 bp (score 0.3 - 0.9, none above). A 1m reserve budget buys 494m - 20.1bn of notional of long ATM structures (1.54bn for a 10nc2 payer) and 923m - 20.1bn short. Every short row binds on the top of the LGM band; of the 22 long rows 12 bind on the LGM side (bottom of the band 9, the Atm calibration 3) and 10 on a Cheyette variant that fits the secondary set (rho -0.3 / kappa2 0.6 four times, rho -0.3 / kappa2 0.3 twice, rho -0.6 / kappa2 1.0 twice, FixedSkew twice); the rejected rho -0.9 corner no longer binds anywhere.

**Stress** (reduced model set; base reserve 111,589 against 143,792 for the full set; P&L under the desk model):

| scenario | book P&L | book reserve | change |
|---|---|---|---|
| vol +20 bp / -20 bp | +1.31m / -1.22m | 110,933 / 107,233 | -0.7k / -4.4k |
| smile nu x0.5 / x1.5 | +192k / -114k | 105,566 / 131,942 | -6.0k / +20.4k |
| smile rho +0.2 / -0.2 | +376k / -385k | 105,925 / 126,438 | -5.7k / +14.8k |
| steepener / flattener | +1.98m / -1.91m | 104,456 / 106,291 | -7.1k / -5.3k |
| desk kappa +0.02 / -0.02 | -156k / +154k | 111,966 / 110,782 | +0.4k / -0.8k |

**The stress runs contain no Cheyette variant on this book**: only the default variant (rho -0.6 / kappa2 0.6) is priced again and the secondary-fit rule rejects it for all three Bermudans (RMSE 6.8 / 4.7 / 4.6 bp against references of 1.0 / 2.6 / 0.33), so the reduced set is the LGM side alone (band, grid, Atm) and the 32k gap to the full set is the 10nc2's admitted Cheyette variant. The stress says nothing about factor structure; it measures the LGM reserve: market stresses move it by -6% to +18%, and a +-0.02 shift of the desk kappa and its band moves it by less than 1% (the band shifts with the desk; the first version's +-36% came from a fixed Cheyette corner against a moving desk). The min / max ordering changes in 8 of the 30 scenario x Bermudan pairs (among LGM band / Atm variants). `reserve_stress.csv` has a `model_set` column and a `base (full set)` row so the two bases are not confused.

Caveats. Synthetic fixture (a beta = 0 normal-SABR surface and a hand-made par curve), single curve: the numbers show the method, not a market. The reserve is a **desk** reserve (the cost of marking at the desk model instead of the most conservative admissible model of a finite set), not the regulatory prudent-valuation (AVA) calculation, which has further uncertainty classes and 90% confidence ranges. The model set is a grid (kappa within a fitted band, one Atm calibration, a (rho, kappa2) grid of one two-factor model with a linear skew, FixedSkew): models outside it are not reserved for. **The result rests on the secondary-fit rule**: a variant is kept only if its RMSE on the cube's 1y / 2y-tenor Europeans inside the strip's expiry range is within delta of the best variant's, so the reserve depends on delta (above) and on which instruments make up the secondary set (a different tenor or strike set admits different variants; the desk model and single-exercise trades are exempt from the rule). LGM variants are scored with the kappa fit's Atm metric (the RMSE of their own strike-matched calibration, which absorbs the smile of an off-ATM strike, is reported as `secondary_rmse_own_bp`: 3.9 bp for the 10nc5 + 100 desk against 0.33). Cheyette values are low-biased Longstaff-Schwartz prices with a rule-replicated s.e.; the 2 s.e. buffer does not cover the Euler bias (+0.1 to +0.5% for long Bermudans at 24 steps / year, Phase 4), and the AB gap rule is checked for the default Cheyette variant only, which the secondary-fit rule rejects on the book's Bermudans, so none of the admitted Cheyette variants has an AB check. **Cost control**: the stress runs price only the default Cheyette variant (see above: none on this book); the structure table and the book use the full set (admitted variants priced only). The demo takes about 5 minutes on all threads.

## Phase 7: The Phase 6 reserve study on real data (Eris SOFR curve, DTCC swaption trades)

What is in it (spec in [`docs/development/specs/phase-7-real-data.md`](development/specs/phase-7-real-data.md)). The question: do the Phase 6 conclusions survive when the cube is built from real market data instead of a synthetic fixture? The curve is the Eris Futures USD SOFR end-of-day discount factors of 2026-11-20; the smile data are the public DTCC dissemination trades of the 20 business days up to that date (and of the last 5 for the robustness run). The data are thin, so the cube the reserve study runs on is a *fit* and mostly a *fill*, and this phase reports how little of it is observed and how much the answers depend on the fill.

- `python/rvx_data/` (standard library only): `rvx_download.py`, `rvx_eris_curve.py`, `rvx_dtcc_swaptions.py` (copies of the companion project's pipeline with its filter steps and real-layout docstrings, plus the Phase 7 steps g3b and g5; the implied normal vol is a stdlib bisection on the Bachelier time value), `seed_cache.py` (copies the raw files cached by another checkout, such as the companion project, into the gitignored `data/`; `--source` is required; never downloads), `make_sofr_par_curve.py`; the Python tests (`python/rvx_data/tests/`, 81 tests) pass. Committed derived inputs, with the filter counts in the header comments: `market/real/sofr_par_2026-11-20.csv` (carries `# coupon_freq: 1`) and `market/real/swaption_trades_2026-11-20_{20d,5d}.csv`.
- `ParCurveQuotes::coupon_freq` / `MarketStateOptions::coupon_freq` (default 2, existing behaviour unchanged): the par curve is bootstrapped with annual coupons.
- `rvx/market/swaption_trades.hpp`: `load_swaption_trades_csv`. `rvx/calib/sabr_surface_fit.hpp`: `fit_sabr_surface` (a free ATM normal vol per **observed** cell, one smile pooled across cells, rho(T) = rho0 + rho1 ln T, nu(T) = nu0 T^-gamma, beta 0, joint bounded LM with a Huber loss of 10 bp, weight sqrt(notional) capped at its 90th percentile; **multi-start**: 12 deterministic grid starts gamma {0.1, 0.5, 0.9} x rho0 {-0.4, 0} x nu0 {0.3, 0.8} plus the default guess, lowest final cost wins, and the result reports how many starts reach it and the second-best distinct minimum), `fill_atm_gaps` with `FillRule {Spec, Nearest, Idw}` (spec: along tenor, linear in ln tenor and flat outside, only in expiry rows with >= 2 observed cells; then along expiry, linear in ln T and flat outside, in every tenor column from those rows plus the observed cells of the single-observed rows; a third pass along tenor if no row has two observed cells; `Nearest` / `Idw` exist to measure the fill dependence), `build_real_cube`, `data_support` (the share of a Bermudan strip's interpolation weight that lands on observed cells), `surface_fit_stats` (median / p90 |residual|, gross prints, flat-ATM-per-cell baseline), per-cell diagnostic fits with the Phase 1 calibrator.
- `rvx_real_reserve_demo` runs the Phase 6 chain unchanged on the real cube (no structure-limit table) and adds the fill sensitivity; `python/run_real_report.py` writes `results/real/real_report.md` and SVGs (cube heatmap observed vs filled, smiles of the six best-populated cells, residuals vs moneyness, kappa RMSE curves). Outputs in `results/real/`: the Phase 6 CSV set (`reserve_models`, `reserve_trades`, `reserve_book`, `reserve_stress`, `reserve_delta_sensitivity`, `kappa_implied`) plus `real_cube.csv`, `real_fit_trades.csv` (with a `gross` flag for |residual| > 50 bp), `real_support.csv`, `real_robustness.csv` (with attribution and admitted counts for both windows), `real_fill_sensitivity.csv`, `real_vs_synthetic.csv`, `real_smiles.csv`, `real_fit_summary.csv`, `real_cell_diagnostics.csv`, `real_curve_check.csv` (and `_5d` versions of the cube and diagnostics).

Run it:

```bash
python python/rvx_data/seed_cache.py --source <companion-checkout>/data   # raw files of the companion project's cache -> data/ (no download); then, offline:
python python/rvx_data/make_sofr_par_curve.py --date 2026-11-20
python python/rvx_data/rvx_dtcc_swaptions.py --offline --date 2026-11-20 --days 20 --max-moneyness-bp 200 --vol-band 2   # and --days 5
./build/rvx_real_reserve_demo                         # 101 s on all threads (book 14 s, stress 2 s, delta sensitivity 49 s, 5-day window 17 s, fill sensitivity 19 s; prints progress; --quick = small path counts, ~8 s); deterministic
python python/run_real_report.py # results/real/real_report.md + SVGs
```

### What the numbers say (real market, 2026-11-20, Release; 100m notional per position)

**Data** (trades per filter step; the steps a..g4 are the companion project's pipeline, `g3b` and `g5` are Phase 7 additions below, `h2` replaces the ATM filter by a +-200 bp window, `i2` is the vol band within a factor 2 of the in-grid median):

| step | 20 business days | 5 business days |
|---|---|---|
| all rows in the pooled DTCC files | 446,226 | 113,303 |
| a USD European swaption on fixed-vs-SOFR OIS | 12,066 | 3,361 |
| b actions (EROR / TERM / superseded / lifecycle) | 6,120 | 1,577 |
| c package / allocation / block flags | 2,890 | 736 |
| d strike, premium, notional, expiry, maturity present | 1,345 | 382 |
| e premium in USD, 0 < p < 0.2 | 1,164 | 345 |
| f option type known | 1,060 | 327 |
| g2 slices of one event merged (summed notional) | 1,028 | 320 |
| g3 payer + receiver pair -> straddle | 892 | 286 |
| g3b straddle at 1.6 - 2.5x its cell's vanilla vol dropped (new) | 882 | 285 |
| g4 vanilla implied vol defined | 831 | 272 |
| g5 repeated prints of one block merged | 589 | 132 |
| h2 \|K - F\| <= 200 bp | 581 | 130 |
| i2 vol band | **537** (203 payers, 221 receivers, 113 straddles; 85 capped) | **119** (45 / 44 / 30; 24 capped) |

Three corrections to the first version of the pipeline are in these numbers (first version: 20d 797 after g4, 788 after h2, 725 final; 5d 273 / 270 / 258). (1) **Day count.** Real SOFR OIS fixed legs accrue annual ACT/360, the library prices with tau = 1 on an ACT/365F curve. Every trade is converted exactly: with c = 365/360, A360 = c A365 and F360 = F365 / c, the market vol is the implied vol of the premium on (F360, A360) at the quoted strike K, and the trade is written as K' = cK, F365, A365, sigma' = c sigma360 (same price; the identity follows from the degree-1 homogeneity of the Bachelier price and is tested to 1e-14). Without it the strikes sat about 6 bp below the model forward: the median moneyness of the 20d file was -6.0 bp and is now -0.96 bp (5d: -5.4 bp, now +1.54 bp), and the share of in-the-money vanillas priced below intrinsic fell from about 29% to about 15%. (2) **Repeated prints (g5).** On 2026-11-19 groups of 13 - 27 trades share execution date, expiry, maturity, strike, type and the premium per notional (to about 1e-4 relative) but are reported as allocations of 2m - 160m at different timestamps, which g2 does not merge: 166 of the 273 trades of the 5-day window came from that one day. They are clustered (premium within 3e-4 relative, single linkage; any tolerance from 1e-4 to 1e-3 gives the same clusters) into one trade each with the summed notional, the notional-weighted mean premium and the vol re-implied. (3) **Doubled straddles (g3b).** Some reporters give the full straddle premium on each leg (every paired straddle has exactly equal leg premia) and g3 sums the legs, so such a pair prices at about twice the vol. A straddle at 1.6 - 2.5 times the notional-weighted median vanilla vol of its grid cell (cells with >= 3 vanillas; otherwise its expiry bucket, same minimum; otherwise unchecked) is flagged `straddle_doubled` and dropped, not halved: which convention a reporter used cannot be told. It dropped 10 straddles of the 20-day window and 1 of the 5-day window; 59 and 9 straddles had no reference and are kept unchecked.

**Curve.** Annual-coupon single-curve SOFR par rates (tau = 1, ACT/365F, from the Eris discount factors): 1y 4.514%, 2y 4.519%, 5y 4.467%, 10y 4.576%, 30y 4.716%. The bootstrapped curve against the Eris zero rates (continuous, monthly from 0.5y to 30y): max difference **0.33 bp at the par pillars** and 1.75 bp between the pillars (linear interpolation of par yields between pillars against a daily curve).

**Observed cells and the fit.** Of the 537 trades 314 fall in a cell of the grid {0.25 .. 10y} x {1, 2, 5, 10, 20, 30y} (194 are outside every expiry window, 29 outside every tenor window); **27 of the 48 cells are observed** (>= 3 trades with one within +-50 bp), 303 trades enter the fit and 11 sit in non-observed cells. Of the 21 filled cells 7 are interpolated and 14 rest on (partly) flat extrapolation. **Multi-start:** 13 starts, none failed, 11 end within 1e-6 relative of the best cost 47,355; the next distinct minimum (cost 51,790, +9.4%) has gamma 0 (rho0 -0.076, rho1 0.111, nu0 0.597). The winner converges in 19 iterations and is interior: pooled rho0 -0.077, rho1 0.078, nu0 0.661, gamma 0.556, i.e. rho / nu of -0.08 / 0.661 at 1y, 0.05 / 0.270 at 5y, 0.10 / 0.184 at 10y; weighted residual RMSE 17.3 bp. (In the 5-day window all 13 starts end at one minimum, with gamma on its upper bound 1.)

**Fit quality: outlier-dominated, and the smile is weakly identified.** Median |residual| 5.3 bp, 90th percentile 24.1 bp, but **13 gross prints (|residual| > 50 bp) carry 55% of the weighted sum of squares**; without them the weighted RMSE is 11.8 bp (17.3 bp with them). Six of the 13 sit in the 3m x 20y cell, where one 150m payer at 177 bp (weight proportional to notional) sets the level at 172 bp against five prints of 20 - 28m at 83 - 96 bp (+77 to +89 bp of residual) and a 2m wing print: the fit follows the notional, as designed, and the cell is driven by one print. The flat-ATM-per-cell baseline (each observed cell fitted with its level only, no smile: rho = nu = 0, so the beta-0 vol is constant; same Huber loss and weights) has a weighted RMSE of **18.4 bp against 17.3 bp for the pooled smile**: the smile buys 1.1 bp over a level per cell. (5-day window: median 3.8 bp, p90 23.9 bp, 2 gross prints with 15% of the SSE, RMSE 13.8 bp without them, flat baseline 15.1 vs 14.9 bp.) The independent per-cell fits (the four cells with >= 20 trades) agree with the pooled smile for the three 1y cells (rho -0.006, 0.052, -0.030 and nu 0.61, 0.69, 0.59 against pooled rho of about -0.08 and nu of 0.66 - 0.70, cell RMSEs 4, 9, 8 bp) and hit both bounds for the 3m x 10y cell (rho -0.999, nu 1e-4 against pooled -0.18 / 1.42). A trade is priced with its cell's ATM vol at its own expiry (bucket windows reach +-33% of the node at 3m) and the cell level is not corrected for that spread; residual by distance: the 60 used trades with |ln(T / node)| > 0.05 have a weighted RMSE of 16.8 bp, the 243 within it 17.4 bp, so the spread of expiries explains little of the residual here.

**Data support** (share of the strip's interpolation weight on observed cells): the three Europeans 100%; B 5nc1 58%, B 20nc5 40%, B 10nc2 22%, B 10nc5 receiver and B 10nc5 + 100 payer **3%**.

**Market-implied kappa** on the real cube (Atm strip calibration; no kappa-fit flag): 5nc1 0.0794 [0.0652, 0.0935], 10nc2 0.0440 [0.0357, 0.0522], 10nc5 0.0518 [0.0381, 0.0654] (one fit for the receiver and the payer + 100), 20nc5 0.0124 [0.0124, 0.0143]; RMSE* 1.8 / 3.0 / 3.2 / 12.0 bp (the fitted cube's 1y / 2y-tenor Europeans do not sit on an LGM at any kappa; synthetic cube 0.3 - 2.6 bp), RMSE range over the scanned kappa 11.3 / 32.8 / 17.5 / 89.1 bp; the 20nc5 band is a sliver with kappa* on its lower edge (RMSE* 12 bp: the cube is far from any LGM on that strip).

**Fill sensitivity** (`real_fill_sensitivity.csv`; the same observed cells and pooled smile, the rest of the cube filled by the spec rule, by the nearest observed cell in (ln T, ln tenor), or by inverse-distance^2 weighting; `*` = kappa* outside the spec-fill band):

| Bermudan (data support) | spec kappa* [band], RMSE*, reserve | nearest kappa*, RMSE*, reserve | idw kappa*, RMSE*, reserve | verdict basis |
|---|---|---|---|---|
| B 5nc1 payer ATM (58%) | 0.0794 [0.0652, 0.0935], 1.79, 10,851 | 0.0727, 1.91, 11,208 | 0.0800, 2.07, 11,544 | **counts** |
| B 10nc2 payer ATM (22%) | 0.0440 [0.0357, 0.0522], 3.02, 59,683 | 0.0522*, 2.95, 40,837 | 0.0454, 2.28, 36,720 | fill-dependent, not used |
| B 10nc5 receiver ATM (3%) | 0.0518 [0.0381, 0.0654], 3.20, 28,434 | 0.0675*, 2.54, 25,468 | 0.0539, 1.64, 21,132 | low support, not used |
| B 20nc5 receiver ATM (40%) | 0.0124 [0.0124, 0.0143], 12.02, 8,177 | 0.0515*, 30.0, undefined | 0.0037*, 12.06, 20,101 | fill-dependent, not used |
| B 10nc5 payer ATM + 100 (3%) | 0.0518 [0.0381, 0.0654], 3.20, 29,606 | 0.0675*, 2.54, 26,025 | 0.0539, 1.64, 21,901 | low support, not used |

The reserve moves by a factor of up to 2.5 with the fill (20nc5: 8,177 against 20,101; 10nc2: 59,683 against 36,720 - 40,837) and kappa* leaves its spec-fill band for 4 of the 5 Bermudans under at least one alternative. **Verdict basis (rule fixed before the run):** a Bermudan counts for the held / not held verdicts only if its data support is >= 20% AND its kappa* under both alternative fills stays inside its spec-fill band; the others are *fill-dependent, not used* or *low support, not used*. Only B 5nc1 counts in the 20-day window and none in the 5-day window (data support 0 - 26%; under the nearest fill the 5-day 20nc5 has no feasible kappa on the grid).

**Reserve** (currency units, position level; k_se = 2; raw = the model's own prices):

| trade | qty | data support | reserve | bp of notional | raw reserve | binding variant | kappa band / factor-skew / calibration / MC | Cheyette variants admitted |
|---|---|---|---|---|---|---|---|---|
| E 1y10y payer ATM | +1 | 100% | 0 | 0 | 4,102 | | | exempt |
| E 2y10y receiver ATM | -1 | 100% | 0 | 0 | 4,213 | | | exempt |
| E 1y5y payer ATM | +1 | 100% | 0 | 0 | 3,758 | | | exempt |
| B 5nc1 payer ATM | +1 | 58% | 10,851 | 1.1 | 10,851 | LGM band (lgm_band_0) | 10,851 / 0 / 0 / 0 | 0 of 10 |
| B 10nc2 payer ATM | +1 | 22% | 59,683 | 6.0 | 66,454 | Cheyette rho -0.3 / kappa2 0.3 | 41,614 / 14,341 / 0 / 3,728 | 1 of 10 |
| B 10nc5 receiver ATM | -1 | 3% | 28,434 | 2.8 | 28,434 | LGM band (lgm_band_4) | 28,434 / 0 / 0 / 0 | 0 of 10 |
| B 20nc5 receiver ATM | -1 | 40% | 8,177 | 0.8 | 8,177 | LGM band (lgm_band_1) | 8,177 / 0 / 0 / 0 | 1 of 10 |
| B 10nc5 payer ATM + 100 | +1 | 3% | 29,606 | 3.0 | 31,164 | LGM band (lgm_band_0) | 29,606 / 0 / 0 / 0 | 0 of 10 |

**Book reserve 136,751** (sum, no netting) = 3.3% of the book's |net PV| (-4.17m; 0.39% of the gross PV 35.4m), 9.0 bp of parallel vol (book vega -15,283 per bp); the netted alternative (every variant applied to the whole book jointly, `lgm_band_0`, 4 candidates) is 53,540 (**60.8% diversification**). Attribution of the sum: kappa band 118,682 (87%), factor / skew 14,341, calibration 0, MC buffer 3,728. No trade is above the 2 bp score threshold (largest 1.19 bp, 10nc2); the top-3 trades hold 86% of the reserve. The Europeans reserve 0 at every delta (single-exercise: the normalised value is the cube price for every model); raw they would reserve 3.8 - 4.2k each, from the models' own calibration error.

**Sensitivity to delta** (reserve, admitted alternatives in brackets):

| trade | delta = 0.5 bp | delta = 2 bp | delta = 5 bp |
|---|---|---|---|
| B 5nc1 payer ATM | 10,851 (6) | 25,427 (7) | 52,508 (9) |
| B 10nc2 payer ATM | 59,683 (7) | 117,689 (8) | 172,764 (9) |
| B 10nc5 receiver ATM | 28,434 (6) | 62,605 (9) | 114,919 (13) |
| B 20nc5 receiver ATM | 8,177 (4) | 88,955 (9) | 198,342 (12) |
| B 10nc5 payer ATM + 100 | 29,606 (6) | 65,775 (9) | 122,510 (13) |
| **Book (sum)** | **136,751** | **360,452** | **661,044** |

**Stress** (Phase 6 scenario set, unchanged; reduced model set, base reserve 118,682 against 136,751 for the full set; P&L under the desk model): parallel ATM vol +20 / -20 bp: P&L -142k / +176k, reserve 139,562 / 107,824 (+20.9k / -10.9k); kappa +0.02 / -0.02: -222k / +197k, 144,391 / 110,689 (+25.7k / -8.0k); smile nu x0.5 / x1.5: reserve 110,163 / 127,407; rho +0.2 / -0.2: 111,235 / 109,737; steepener / flattener: 111,505 / 137,811. As in Phase 6 the stress prices only the default Cheyette variant (rho -0.6 / kappa2 0.6), which the secondary-fit rule rejects for all five Bermudans (secondary RMSE 7.0 - 13.6 bp against references of 1.8 - 11.7 bp), so the stress reserve is an LGM reserve (the Phase 6 Low carried forward); the model ordering changes for 20nc5 in every scenario and for 10nc2 under vol +20.

**20 vs 5 business days** (same curve, same book; the 5-day fit has 11 observed cells and 58 trades, 6 interpolated and 31 extrapolated cells; pooled rho0 / rho1 / nu0 / gamma -0.182 / -0.123 / 0.315 / 1.000, weighted RMSE 14.9 bp; Bermudan data support 0 - 26%):

| trade | kappa* 20d | band 20d | reserve 20d | kappa* 5d | band 5d | reserve 5d | admitted Cheyette 20d / 5d |
|---|---|---|---|---|---|---|---|
| B 5nc1 payer ATM | 0.0794 | [0.0652, 0.0935] | 10,851 | -0.0175 | [-0.0333, -0.0017] | 11,971 | 0 / 3 |
| B 10nc2 payer ATM | 0.0440 | [0.0357, 0.0522] | 59,683 | -0.0088 | [-0.0184, 0.0006] | 51,506 | 1 / 0 |
| B 10nc5 receiver ATM | 0.0518 | [0.0381, 0.0654] | 28,434 | -0.0318 | [-0.0399, -0.0238] | 16,534 | 0 / 1 |
| B 20nc5 receiver ATM | 0.0124 | [0.0124, 0.0143] | 8,177 | 0.0050 | [0.0010, 0.0062] | 0 | 1 / 1 |
| B 10nc5 payer ATM + 100 | 0.0518 | [0.0381, 0.0654] | 29,606 | -0.0318 | [-0.0399, -0.0238] | 25,256 | 0 / 1 |
| **Book (sum / netted)** | | | 136,751 / 53,540 | | | 105,267 / 0 | |

kappa* of the 5-day window lies outside the 20-day band for all five Bermudans (5nc1 0.079 -> -0.018; the 20d kappa* is positive, the 5d one negative for four of them) and the book reserve is 23% lower (105,267 against 136,751), while individual reserves move by -42% .. +10% (20nc5: 8,177 -> 0). The two windows disagree on kappa* by several band widths; with 11 observed cells the 5-day strips lie mostly on filled cells (data support 0 - 26%), and its 20nc5 reserve is 0 (the desk model is the most conservative admitted variant). The 20-day window mixes four weeks of level drift into the cell vols (each trade is priced on the curve of its own execution date); the 5-day window has too few trades per cell. kappa* is therefore not stable to the pooling window, and the reserve levels are of the same order only.

**Synthetic vs real** (the three comparison Bermudans; synthetic = Phase 6 fixture cube and its committed results; strikes ATM of the respective curve):

| trade | market | kappa* | RMSE* bp | band | reserve | binding variant | kappa / factor / calib / MC | Cheyette admitted |
|---|---|---|---|---|---|---|---|---|
| B 10nc2 payer ATM | synthetic | 0.0357 | 1.00 | [0.0300, 0.0413] | 64,885 | Cheyette rho -0.3 / kappa2 0.3 | 26,644 / 34,172 / 0 / 4,069 | 1 |
| | real | 0.0440 | 3.02 | [0.0357, 0.0522] | 59,683 | Cheyette rho -0.3 / kappa2 0.3 | 41,614 / 14,341 / 0 / 3,728 | 1 |
| B 20nc5 receiver ATM | synthetic | 0.0271 | 2.60 | [0.0222, 0.0319] | 67,971 | top of the LGM kappa band | 67,971 / 0 / 0 / 0 | 3 |
| | real | 0.0124 | 12.02 | [0.0124, 0.0143] | 8,177 | LGM band (lgm_band_1) | 8,177 / 0 / 0 / 0 | 1 |
| B 10nc5 payer ATM + 100 | synthetic | 0.0438 | 0.33 | [0.0372, 0.0505] | 10,936 | bottom of the LGM kappa band | 10,936 / 0 / 0 / 0 | 0 |
| | real | 0.0518 | 3.20 | [0.0381, 0.0654] | 29,606 | LGM band (lgm_band_0) | 29,606 / 0 / 0 / 0 | 0 |

Phase 6 conclusions on the real market (rules in `python/run_real_report.py`, fixed before the run; drawn on the Bermudans that count under the verdict basis above: 5nc1 in the 20-day window, none in the 5-day window):

| conclusion | rule | real, 20 days | real, 5 days | Phase 6 | verdict (20d / 5d) |
|---|---|---|---|---|---|
| (a) kappa uncertainty dominates the Bermudan reserve | kappa-band share >= 50% | 100% on 5nc1 (87% on all five) | no Bermudan counts (94% on all five) | 73% | **held** / not testable |
| (b) most Cheyette variants fail the secondary-fit rule | fewer than 50% of the 10 admitted | 0 of 10 on 5nc1 (2 of 50 on all five) | no Bermudan counts (6 of 50 on all five) | 4 of 30 | **held** / not testable |
| (c) the normalised spread is far below the raw one | normalised <= 50% of raw spread | Bermudans: 5nc1 100% (2.2 vs 2.2 bp), all five 90%; Europeans 0 vs 0.38 bp | not evaluated | 68%: **the 50% rule fails on the synthetic numbers too** | **not held** for Bermudans (true for Europeans by construction) |
| (d) netting diversifies the book reserve strongly | 1 - netted / sum >= 50% | 60.8% | not evaluated | 78.7% | **held** |

(a) and (b) are drawn on one Bermudan (5nc1, support 58%, kappa* insensitive to the fill) and are therefore weak evidence: the other four have a kappa band that is either a statement about the fill (10nc5 at 3% support) or decided by it (10nc2, 20nc5); on all five Bermudans (a) is 87% and (b) 2 of 50, in line with the verdicts. (c) does not hold on the Bermudans, there or here: normalisation removes the European calibration error, not the switch / kappa uncertainty (at the reserve level the normalised book reserve is 87% of the raw one on the real cube, 69% on the fixture). (d) is a statement about a long / short book with four joint candidates, a coarse number, and weaker than the 79% of the fixture.

Caveats. The public DTCC dissemination is a **sample** of the market: notionals are capped, block trades are excluded, there is no dealer id or bid / ask, and premia are trade prices, not mids. About 15% of in-the-money vanilla trades still price below intrinsic and are dropped; **this biases the kept in-the-money vols upward** (the dropped prints are the low ones), so the in-the-money wing and the levels of cells fitted with such trades lean high. Four weeks of trades are pooled, each priced on the curve of its own execution date; one single curve (OIS discount = SOFR projection), beta 0, one smile pooled across cells (rho(T), nu(T)), the ATM level is the only per-cell freedom; 21 of 48 cells are filled and the fill is a modelling choice (see the fill sensitivity: the reserve of a Bermudan can move by a factor of 2.5 with it), so the reserve of a strip with low data support is a statement about the fit. A trade is priced with its cell's ATM vol at its own expiry, the cell level is not corrected for the spread of expiries inside a bucket. The fit is outlier-dominated (13 gross prints carry 55% of the weighted SSE; RMSE 11.8 bp without them, 17.3 bp with them) and the pooled smile adds only 1.1 bp over a flat level per cell, and the Phase 6 secondary set is read off that cube, so RMSE* and the kappa band measure the fitted cube's distance from an LGM as much as the market's own mean reversion. Cheyette values are Longstaff-Schwartz lows with Euler bias, the Andersen-Broadie gap is computed for the default variant only, and the stress prices the default variant only (Phase 6 caveats).
