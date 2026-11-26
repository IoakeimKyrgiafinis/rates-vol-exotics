# Phase 3: 2-factor Cheyette (quasi-Gaussian) with local-vol skew

Read `docs/development/PLAN.md` (conventions), then the Phase 1-2 APIs: `rvx/vol/sabr_cube.hpp`,
`rvx/trade/swaption.hpp` (FixedLeg, EuropeanSwaption, BermudanSwaption, coterminal strips),
`rvx/mc/path_model.hpp` (`RatePaths`, the contract this phase implements),
`rvx/mc/lgm_simulator.hpp` + `src/mc/lgm_simulator.cpp` (simulator pattern: block seeding, Sobol +
bridge, antithetics, replicates, OpenMP, thread-count independence), `rvx/calib/lgm_calibrator.hpp`
(strip calibration pattern and status reporting), `rvx/model/g2pp.hpp` (oracle for the b = 0 limit),
`rvx/model/bachelier.hpp`.

## Goal
A 2-factor Cheyette model (Andersen & Piterbarg, *Interest Rate Modeling* vol. 2, ch. 13) whose
local-volatility skew lets it match the smile along a Bermudan's co-terminal strip, with a fast
approximate European swaption formula for calibration, an Euler simulator implementing
`RatePaths`, and checks against G2++ (b = 0) and against its own Monte Carlo (b != 0). Phase 4 prices
Bermudans on these paths; Phase 6 compares it with LGM and SABR.

## 1. Model: `rvx/model/cheyette.hpp`
Risk-neutral measure, bank-account numeraire B(t) = exp(int_0^t r). State x in R^2, auxiliary
y in R^{2x2} (symmetric), kappa = diag(kappa_1, kappa_2), kappa_1 != kappa_2 (throw if
|kappa_1 - kappa_2| < 1e-6), both may be any real except as stated:

  r(t) = f(0, t) + x_1 + x_2
  dx = (y 1 - kappa x) dt + sigma_r(t, x) dW,      W a 2-d standard Brownian motion
  dy = (sigma_r sigma_r^T - kappa y - y kappa) dt, y(0) = 0
  P(t, T | x, y) = P(0, T) / P(0, t) * exp(-G(t, T)^T x - G(t, T)^T y G(t, T) / 2),
  G_i(t, T) = (1 - exp(-kappa_i (T - t))) / kappa_i   (series for |kappa_i (T - t)| < 1e-6)

Volatility (separable, scalar local-vol multiplier):
  sigma_r(t, x) = phi(x) * diag(lambda(t) w) * Cchol,   Cchol = [[1, 0], [rho, sqrt(1 - rho^2)]]
  phi(x) = max(1 + b (x_1 + x_2), phi_min)
- w = (1, c) fixed factor weights (factor 2 vol = c x factor 1 vol), |rho| < 1.
- lambda(t) > 0 piecewise constant on knots (calibrated), in absolute rate units.
- b (1 / rate units) is the skew: b = 0 Gaussian (normal smile, = G2++ with constant lambda),
  b > 0 vol rises with rates (towards lognormal; b ~ 1/f is roughly lognormal), b < 0 the
  opposite. phi_min (default 0.05) keeps vol positive; document that the approximation (section 3)
  ignores the floor.
- `CheyetteParams { double kappa1, kappa2, rho, c, b, phi_min; std::vector<double> knots, lambdas; }`
  with `validate()`; `CheyetteModel(curve, params)`: `G(t, T)`, `zcb(t, T, x, y)`, `sigma_r(t, x)`,
  `y_bar(t)`: the deterministic y of the phi = 1 model (closed form per piecewise-constant
  segment: y_ij(t) = sum over segments of lambda^2 w_i w_j (CC^T)_ij (1 - e^{-(k_i + k_j) dt}) /
  (k_i + k_j) propagated with e^{-(k_i + k_j)}; document and test against ODE integration).

## 2. Simulator: `rvx/mc/cheyette_simulator.hpp` (`CheyettePaths : RatePaths`)
- Time stepping: the union of the simulation dates and a uniform grid with `steps_per_year`
  (default 24); dates must be > 0.
- Per step dt from (x, y): Z = 2 normals; sig = sigma_r(t, x_n) (left point);
  x_{n+1} = x_n + (y_n 1 - kappa x_n) dt + sig sqrt(dt) Z;
  y_{n+1} = e^{-kappa dt} y_n e^{-kappa dt} + (sig sig^T)_ij (1 - e^{-(k_i + k_j) dt}) / (k_i + k_j)
  (exact for the linear part with frozen sig, keeps y symmetric PSD);
  I_{n+1} = I_n + (1^T x_n + 1^T x_{n+1}) dt / 2 (trapezoid), inv_numeraire(t) = P(0, t) exp(-I(t)).
- Stored at simulation dates only (date-major): x (2), y (3 distinct), inv_numeraire; `zcb` from
  the bond formula. Accessors for x and y per date (Phase 4 regressors may use them).
- Options as in LgmSimOptions: pseudo (mt19937_64 per path block) or Sobol + Brownian bridge with
  random digital shift over all steps x 2 dimensions, antithetics, replicates for an honest QMC
  s.e.; OpenMP over path blocks, bit-identical for any thread count.
- Budget: 10,000 paths to 10y at 24 steps/year < 100 ms on all threads.

## 3. Approximate European swaption: `rvx/model/cheyette_swaption.hpp`
Andersen-Piterbarg style: frozen gradient + Markovian projection of the skew + skew averaging.
For a swaption with expiry T_e on fixed leg (T_0 = T_e, T_1..T_n):
1. Swap rate S(t, x, y) = (P(t, T_0) - P(t, T_n)) / A(t), A = sum tau_i P(t, T_i), from the bond
   formula. Evaluate the gradient q(t) = dS/dx at x = 0, y = y_bar(t) (analytic: derivative of the
   bond formula, test against FD) on a time grid in [0, T_e] (e.g. 32 points per year + knots, or
   Gauss-Legendre per knot segment; document).
2. Swap-rate normal vol at the projection point: sigma_S(t)^2 = || q(t)^T diag(lambda(t) w) Cchol ||^2.
3. Projected skew: x_1 + x_2 given S is approximated by its linear regression under the Gaussian
   (phi = 1) model, E[1^T x | S] ~ beta(t) (S - S_0), with
   beta(t) = 1^T Sigma_x(t) q(t) / (q(t)^T Sigma_x(t) q(t)), Sigma_x(t) = Cov[x(t)] of the phi = 1
   model (closed form, same structure as y_bar: in fact Sigma_x = y_bar for this model; verify and
   state it). So dS ~ sigma_S(t) (1 + b_S(t) (S - S_0)) dW^A with b_S(t) = b beta(t).
3b. **Annuity-measure centring** (added after an open question in Phase 3: expanding phi at x = 0 left
   1-3 bp gaps against MC at 5y-10y expiries because E^A[x_1 + x_2] is ~ -14 bp at 10y). Let m(t)
   solve m' = y_bar 1 - kappa m - lambda(t)^2 [[1, c rho], [c rho, c^2]] G_hat(t), m(0) = 0, with
   G_hat = sum_j (tau_j P_j / A) G(t, T_j) at (0, y_bar), mu = m_1 + m_2, level l(t) = 1 + b mu(t).
   Then sigma_S -> sigma_S l and b_S = b beta / l, and steps 4-5 use these.
4. Skew averaging (Piterbarg): b_bar = int_0^{T_e} b_S(t) w(t) dt with
   w(t) = v(t) sigma_S(t)^2 / int_0^{T_e} v sigma_S^2, v(t) = int_0^t sigma_S^2.
5. Price as a displaced diffusion with constant skew b_bar and total variance int sigma_S^2:
   payer = A(0) * E[(S_T - K)^+] with S_T + d lognormal, d = 1 / b_bar - S_0, vol b_bar * sigma_S
   (Black on shifted forward/strike); for b_bar < 0 use the mirrored variable; for
   |b_bar| sqrt(int sigma_S^2) < 1e-6 use Bachelier with sigma^2 T = int sigma_S^2. Continuous in
   b_bar across 0 (test). Return price and the implied normal vol.
- Budget: < 20 microseconds per swaption.
- This is an approximation; its error against the model's own MC is measured (acceptance 5) and
  reported in the demo, not hidden.

## 4. Calibration: `rvx/calib/cheyette_calibrator.hpp`
Fixed inputs (desk assumptions, varied in Phase 6): kappa1, kappa2, rho, c, phi_min; defaults
kappa = (0.03, 0.60), rho = -0.6, c = 0.8, phi_min = 0.05. Calibrated: lambda on the co-terminal
expiries (knots = expiries, piecewise constant, lambda_k on (t_{k-1}, t_k]) and the scalar b.
- Inner (given b): sequential bootstrap of lambda_k so the approximate model reproduces the cube's
  ATM co-terminal vol k exactly (1-D root in lambda_k, the earlier lambdas fixed; the price is
  increasing in lambda_k). If no lambda_k > 0 reaches the target, flag that expiry (status) and
  keep the best lambda.
- Outer: b minimises sum over the strip and over strike offsets {-200, -100, +100, +200} bp
  (configurable) of (approx vol - cube vol)^2 in bp; 1-D bounded minimisation (Brent on
  b in [b_min, b_max], default [-20, 40]); report at_bound.
- Mode `FixedSkew` (b given, e.g. b = 0 Gaussian 2F) skips the outer loop.
- Result: params, per expiry: lambda, ATM error, errors per strike offset (bp), status; b, rmse_bp,
  at_bound, status.
- Budget: 10nc1 strip (9 expiries) with the outer loop < 50 ms.

## 5. Demo, bench, bindings
- `rvx_cheyette_demo`: curve + SABR cube fixtures; strips of 10nc1, 10nc2, 20nc5 (annual).
  (a) Calibrate (defaults) and `FixedSkew` b = 0; write `results/cheyette_fit.csv` (strip,
  expiry, lambda, b, ATM error, per-offset errors, status).
  (b) Smile check: for each strip expiry and offsets -200..+200 bp, cube (SABR) vol vs Cheyette
  approx vol vs Cheyette MC vol (Sobol, 2^14 paths x 8 replicates, 24 steps/year; MC vol with s.e.)
  vs LGM (StrikeMatched calibration at the ATM strike, kappa 0.03) vol: `results/cheyette_smile_check.csv`.
  This shows where each model sits on the smile and the size of the approximation error.
  (c) Sensitivity of b and the fit RMSE to rho and kappa2 (small grid) in `results/cheyette_param_scan.csv`.
- `rvx_bench`: simulation, approx swaption, calibration timings vs budgets.
- Bindings: `cheyette_calibrate(dict)` and `cheyette_swaption_vol(dict)`.
- Write-up (now `docs/results.md`): Phase 3 section with headline numbers (fit RMSE, approx-vs-MC error, b).

## Acceptance tests
1. Bond formula: P(0, T | 0, 0) = P(0, T) to 1e-15 relative; G series continuity at kappa -> 0;
   `y_bar` closed form vs RK4 integration of the y ODE (phi = 1) to 1e-10 relative;
   Sigma_x(t) = y_bar(t) for phi = 1 checked against the simulator's sample covariance within
   4 s.e.
2. G2++ limit (b = 0, constant lambda): with G2++ a = kappa1, b = kappa2, sigma = lambda,
   eta = c lambda, rho: (a) ZCB prices from the Cheyette formula with (x, y_bar) equal G2++ ZCBs
   (state mapping documented) to 1e-12; (b) Cheyette MC European swaptions equal the G2++
   closed-form swaption (use strikes >= 40 bp from ATM, see Phase 2's oracle note) within 4 s.e.
   + a stated discretisation bias bound (show the bias shrinks with steps_per_year); (c) the
   approximate formula at b = 0 vs G2++ closed form: report the gap and assert a justified bound
   (expected < 0.5 bp vol for 1y-10y expiries).
3. Martingale: E[inv_numeraire(t) P(t, T)] = P(0, T) within 4 s.e. + discretisation bias, for
   b in {-10, 0, 10, 25}, several t, T, pseudo and Sobol; the bias decreases when steps_per_year
   doubles (show it).
4. Simulator: bit-identical for 1 thread vs all threads; Sobol replicates give a s.e.; y stays
   symmetric PSD on every path and step (check min eigenvalue >= -1e-14); phi floor active count
   reported.
5. Approximation vs MC (b != 0): for b in {-10, 10, 25}, expiries {1, 5, 10}, tenor 5 and 10,
   offsets {-200, -100, 0, 100, 200} bp: |approx vol - MC vol| < max(4 s.e., 1.0 bp) at |offset|
   <= 100 bp; report (and bound with a stated, justified value) the gap at 200 bp. If 1.0 bp is not
   achievable at some cells, escalate to the lead with the measured table.
6. Skew direction: b > 0 gives implied normal vols increasing in strike, b < 0 decreasing, b = 0
   nearly flat (only the curve-induced skew; bound it).
7. Calibration: (a) every ATM co-terminal vol repriced exactly (1e-10 relative price) by the approx
   formula; (b) synthetic round trip: generate co-terminal vols at offsets from a known
   (lambda(t), b) with the approx formula, calibrate, recover b to 1e-6 and lambda to 1e-8
   relative; (c) `FixedSkew` b = 0 runs; (d) on the fixture cube the fit RMSE across offsets is
   reported, and the demo strips all finish with a finite b and status Converged or at_bound flagged.
8. Input validation (`std::invalid_argument` naming the input): kappa1 == kappa2, |rho| >= 1, c < 0,
   lambda <= 0, knots not increasing, phi_min <= 0, dates <= 0, maturity before t_k.
9. Budgets (bench): simulation < 100 ms, approx swaption < 20 us, calibration < 50 ms.

## Out of scope
Bermudan pricing (Phase 4), stochastic volatility (the full Cheyette SV extension), time-dependent
b, calibrating kappa / rho / c (inputs; Phase 6 treats them as model-uncertainty dimensions),
path branching for nested simulation (Phase 4 adds it for both LGM and Cheyette).
