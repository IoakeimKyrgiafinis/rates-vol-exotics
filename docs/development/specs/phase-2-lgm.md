# Phase 2: 1-factor LGM, co-terminal calibration, Bermudan grid benchmark

Read `docs/development/PLAN.md` (conventions) and the Phase 1 API first: `rvx/vol/sabr_cube.hpp`
(`SabrCube::normal_vol / forward / annuity`, `swap_forward_annuity`), `rvx/model/bachelier.hpp`,
`rvx/curve/discount_curve.hpp`, `rvx/math/quadrature.hpp`, `rvx/math/sobol.hpp`,
`rvx/math/brownian_bridge.hpp`, `rvx/model/g2pp.hpp` (test oracle only).

## Goal
The 1-factor Linear Gauss-Markov model (Hagan 2002, "Evaluating and hedging exotic swap
instruments via LGM"), calibrated to the SABR cube along the co-terminal strip of a Bermudan, a
deterministic Bermudan pricer that is the benchmark for the Phase 4 Longstaff-Schwartz engine, an
exact path simulator, and the model-agnostic path interface Phase 3 (Cheyette) also implements.

## 1. Trades: `rvx/trade/swaption.hpp`
- `FixedLeg { double start, end; int freq; }` -> `fixed_leg_dates()` (payment times T_1..T_n built
  backward from `end` with a short front stub, accrual tau_i = T_i - T_{i-1}, T_0 = start) — the same
  convention as `swap_forward_annuity` (check they agree to 1e-15 in a test).
- `EuropeanSwaption { double expiry; FixedLeg leg; double strike; bool payer; double notional{1}; }`,
  expiry == leg.start (physical settlement into the swap starting at expiry).
- `BermudanSwaption { std::vector<double> exercise_times; double end; int freq; double strike; bool payer; double notional{1}; }`.
  Exercise at t_k enters the swap (t_k, end) with the same strike. Every exercise time must be a
  fixed-leg date of the final swap (so the remaining swap has no stub except possibly the first
  period of the original schedule); throw otherwise. `coterminal(k)` returns the European
  swaption for exercise k. Helpers to build "end nc lockout, freq" Bermudans (e.g. 10nc2 annual).
- Payer swap value at t (single curve): P(t, T_0) - P(t, T_n) - K sum tau_i P(t, T_i).

## 2. LGM model: `rvx/model/lgm.hpp`
State x, numeraire N(t, x) = exp(H(t) x + H(t)^2 zeta(t) / 2) / D(t) with D(t) = P(0, t). Under the
measure of N, x is a driftless Gaussian martingale with Var[x(t)] = zeta(t). Then
P(t, T | x) = D(T) / D(t) * exp(-(H(T) - H(t)) x - (H(T)^2 - H(t)^2) zeta(t) / 2) and the deflated
bond P(t, T | x) / N(t, x) = D(T) exp(-H(T) x - H(T)^2 zeta(t) / 2).
- H(t) = (1 - exp(-kappa t)) / kappa, constant mean reversion kappa (any real; kappa -> 0 gives
  H = t: use a series for |kappa t| < 1e-6). H'(t) = exp(-kappa t).
- zeta(t): piecewise linear in t on knots 0 = s_0 < s_1 < ... < s_m with zeta(0) = 0 and
  zeta non-decreasing (piecewise-constant alpha^2 = zeta'); beyond the last knot extrapolate
  linearly with the last segment's slope. Constructor validates (finite, non-decreasing).
- `LgmModel(curve, kappa, knots, zeta_values)`: `H(t)`, `zeta(t)`, `numeraire(t, x)`, `zcb(t, T, x)`,
  `deflated_zcb(t, T, x)`, and a fast path `ZcbCoeffs` (precompute D(T)/D(t), H(T)-H(t), ... for a
  fixed (t, T) list) used by the simulator and grid.
- Equivalence (document in the header, used in a test): constant kappa and
  zeta(t) = sigma^2 (exp(2 kappa t) - 1) / (2 kappa) is Hull-White 1F with short-rate vol sigma.

## 3. European swaptions: `rvx/model/lgm_swaption.hpp`
- Closed form (Jamshidian): the deflated underlying payer value at expiry T_e,
  g(x) = sum_i c_i D(T_i) exp(-H_i x - H_i^2 zeta_e / 2) with c_0 = +1 at T_0, c_i = -K tau_i,
  c_n -= 1, is monotone decreasing in x (H increasing in T for any kappa); find the root x* by
  safeguarded Newton, then
  payer = sum_i c_i D(T_i) Phi(-(x* + H_i zeta_e) / sqrt(zeta_e)) (receiver: the mirror). State and
  test the formula; handle K so large / small that no root exists in a 40-sd window (value = 0 or
  intrinsic). zeta_e = 0 gives intrinsic value.
- Implied normal vol of the model price via `bachelier_implied_vol` with the curve annuity and
  forward (for reporting / calibration in vol terms).

## 4. Calibration: `rvx/calib/lgm_calibrator.hpp`
- Input: curve, `SabrCube`, a `BermudanSwaption`, kappa, and a mode:
  - `StrikeMatched` (default): target for exercise k = cube price of the co-terminal European at
    the Bermudan strike, vol = `cube.normal_vol(t_k, end - t_k, K)`.
  - `Atm`: target at the co-terminal forward (the same strip, K_k = forward_k).
- Bootstrap: knots = exercise times; for k = 1..m solve the 1-D equation model_price(zeta_k) =
  target_k (the European price depends on zeta only through zeta(t_k); it is increasing in zeta_k:
  bracket + Brent / safeguarded Newton to 1e-14 relative in price). If the solution would give
  zeta_k < zeta_{k-1} (target below what the previous point already implies: negative forward
  variance), set zeta_k = zeta_{k-1} and record the cell in `violations` with the price error.
- Result: `LgmModel`, per exercise: target vol, model vol, price error, zeta, implied local
  vol alpha_k = sqrt((zeta_k - zeta_{k-1}) / (t_k - t_{k-1})), status (`Exact` / `Floored`).
- Also `calibrate_lgm_strip(curve, cube, expiries, tenors_or_end, strikes, kappa)` for a general
  strip (Phase 5 / 6 reuse); the Bermudan overload calls it.
- Budget: calibration to a 9-exercise 10nc1 strip < 2 ms.

## 5. Bermudan grid pricer (benchmark): `rvx/model/lgm_bermudan.hpp`
Backward induction on a uniform x grid of deflated values.
- Grid: x in [-L, L], L = n_sd * sqrt(zeta(t_m)) (default n_sd = 7), n_x points (default 401).
- Terminal: V_m(x) = max(g_m(x), 0) at the last exercise (holder's payoff: payer or receiver
  underlying, deflated, times notional).
- Step k+1 -> k: continuation C_k(x) = E[V_{k+1}(x + sqrt(dz) Z)], dz = zeta(t_{k+1}) - zeta(t_k),
  by Gauss-Hermite quadrature (default 48 nodes) with **cubic spline** interpolation of V_{k+1} on
  the grid and linear extrapolation of the exercised payoff / zero outside (document what is done
  outside [-L, L]). Then V_k = max(g_k, C_k). V_0 = E[V_1 at t_1 given x(0) = 0] (one more
  convolution from 0 to t_1, if t_1 > 0), price = V_0 (deflated at 0 = value since N(0, 0) = 1).
- Output: price, the European values of each co-terminal (closed form), max European,
  switch premium = Bermudan - max European, and the exercise boundary per exercise date as x*_k
  and as the corresponding co-terminal swap rate (the x where g_k = C_k, by root finding on the
  spline; flag dates where the holder never / always exercises on the grid).
- Budget: 10nc1 annual Bermudan with defaults < 5 ms.

## 6. Path interface and exact simulator: `rvx/mc/path_model.hpp`, `rvx/mc/lgm_simulator.hpp`
- Interface for Phase 4 (model-agnostic; Cheyette will implement it in Phase 3):
  ```cpp
  class RatePaths {            // values on a fixed list of simulation dates, all paths at once
  public:
      virtual ~RatePaths() = default;
      virtual std::size_t n_paths() const = 0;
      virtual const std::vector<double>& dates() const = 0;
      // 1 / N(t_k) on every path (the numeraire deflator), length n_paths
      virtual std::span<const double> inv_numeraire(std::size_t k) const = 0;
      // P(t_k, T_j) for all paths and the given maturities T_j >= t_k: out[j * n_paths + p]
      virtual void zcb(std::size_t k, std::span<const double> maturities, std::span<double> out) const = 0;
  };
  ```
  Adjust names if a clear reason appears, but keep it model-agnostic and vectorised over paths
  (report any change).
- `LgmPaths : RatePaths` built by `simulate_lgm(model, dates, n_paths, seed, options)`: x increments
  are exact N(0, zeta(t_{k+1}) - zeta(t_k)); pseudo-random (mt19937_64 per path block) or Sobol +
  Brownian bridge with random digital shift; optional antithetics; OpenMP over path blocks,
  bit-identical for any thread count; date-major storage.
- Budget: 10,000 paths x 40 dates < 10 ms.

## 7. Demo, bench, bindings
- `rvx_lgm_demo`: curve + SABR cube from the Phase 1 fixtures; Bermudans 10nc1, 10nc2, 10nc5 (annual),
  20nc5 (annual), payer and receiver, strikes ATM (the 10y swap forward from the first exercise),
  ATM +- 100 bp; for each: `StrikeMatched` and `Atm` calibration with kappa = 0.03; price,
  max European, switch premium; plus a kappa scan (-0.02, 0, 0.01, 0.03, 0.05, 0.10) of the 10nc2
  ATM payer price (the classic mean-reversion dependence of the switch option). Writes
  `results/lgm_bermudans.csv`, `results/lgm_kappa_scan.csv`, `results/lgm_boundary.csv`.
- `rvx_bench`: add calibration, grid Bermudan and simulation timings with the budgets above.
- Bindings: `lgm_bermudan(...)` dict in / dict out (price, europeans, switch premium, boundary).
- Write-up (now `docs/results.md`): Phase 2 section with the demo's headline numbers.

## Acceptance tests
1. Curve fit and martingale: P(0, T | 0) = D(T) to 1e-15 relative; E[P(t, T | x) / N(t, x)] = D(T)
   by Gauss-Hermite in x to 1e-13 and by the simulator within 4 s.e.; kappa -> 0 continuity of H
   and of a swaption price (kappa = +-1e-9 vs 0).
2. Hull-White equivalence: with zeta from the HW formula, ZCB values and European swaption prices
   match the G2++ oracle with eta tiny (e.g. 1e-9; G2++ needs a != b, so use b = a + 0.5 with
   eta -> 0) to 1e-8 relative — this checks the LGM formulas against independent code.
3. European closed form vs direct numerical integration of max(g(x), 0) phi(x; 0, zeta_e) with
   `integrate_adaptive` to 1e-10 relative, payer and receiver, ITM / ATM / OTM, kappa < 0, 0, > 0;
   payer - receiver = swap value exactly (to 1e-14 x notional).
4. Calibration: every co-terminal target repriced to 1e-10 relative in price (StrikeMatched and
   Atm); a strip whose target variances decrease is `Floored` at that exercise with the reported
   error, no NaN; calibrating to vols generated by a known LGM model recovers its zeta to 1e-10.
5. Bermudan grid: (a) a Bermudan with one exercise date equals the European closed form to 1e-7
   relative; (b) a two-exercise Bermudan equals an independent nested computation (2-D integration
   with `integrate_adaptive`, or a very fine grid, documented) to 1e-6 relative; (c) Bermudan >=
   max European on every demo trade; (d) grid convergence: doubling n_x and the Gauss-Hermite
   nodes changes the 10nc1 price by < 1e-7 x notional and the error decreases at the expected
   order (state it); (e) zero vol (zeta = 0 everywhere) gives the intrinsic max over exercise dates
   of the deterministic swap values.
6. Simulator: sample Var[x(t_k)] = zeta(t_k) within 4 s.e. of the variance estimator; European
   swaption MC (via `RatePaths::zcb` and `inv_numeraire`) = closed form within 4 s.e. for pseudo
   and Sobol; bit-identical for 1 thread vs all threads.
7. Input validation (`std::invalid_argument` naming the input): non-increasing knots, decreasing
   zeta, exercise time not on the fixed-leg schedule, expiry != leg start, kappa not finite,
   n_x < 3, maturities before t_k in `zcb`.
8. Budgets (bench): calibration < 2 ms, grid Bermudan < 5 ms, 10,000 x 40 simulation < 10 ms.

## Out of scope
Notice lags / settlement delays, cash settlement, amortising or callable non-swap structures,
kappa calibration (kappa is an input; Phase 6 treats it as a model-uncertainty dimension),
multi-curve.
