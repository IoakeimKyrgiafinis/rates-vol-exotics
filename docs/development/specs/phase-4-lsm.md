# Phase 4: Longstaff-Schwartz Bermudan swaption engine

Read `docs/development/PLAN.md` (conventions), then the APIs this phase builds on: `rvx/mc/path_model.hpp`
(`RatePaths`), `rvx/mc/lgm_simulator.hpp` (`LgmPaths`, `simulate_lgm`, `LgmSimOptions`, `RngKind`),
`rvx/mc/cheyette_simulator.hpp` (`CheyettePaths`, `simulate_cheyette`, x1/x2/y accessors),
`rvx/model/lgm_bermudan.hpp` (grid benchmark), `rvx/model/lgm_swaption.hpp`,
`rvx/calib/{lgm,cheyette}_calibrator.hpp`, `rvx/trade/swaption.hpp` (`BermudanSwaption`,
`coterminal(k)`), and the Phase 2-3 entries of `docs/development/phase-log.md`.

## Goal
A model-agnostic Longstaff-Schwartz (LSM) engine for physically settled Bermudan swaptions on any
`RatePaths`, with an independent-path low-biased estimate, an Andersen-Broadie dual upper bound,
and exercise diagnostics. Validated against the LGM grid (Phase 2) on LGM paths and on 1-factor
Gaussian Cheyette paths; then used to price Bermudans under calibrated 2-factor Cheyette.

## 1. Path generators with restart: `rvx/mc/path_generator.hpp`
The upper bound needs sub-paths started from an outer path's state. Add a model-level interface
(implemented for LGM and Cheyette; `RatePaths` itself is unchanged):
```cpp
class PathGenerator {
public:
    virtual ~PathGenerator() = default;
    // Fresh paths from time 0 on `dates` (wraps simulate_lgm / simulate_cheyette).
    virtual std::unique_ptr<RatePaths> simulate(std::vector<double> dates, std::size_t n_paths, std::uint64_t seed) const = 0;
    // n_inner paths that start at path p of `outer` at its date index k and run over `dates` (all > outer.dates()[k]).
    // inv_numeraire of the result is relative: N(t_k) / N(t_j) on the inner path (1 at t_k), so the time-t_k value of a
    // payoff X at t_j is the inner average of inv_numeraire(j) * X. Throws std::invalid_argument when `outer` was not produced
    // by this generator's model type, or for bad indices / dates.
    virtual std::unique_ptr<RatePaths> branch(const RatePaths& outer, std::size_t k, std::size_t p, std::vector<double> dates,
                                              std::size_t n_inner, std::uint64_t seed) const = 0;
};
```
- `LgmGenerator(model, LgmSimOptions)`: branching from x(t_k) is exact (independent increments).
- `CheyetteGenerator(model, CheyetteSimOptions)`: branches from (x, y) at t_k with the same Euler
  scheme and steps_per_year; the inner numeraire integral restarts at t_k.
- Seeding of inner paths: a deterministic function of (seed, k, p) so results do not depend on
  thread count or evaluation order. Inner paths use pseudo-random numbers (mt19937_64) by default.
- Add the minimal accessors / constructors to `LgmPaths` / `CheyettePaths` that this needs (report
  each change); do not change `RatePaths`.

## 2. LSM engine: `rvx/mc/lsm.hpp`
Inputs: `BermudanSwaption`, a regression `RatePaths` set, a pricing `RatePaths` set (independent
paths, same dates), `LsmOptions`. The path dates must contain every exercise time (throw
otherwise); other dates are ignored.
- Exercise value at t_k on path p: notional x the holder's underlying swap value from `zcb`
  (payer: P(t_k, t_k) - P(t_k, T_n) - K sum tau_i P(t_k, T_i); receiver the negative), deflated by
  `inv_numeraire(k)`. Co-terminal swap rate S_k and annuity A_k from the same bonds.
- Basis (`LsmBasis`, configurable): {1, S, S^2, S^3} (degree option, default 3) in the
  standardised variable (S - mean) / sd over ITM paths; optional annuity A_k; optional short rate
  r_k = -ln P(t_k, t_k + 0.25) / 0.25 and the cross term S r_k (default ON for 2-factor paths,
  OFF for 1-factor; the demo states which). Regress the deflated realised future cash flow
  (from the current exercise strategy) on the basis, ITM paths only (exercise value > 0), using
  `Eigen::ColPivHouseholderQR` on the scaled design matrix; if fewer than 4 x n_basis ITM paths,
  do not exercise at that date (record it).
- Backward induction on the regression set gives coefficients per exercise date; the last date
  exercises when ITM. The low-biased price applies the frozen rule to the **pricing** set: the
  deflated cash flow at the first date where the exercise value > 0 and exceeds the fitted
  continuation; price = mean, s.e. from replicates (Sobol) or the sample s.d. (pseudo).
  Also report the in-sample (regression set) estimate (typically high-biased; diagnostic).
- Diagnostics: per exercise date: exercise probability, ITM fraction, regression R^2, number of
  ITM paths, the swap rate at which exercise becomes optimal for 1-D bases (root of fitted
  continuation = exercise value in S, if it exists; NaN otherwise); expected exercise time;
  European co-terminal values from the same pricing paths and max European, switch premium.

## 3. Andersen-Broadie upper bound: `rvx/mc/lsm_upper.hpp`
Given the frozen exercise rule, a `PathGenerator`, and n_outer outer paths (fresh, independent):
- Martingale from the lower-bound strategy: at each exercise date t_k on each outer path,
  estimate the value of following the rule from t_k (exercise now if the rule says so, otherwise
  the inner-path average of the deflated cash flow from following the rule, n_inner paths
  branched at (k, p)); build pi_k by the standard AB increments (Andersen & Broadie 2004,
  eq. for the martingale with the "exercise now" shortcut), and the dual
  D = max_k (Z_k - pi_k) per outer path, Z_k the deflated exercise value (0 if OTM).
- Upper bound = lower bound (from section 2) + mean duality gap; report the gap, its s.e.
  (outer-path sample s.d.), and the inner-sample bias note (finite n_inner makes the gap biased
  upward; document).
- Defaults: n_outer 500, n_inner 200. OpenMP over outer paths, deterministic.
- Budget: LGM 10nc1 (9 exercise dates) with defaults < 2 s on all threads.

## 4. Demo, bench, bindings
- `rvx_lsm_demo`: curve + SABR cube fixtures. Bermudans 10nc1, 10nc2, 10nc5, 20nc5 (annual),
  payer and receiver, ATM and ATM +- 100 bp. For each:
  (a) LGM (StrikeMatched, kappa 0.03): grid price; LSM low (2 x 2^15 Sobol paths, 8 replicates)
  and AB upper bound;
  (b) Cheyette 2F calibrated (Phase 3 defaults, fitted b): LSM low + upper, Euler 24 steps/year;
  (c) Cheyette FixedSkew b = 0 (Gaussian 2F): LSM low;
  write `results/lsm_bermudans.csv` (trade, model, low, low s.e., upper, upper s.e., in-sample,
  max European, switch premium) and `results/lsm_exercise.csv` (per exercise date: probability,
  ITM fraction, R^2, critical swap rate for the 1-factor rule). Write-up (now `docs/results.md`): Phase 4 section with the
  LGM grid vs LSM table and the LGM vs Cheyette Bermudan differences (a preview of Phase 6).
- `rvx_bench`: LSM on LGM 10nc1 with 2 x 50,000 paths < 0.5 s; on Cheyette < 3 s; AB upper bound
  budget above.
- Bindings: `lsm_bermudan(dict)` (model "lgm" or "cheyette", returns low, upper, diagnostics).

## Acceptance tests
1. One exercise date: LSM low = European closed form (LGM) within 4 s.e. and the AB gap is 0
   within 4 s.e. (with one date the rule is exact).
2. LSM vs LGM grid on LGM paths: 10nc1, 10nc5 payer and receiver, ATM and ATM +- 100 bp:
   grid - 4 s.e. - bias_tol <= LSM low <= grid + 4 s.e., with bias_tol a stated, justified
   regression bias (target <= 0.5% of the price; measure it with large path counts in a probe
   and write it in the comment); AB upper >= grid - 4 s.e.; upper - low <= 1% of the price.
3. Cheyette engine check: b = 0, c = 0 (1-factor Gaussian Cheyette = Hull-White) with constant
   lambda vs the LGM grid with the matching zeta (HW formula, kappa = kappa1): LSM low on
   Cheyette paths within 4 s.e. + the Euler bias bound (measured by step doubling) + bias_tol.
4. Branching: `branch` for LGM reproduces the conditional distribution (mean / variance of
   x(t_j) given x(t_k)) within 4 s.e.; for Cheyette the inner deflated bond is a martingale from
   t_k (E[inv_numeraire(j) P(t_j, T)] = P(t_k, T | state) within 4 s.e. + Euler bias).
5. Regression: on synthetic data with a known polynomial continuation the coefficients are
   recovered to 1e-10 (noise-free); fewer ITM paths than the threshold -> no exercise at that date.
6. Determinism: LSM low and AB upper bit-identical for 1 thread vs all threads.
7. Dominance: on every demo trade LSM low >= max European (within 4 s.e.) and upper >= low.
8. Input validation (`std::invalid_argument` naming the input): exercise time missing from the
   path dates, mismatched path sets, degree < 1, n_outer / n_inner == 0, branch dates not after t_k.
9. Budgets (bench) as in sections 3-4.

**Test-time constraint:** the single-thread suite is at 26 s of the 30 s limit. Phase 4 tests must
use modest path counts (LGM exact paths, e.g. 2^13-2^14 Sobol with replicates, small n_outer /
n_inner) and add at most ~2 s single-threaded. As housekeeping, reduce the Phase 1 test
`SabrMonteCarlo.HaganNormalVolMatchesMcAtOneYearAndDegradesAtLongExpiryHighVolOfVol`
(tests/test_vol_sabr.cpp, 1M + 300k pairs, ~12 s single-thread) to about a quarter of the pairs,
keeping its assertions and updating the s.e. figures in its comments (check the 0.5 bp / wing
bounds still hold with margin and report the new gaps).

## Out of scope
Notice lags, callable range accruals or other exotics, policy iteration / boundary
parametrisation, primal-dual with sub-optimality checks beyond AB, multi-curve, Greeks (Phase 5).
