# Phase 6: Model uncertainty, reserve sizing and desk limits

Read `docs/development/PLAN.md` (conventions), `docs/development/phase-log.md` (all entries; in particular Phase 4's item-5
verdict — calibrated 2F Cheyette prices Bermudans below LGM because it raises the inter-temporal
correlation of co-terminal swap rates; compare models **at equal Europeans** — and Phase 4/5's MC
rules: >= 2^17 regression paths, rule-replicated s.e., AB gap as the check), then the APIs:
`rvx/risk/{market_state,pricer,risk_engine}.hpp`, `rvx/calib/{lgm,cheyette}_calibrator.hpp`,
`rvx/model/{lgm_swaption,lgm_bermudan}.hpp`, `rvx/mc/{lsm,lsm_upper,path_generator}.hpp`,
`rvx/vol/sabr_cube.hpp`, `rvx/trade/swaption.hpp`.

## Goal
Answer the project's question: **how far apart are 1-factor LGM, 2-factor Cheyette and
SABR-normal on a Bermudan / European book, how much of that is the unobservable switch-option
dynamics rather than smile calibration error, and what model reserve and desk limits does it
justify?**

## 1. Model set: `rvx/reserve/model_set.hpp`
A model variant = (name, family, parameters, calibration choice). Families:
- `SabrEuropean`: Europeans priced on the cube (the market mark). For a Bermudan it gives only the
  **European floor** = max over exercise dates of the co-terminal European at the Bermudan strike,
  priced on the cube.
- `Lgm`: StrikeMatched calibration (default), kappa in a grid (default {-0.02, 0, 0.01, 0.03,
  0.05, 0.10}); plus one `Atm`-calibrated variant at the desk kappa. Grid Bermudan pricing.
- `Cheyette`: Phase 3 calibration (b fitted) over rho in {-0.9, -0.6, -0.3} x kappa2 in
  {0.3, 0.6, 1.0} (kappa1 0.03, c 0.8), plus `FixedSkew` b = 0 at the defaults. LSM pricing with
  `lsm_price_rule_replicated` (>= 2^17 regression paths, n_rules >= 4, Sobol pricing replicates),
  24 steps / year; AB upper bound for the default variant only (cost).
- Desk (reference) model, configurable: default LGM StrikeMatched, kappa = the market-implied
  kappa of section 2 (rounded to the grid is not required; use the fitted value).

## 2. Market-implied mean reversion: `rvx/reserve/kappa_implied.hpp`
kappa is not identified by the co-terminal strip. Fit it to the cube's **non-co-terminal**
swaptions: for a Bermudan, calibrate LGM to its co-terminal strip for each kappa on a fine grid
(e.g. -0.05..0.20 step 0.005, then golden-section refinement), price a secondary set of
Europeans inside the strip's expiry range with tenors other than the co-terminal ones (default:
the cube's 1y and 2y tenor columns at the strip expiries, at the forward), and minimise the RMSE
in normal-vol bp against the cube. Report kappa*, RMSE(kappa*), the RMSE curve, and the
**admissible kappa band** = {kappa : RMSE(kappa) <= RMSE(kappa*) + delta}, delta configurable
(default 0.5 bp). The band, not only the LGM grid of section 1, drives the LGM part of the reserve
(the section 1 grid is reported for reference).

## 3. Valuation and normalisation: `rvx/reserve/divergence.hpp`
For each trade and variant: price, s.e. (MC), the variant's own max co-terminal European, switch
premium = Bermudan - own max European, and the **equal-European (normalised) value**
  V_norm = SABR European floor + (variant switch premium),
which removes each model's smile-calibration error on the Europeans and leaves the
switch-option (inter-temporal correlation / mean reversion) uncertainty. Report both raw and
normalised divergence vs the desk model: absolute (price units, bp of notional), relative, and
**vega-normalised** (divergence / desk-model parallel vega from the Phase 5 engine, in bp of
normal vol). Europeans: raw divergence of each model's European price vs the cube (LGM
StrikeMatched reprices its own strike exactly; Cheyette at off-ATM strikes does not).
- Admissibility: a variant is admissible for a trade if its calibration status is clean (LGM all
  Exact; Cheyette Converged, no NoRoot expiry, not at a b bound) and, for MC, the AB gap (when
  computed) is < 1% of the price. Inadmissible variants are reported with the reason and excluded
  from the reserve.

## 4. Reserve: `rvx/reserve/reserve.hpp`
Per trade, from the admissible normalised values (signed quantity q):
- Conservative-side reserve: long (q > 0): max(0, V_desk - min_v V_norm,v); short: max(0,
  max_v V_norm,v - V_desk); times |q|. Add an MC buffer k_se x s.e. of the extreme variant
  (default k_se = 2).
- Also report the half-range (max - min) / 2 and the raw (un-normalised) reserve for comparison.
- Book reserve = sum of trade reserves (no netting across trades — state it; also report the
  netted alternative: book value range across variants applied jointly, so the user sees the
  diversification).
- Attribution: share of each trade's reserve from (a) kappa band (LGM), (b) factor structure /
  skew (Cheyette grid), (c) calibration choice (StrikeMatched vs Atm), (d) MC noise.

## 5. Desk limits: `rvx/reserve/limits.hpp`
Turn the divergence into limits a desk can monitor:
- Per-trade model-risk score = normalised reserve / |desk vega| in bp of vol; flag above a
  threshold (default 2 bp vol).
- Structure limits: a table of reserve per unit notional by (final maturity, lockout) from a
  grid of Bermudans (e.g. maturities {5, 10, 15, 20} x lockouts {1, 2, 5} where valid, ATM payer
  and receiver), from which a maximum notional per structure follows for a given reserve budget
  (configurable, e.g. 1m); output as CSV.
- Book limits: reserve / book PV, reserve / book parallel vega (vol bp), and the share of the book
  reserve in the largest 3 trades (concentration).

## 6. Stress tests: `rvx/reserve/stress.hpp`
Revalue the book under the desk model and recompute the reserve under scenarios: parallel ATM vol
+-20 bp; smile stress nu x {0.5, 1.5} and rho +-0.2 (clipped inside (-0.99, 0.99)) on every
cell with ATM kept; curve steepener / flattener (+-25 bp at 2y, -+25 bp at 30y, linear in
between on par quotes); kappa band shifted by +-0.02. Report the book P&L under the desk model,
the reserve, and whether the model ordering (which variant is min / max) changes.
Cost control: stresses reuse the Cheyette grid only for the default variant; the LGM band is
full.

## 7. Demo and report
`rvx_reserve_demo`: fixture curve + cube; book = the Phase 5 demo book plus the structure-limit
grid of section 5 (the grid is not in the book, used for the limit table only). Writes
`results/reserve_models.csv` (trade x variant: raw, normalised, switch premium, s.e., admissible,
reason), `results/reserve_trades.csv` (per trade reserve, half-range, raw reserve, attribution,
score), `results/reserve_limits.csv`, `results/reserve_stress.csv`,
`results/kappa_implied.csv` (RMSE curve and band per Bermudan). `python/run_reserve_report.py`
(stdlib) writes `results/reserve_report.md` and SVGs (divergence by variant per trade, kappa RMSE
curves with the band, reserve by structure). Write-up (now `docs/results.md`): Phase 6 section with the answer to the
project question in plain numbers (raw vs normalised divergence, kappa band, reserve per trade
and book, limits, stress results), and the caveats.
Runtime: the demo may take several minutes on all threads; print progress; must be deterministic.

## Acceptance tests
1. Single-exercise "Bermudan": V_norm equals the SABR European for every variant exactly
   (switch premium 0 up to MC s.e. for Cheyette; exactly for LGM grid), so the normalised reserve
   is 0 (LGM) / within k_se s.e. (Cheyette).
2. Reserve arithmetic on synthetic variant values: long / short sides, zero quantity,
   inadmissible variants excluded, MC buffer, half-range, book sum vs netted alternative.
3. kappa-implied recovery: a cube whose secondary-set vols are generated by an LGM with known
   kappa (and co-terminal vols from the same model) gives kappa* within 1e-4 and RMSE ~ 0; the
   band shrinks to a point as delta -> 0.
4. Normalisation identity: V_norm - V_desk,norm equals the difference of switch premia exactly.
5. Vega-normalised score = reserve / |vega| / 1 bp using the Phase 5 engine's vega (independent
   recomputation in the test).
6. Stress scenarios: parallel +20 bp moves every cell's ATM vol by exactly 20 bp; smile stress
   keeps ATM vols; steepener moves par quotes by the stated linear profile.
7. Monotonicity check (LGM, cheap): normalised value of a 10nc2 ATM payer increases with kappa
   across the band (the Phase 2 kappa effect).
8. Determinism: reports bit-identical for 1 thread vs all threads (use small path counts).
9. Validation: empty model set, no admissible variant for a trade (reserve undefined -> flagged,
   not 0), bad thresholds.
Test-time: add <= ~3 s single-thread; MC-heavy checks belong in the demo, not the tests.

## Out of scope
Real data (Phase 7), stochastic-vol Cheyette, model-parameter calibration beyond kappa-implied,
regulatory prudent-valuation (AVA) formulae — the reserve is a desk reserve, document the
difference in one sentence.
