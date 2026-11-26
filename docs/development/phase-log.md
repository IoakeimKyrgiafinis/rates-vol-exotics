# Phase log

One entry per phase: implementer summary, review findings (High / Medium / Low), what the fix run
changed, and the final build/test state checked by the lead.

## Phase 0: scaffold (2026-11-22)

Role: implementer (mechanical scaffold). Numerical core copied from the companion counterparty-credit-risk project and renamed to `rvx` (Sobol, Brownian
bridge, normal, LM / Nelder-Mead, Gauss-Kronrod, discount curve + par bootstrap, market CSV
loaders, Bachelier, G2++ as a test oracle). The G2++ tests were not copied (they need that
project's simulator); G2++ gets tests in Phase 3 where it is used. 24/24 tests.

## Phase 1: SABR, LM calibration loop, cube (2026-11-23)

Roles: implementer (one decision escalated to the lead), independent reviewer. No fix run: the only Medium was a
one-test gap, added directly by the lead.

**Implementer:** Hagan normal-vol expansion (any beta, shifted; series / alternative-form limits for
K -> F, beta -> 1, zeta -> 0, both xhat branches), lognormal vol, ATM-exact alpha (smallest positive
root of the ATM cubic, bracketed Newton), price, sensitivities + Bartlett delta, bounded LM
calibrator (`AtmExact` default, `Free`; beta fixed, default 0; 4 built-in starts + caller starts;
status / at_bound), SABR cube (bilinear in ATM vol, rho, nu with alpha re-solved; flat
extrapolation; bump helpers), density check, MC validation helper (exact alpha_t, conditional
Bachelier), fixture generator + CSV, demo, bench, bindings, SVG smiles.

**Decision:** acceptance 4's "gap < 0.5 bp" is asserted for |K-F| <= 100 bp only; at +-200 bp the
bound is 0.3 (nu^2 T)^2 sigma_atm (constant set after measuring the nu^3-4 growth; measured gap
0.55-0.60 bp at -200 bp, T = 1, nu = 0.4, MC s.e. 0.02 bp). At T = 10, nu = 0.5 the gap is 10.4 bp.

**Review** (independent __float128 Hagan reference on 11,520 points: max rel. error 1.1e-13;
260k ATM-alpha draws, 0 wrong roots; risk vs Richardson 7e-7; cube, density, MC helper, fixture
reproducibility all confirmed):
- High: none.
- M1 no unit test for the ATM cubic's decreasing-start branch (1 + c0 T < 0). **Fixed**: regression
  test against a long-double brute-force root (beta 0.5, rho 0.95, nu 3, T 20).
- Lows (not fixed, carry forward): acceptance-2 tolerance loose (a 5% error in the nu^2 term
  passes; lognormal vol has no independent reference test); single starts can end in boundary
  local minima reporting Converged (best-of-4 recovers; extreme beta 0.5, T 12.4, rho -0.77,
  nu 0.94 defeats all four at RMSE 1.84 bp); `at_bound` flags only nu < 1.011e-4; `n_starts` counts
  finite fits only and an all-infeasible ATM cubic throws `runtime_error` without a status (Phase 7
  batch loop must catch it); tautological status assertion in test_calib_sabr.cpp:187; density
  tolerance not scaled with h (very fine grids report rounding noise); cube does not check vol > 0
  or that a cell's alpha is the smallest ATM root; MC helper undefined at nu = 0; `AtmExact`
  rejects zero weights.

**Lead check:** build clean, 68/68 tests (0.8 s on 16 threads, ~11 s single-thread),
bench 24-cell calibration 0.8-1.0 ms (budget 50 ms); demo 24/24 Converged, RMSE 0.207-0.325 bp,
ATM error 0, no density violations on the fixture.

## Phase 2: 1-factor LGM, co-terminal calibration, Bermudan grid, path interface (2026-11-23)

Roles: implementer (one escalated decision), independent reviewer (interrupted once and resumed). No separate
fix run: the only Medium was a ~10-line root-finder guard, fixed and regression-tested directly by the lead.

**Implementer:** `FixedLeg` / European / Bermudan swaption trades, LGM model (H with kappa -> 0
series, piecewise-linear zeta, numeraire, ZCB, `LgmZcbCoeffs`), Jamshidian closed form with
safeguarded root, strip calibrator (`StrikeMatched` / `Atm`, Exact / Floored), grid Bermudan
(cubic spline, "KinkSplit" composite Gauss-Legendre cut at the exercise crossing, boundary output),
`RatePaths` interface + exact LGM simulator (pseudo / Sobol + bridge, antithetics, replicates,
thread-count independent), demo, bench, bindings.

**Decisions:** (1) Hull-White equivalence for swaptions checked against the G2++ oracle of the companion counterparty-credit-risk project at
5e-7 relative for |dK| >= 40 bp: the oracle's z-integral (src/model/g2pp.cpp:352) has a ~1e-9
absolute floor as eta -> 0 (2e-4 relative ATM); ZCB equivalence holds to 1e-16 with the test-side
state shift s(t) = -sigma^2 H(t)(e^{kappa t} - 1)/(2 kappa). (2) KinkSplit is the default
quadrature: Gauss-Hermite converges like 1/n at the max() kink (1.4e-6 change per doubling). Spec
corrections accepted: g(x) is not monotone (single sign change), FixedLeg forward with short last
period, strike >= 0.

**Review** (independent Crank-Nicolson PDE Bermudan: <= 6e-7 relative on 10nc1 / 10nc5 / 20nc5
payer / receiver ATM +- 100 bp, kappa -0.05..0.3; Europeans vs long-double integration <= 1e-10;
calibration repricing 1e-13; simulator within 1.4 s.e., bit-identical across threads):
- High: none.
- M1 `LgmSwaptionPricer::boundary` returned an unconverged root silently when h(x) is very steep
  (kappa <= -0.02, H_n sqrt(zeta) >= 9): 20y x 30y quarterly payer, kappa -0.05, zeta 0.005 priced
  -0.063 instead of 0.248. **Fixed**: rtsafe rule (bisect unless the Newton step halves the step
  before last), throw if 200 iterations are exhausted; regression test against independent
  bisection + adaptive integration (reviewer's two repros).
- Lows (not fixed, carry forward): "default grid ~1e-9" holds for 10nc1 only (20nc5 receiver
  ATM-100: 5.5e-7 relative); flat-zeta (Floored) segments ~1.3e-5 relative vs PDE — matters for
  Phase 5/6 bump scenarios; README overclaims "to rounding" for the HW swaption check; calibration
  status `Exact` never checks the residual; KinkSplit quantises n_quad to n_quad / 8 panels;
  `RatePaths` cannot branch sub-paths (Andersen-Broadie nested simulation in Phase 4 needs a
  model-specific path restart); no standard-error helper; strike >= 0 blocks only extreme stress
  strikes.

**Lead check:** 109/109 tests, bench budgets met (calibration 0.03 ms, grid 10nc1 0.35 ms,
simulation 10k x 40 2.8 ms), demo numbers unchanged after the fix (10nc2 ATM payer 512.7 bp,
switch premium 137.5 bp at kappa 0.03; 489.4 -> 545.5 bp for kappa -0.02 -> 0.10).

## Phase 3: 2-factor Cheyette with local-vol skew (2026-11-23)

Roles: implementer (model, simulator, approximate swaption; one escalated decision), a second
implementation pass (calibrator, bench, demo, bindings, README), independent reviewer. No fix run: the
review had no High or Medium.

**Implementer:** Cheyette 2F (r = f(0,t) + x_1 + x_2, y ODE, bond formula, y_bar closed form,
separable vol phi(x) diag(lambda w) Cchol with phi = max(1 + b (x_1 + x_2), phi_min)), Euler
simulator implementing `RatePaths` (exact-linear y update, trapezoid numeraire, pseudo / Sobol +
bridge, replicates, thread-independent), approximate European swaption (frozen gradient, Gaussian
projection beta, Piterbarg skew averaging, displaced diffusion with mirror for b < 0), strip
calibrator (exact ATM lambda bootstrap + Brent on b in [-20, 40], FixedSkew mode), demo, bench,
bindings.

**Decision:** the spec's approximation (expansion at x = 0) was 1-3 bp off the model's own MC at
5y-10y expiries because E^A[x_1 + x_2] ~ -14 bp at 10y. Added annuity-measure centring (spec step
3b): level l(t) = 1 + b mu(t), sigma_S -> sigma_S l, b_S = b beta / l. Worst gap within +-100 bp
fell from 2.6 to 0.95 bp; the MC check of mu agrees to 0.3 bp.

**Review** (own RK4 for y_bar / mean, G2++ state map x = s + (x_G, y_G) to 5e-15, own Euler MC
within 0.11 bp, centring drift re-derived, 36 calibrations equal the argmin of a dense scan on b):
- High: none. Medium: none.
- The +-200 bp approx-vs-MC gap of 1.3-1.7 bp on calibrated strips (lambda 100-160 bp) is the
  Gaussian model's curve-induced skew that the frozen gradient omits (equals approx minus exact
  G2++ at b = 0, linear in lambda), not a defect. The 4-6 bp fit RMSE is the quadratic residual of
  a linear (monotone-skew) smile against SABR curvature (+27.8 bp second difference at 10nc1 1y).
- Lows (carry forward): unit-test +-200 bp band of 1.1 bp only valid for lambda <= ~90 bp and
  tenors <= 10y (scale with ATM vol or add a 120 bp / 15y cell); "price increasing in lambda_k" is
  false for large positive b lambda^2 T (first non-monotone ~145 bp at b = 40, 20y) — wording
  softened in header and README by the lead, NoRoot stays honest; b unidentified on a flat
  smile (reports Converged); README "ATM repriced exactly" holds for the approximation only (model
  MC ATM differs by 0.05-0.31 bp, up to 0.65 bp at b = 25); optional Hessian term for the
  curve-induced skew.
- Single-thread suite is 26 s of the 30 s limit (SABR MC test 11.9 s, Cheyette 12.6 s): Phase 4
  must add little single-thread time or trim existing MC tests.

**Lead check:** 140/140 tests, bench budgets met (simulation 10k x 10y 22 ms, approx
swaption 5-9 us, 10nc1 calibration 7.5 ms). Demo: b = -9.6 / -9.9 / -10.1 for 10nc1 / 10nc2 /
20nc5, fit RMSE 6.5 / 5.8 / 4.3 bp (9.3 / 9.0 / 8.6 at b = 0); LGM wing RMS error 9.4-10.0 bp vs
Cheyette MC 4.3-6.5 bp against SABR.

## Phase 4: Longstaff-Schwartz Bermudan engine, Andersen-Broadie upper bound (2026-11-24)

Roles: implementer, independent reviewer (resumed once after an interruption), separate fix pass
(resumed once after a restart).

**Implementer:** `PathGenerator` (LGM exact / Cheyette Euler) with `branch` from (k, p) and relative
numeraire, seeded by (seed, k, p); LSM engine (ITM regression on standardised {1, S, S^2, S^3}
[+ short rate, S r for 2F], ColPivQR, frozen rule on an independent pricing set, in-sample as
diagnostic, exercise diagnostics, critical swap rate); AB upper bound (nested at every node,
control variate L_0); demo, bench, bindings. RatePaths unchanged (friend declarations only).
Housekeeping: SABR MC test trimmed to 250k / 75k pairs (assertions unchanged; single-thread suite
26 s -> 13.4 s). Accepted deviations: regression target is the time-t_k value of future cash
flows; AB nested at exercise nodes too; AB tested on a subset of cells for test time.

**Review** (own LSM on identical paths agrees to 1e-15; own AB within 1.7 s.e., gap falling with
n_inner; Cheyette branching tower test; 1F Gaussian Cheyette vs exact LGM grid within the Euler
bias):
- High: none.
- M1 `low_se` excludes exercise-rule noise; one Sobol 2^15 regression seed gave -1.13% vs the grid
  with s.e. 0.067%. **Fix run:** diagnosed as estimator fragility, not a defect (no rank /
  extrapolation / Sobol issue; one far-tail regression path, S 5.5 ITM-sd out with realised value
  ~5x the fit, carries the cubic; removing it restores -0.03%; pseudo-random 2^15 shows the same,
  2^17 Sobol 0/120 outliers). Added `lsm_price_rule_replicated` (i.i.d. regression + pricing sets
  per rule, s.e. = sd / sqrt(n_rules)); `low_se` documented as pricing noise only. Demo LGM rows
  use 8 rules: worst |low / grid - 1| 0.46% -> 0.16%. **Decision (lead):** no robust
  regression (trimming / Huber bias the right-skewed continuation); later phases use >= 2^17
  regression paths, the replicated s.e. and the AB gap as the check, and a fixed rule across bumps.
- Doc fixes in the same run: Euler bias is +0.10..+0.50% for 20nc5 at 24 steps/y (upward); AB
  gap >= 0 asserted exactly (pathwise by telescoping).
- Item 5 verdict (model effect, not a bug): calibrated 2F Cheyette prices Bermudans below LGM
  because it RAISES the inter-temporal correlation of co-terminal swap rates (10nc5 0.838 vs 0.823
  for 1F; 10nc2 0.726 vs 0.705), lowering the switch value; LGM kappa 0.003 reproduces the
  deficit; skew contributes < 1%; engine choices (basis, paths, steps) move it < 0.2%. At ATM
  (equal Europeans within 1.5 bp) the 2F Bermudan is 1.5-4.3% lower; off-ATM rows mix in a
  European mismatch (single skew vs StrikeMatched LGM). Phase 6 must compare at equal Europeans.
- Lows (carry forward): 8-replicate s.e. has 7 d.o.f. (4-s.e. thresholds loose by t7);
  pricing_replicates must match the simulator's rqmc_replicates (unchecked); no Cheyette AB test
  against an exact reference (reviewer probe: 12 trades upper >= grid); Cheyette 1F test covers
  5nc1 ATM only; branch() uses the model in `outer`, not the generator's (type checked only).

**Lead check:** 161/161 tests (3.3 s all threads, 13.7 s single-thread), bench budgets met
(LSM LGM 43 ms, Cheyette 188 ms, AB LGM 21 ms); demo ~37 s.

## Phase 5: rates and vol risk (2026-11-24)

Roles: implementer (resumed three times after network errors; one escalated decision),
independent reviewer, separate fix pass.

**Implementer:** `MarketState` with pillar / parallel curve bumps and smile dynamics (StickyAtm
default, SabrBackbone, StickyStrike refit with an ATM anchor quote at the new forward; fallback to
StickyAtm on refit failure), `rebase_cube` (cube unchanged), pricers behind one interface (SABR
European, LGM Bermudan with `Recalibrate::Yes/No`, Cheyette Bermudan with CRN and the base LSM
rule frozen from 2^17 regression paths), risk engine (bucketed / parallel DV01, gamma, bucketed /
parallel vega, rho / nu matrices, dynamics deltas, held-zeta DV01 and gamma, book aggregation,
OpenMP over scenarios, four CSVs), demo, plots, bench, binding.

**Decision:** `-ffp-contract=off` added as a PUBLIC compile option of `rvx`: alignment-dependent
FMA contraction on vectorised vs scalar paths of the `LgmSwaptionPricer` loops made repeated LGM
calibrations differ in the last ulps (137-280 of ~300), amplified by machine-precision Brent; with
the flag 0 of 600 differ, out-of-stencil vega is exactly 0, risk reports are bitwise identical
across thread counts. Earlier results moved only at solver-tolerance level (largest 3.5e-7 on a
Brent-fitted b); `test_model_cheyette.cpp:140` relaxed from DOUBLE_EQ to 2e-16 (it passed only via
FMA). Benchmarks 3-8% slower.

**Review** (own re-bootstrap DV01s exact; deltas under all three dynamics to 2e-13 incl. an own
StickyStrike refit; own cell bump + LGM recalibration + grid vega equal on all 24 cells of three
Bermudans; rho / nu vs own FD 5e-12; recalibrated vs held DV01 reproduced; CRN / frozen rule and
thread determinism confirmed; no floored LGM cell in 552 scenario calibrations):
- High: none.
- M1 rho / nu bumps outside the SABR domain (|rho +- h| >= 1, nu - h < 0) threw and aborted the
  whole run, even for cells the trade never touches. **Fixed**: per-cell feasibility, one-sided
  difference on the feasible side, `Skipped` (NaN) when neither side fits, `SabrBumpKind` per cell
  in the report and in risk_sabr.csv; regression tests with the reviewer's repro.
- Also fixed: s.e. from a single replicate is NaN (was 0); DV01 convention documented
  ((V(+1bp) - V(-1bp)) / 2 per 1 bp par bump, payers positive), `has_held` column; demo cleanup.
- Lows (carry forward): floored LGM calibrations not counted in `RiskReport`; Cheyette risk test 8
  allows ~16% of DV01 (estimator unbiased, s.e. honest across seeds); Cheyette CRN noise grows
  like h^-0.56, bumps below 1 bp unusable; `MarketState` does not check cell forwards against the
  curve; bindings do not export bump kinds.
- Single-thread suite ~30 s on the current machine, but the Phase 4 code measures the same there
  (machine load, not Phase 5; Phase 5 adds ~1.5 s).

**Lead check:** 183/183 tests, bench budgets met (book risk 40-63 ms for 181 scenarios,
Cheyette 10nc2 DV01 + vega 0.75-1.2 s). Demo: book DV01 157,697 / bp (buckets - parallel -2.97),
parallel vega 60,474; 10nc2 DV01 28,343 recalibrated vs 25,700 held zeta; StickyStrike moves
Bermudan deltas -5..+11%; Cheyette 10nc2 DV01 27,579 +- 1,158 vs LGM 28,343.

## Phase 6: Model uncertainty, reserve sizing and desk limits (2026-11-24)

**Built** (`rvx/reserve/`): model set (SABR floor, LGM kappa band / grid / Atm, Cheyette rho x kappa2
grid + FixedSkew), market-implied kappa from the cube's non-co-terminal 1y / 2y tenors with an
admissible band, equal-European normalisation V_norm = SABR European floor + switch premium,
conservative-side reserve + 2 s.e. buffer, half-range / raw / netted alternatives, attribution,
model-risk score and structure / book limits, stress scenarios, delta sensitivity; `rvx_reserve_demo`
(about 5 min on all threads, `--quick` smoke mode), `python/run_reserve_report.py`.

**Review** (kappa*, adjusted Bermudans, reserve arithmetic incl. the netted figure, scores and
stress P&L reproduced independently; thread determinism confirmed):
- High: none.
- M1 the reserve was set (81%) by the Cheyette rho -0.9 / kappa2 0.3 corner, which misprices the
  cube's secondary set by 9-16 bp (MC-confirmed) against 1-2 bp for LGM at kappa*. **Fixed**: one
  secondary-fit admissibility rule for every family, RMSE <= best clean variant + delta, delta
  shared with the kappa band (0.5 bp); rejected Cheyette variants are not priced; desk model and
  single-exercise trades exempt; structure table now uses the full grid; delta sensitivity CSV.
- M2 the kappa fit calibrated the strip at the trade strike, so kappa* absorbed the smile
  (10nc5 + 100: 0.0723 vs 0.0438 ATM). **Fixed**: Atm-mode fit by default (StrikeMatched
  selectable); desk stays StrikeMatched at the trade strike with kappa*; scan-edge / open-band flags.
- Also fixed: stress CSV `model_set` column and a full-set base row.
- Decisions: LGM variants are scored with the kappa fit's Atm metric (own StrikeMatched RMSE
  reported as `secondary_rmse_own_bp`); single-exercise trades exempt from the rule.
- Lows (carry forward): stress prices only the default Cheyette variant (spec section 6), which
  the rule rejects on all three Bermudans, so the stress reserve is LGM-only on this book (option:
  price the base-admitted variants, ~3-4 min more); no admitted Cheyette variant has an AB-gap
  check; LGM grid vs closed-form ~1e-3 residual on Europeans; the reserve depends on delta and the
  choice of secondary set (documented).

**Lead check:** 223/223 tests (5.9 s all threads, 28.3 s single). Demo: kappa* 10nc2 /
20nc5 / 10nc5+100 = 0.0357 / 0.0271 / 0.0438; reserves 64,885 / 67,971 / 10,936; book 143,792
(first version 626,756), netted 30,581; attribution kappa 73% / factor 24% / MC 2.8%; delta
sensitivity book 143,792 / 293,453 / 551,963 at 0.5 / 2 / 5 bp; no score above 2 bp vol.

## Phase 7: Real data — Eris SOFR curve, DTCC swaption smiles, reserve on a real cube (2026-11-25)

**Built**: `python/rvx_data/` (Eris / DTCC pipeline of the companion counterparty-credit-risk project copied, stdlib Bachelier inversion,
`--offline`, all-moneyness stage, ACT/360 -> model-convention conversion K' = cK, sigma' = c sigma,
c = 365/360, g5 repeat-block collapse, g3b doubled-straddle drop, seed_cache from another checkout's cache);
committed derived inputs `market/real/` (SOFR par curve 2026-11-20, cleaned trades 20d / 5d);
`ParCurveQuotes::coupon_freq` (`# coupon_freq:` directive, precedence with MarketStateOptions);
`rvx/market/swaption_trades.hpp`; `rvx/calib/sabr_surface_fit.hpp` (pooled smile rho(T), nu(T)
with per-cell ATM, Huber LM, multi-start, gap fill with `FillRule {Spec, Nearest, Idw}`, data
support, fit statistics); `rvx_real_reserve_demo` (~100 s), `python/run_real_report.py`.

**Implementation decisions**: day-count conversion (raw forward was 6 bp off, below-intrinsic
share fell 29% -> 15%); repeat prints merged on (date, expiry, maturity, strike, type) with premium
within 3e-4 relative, notional summed; LM was already generic (optimize.hpp), spec premise wrong.

**Review** (curve, conversion, g5, data support, reserves and verdict arithmetic reproduced;
outputs byte-identical across threads and reruns; Phase 1-6 outputs unchanged):
- H1 the pooled fit stopped in a local minimum (gamma on its bound; 5d result flipped). **Fixed**:
  13-start grid, best cost kept, second minimum reported.
- M1 "22 bp RMSE" was outlier-dominated, incl. straddles reported with the full premium per leg
  (doubled when summed). **Fixed**: g3b drops straddles at 1.6-2.5x the cell vanilla vol; fit
  statistics (median, p90, gross-print SSE share, flat-ATM baseline) reported.
- M2 gap fill flat along tenor in single-observed rows; kappa* of low-support strips fill-dependent.
  **Fixed**: spec fill (pass 1 tenor in rows >= 2 observed, pass 2 expiry, pass 3 degenerate
  tenor), Nearest / Idw alternatives, fill-sensitivity table; verdict basis decided before
  rerun: support >= 20% and kappa* inside the spec band under both alternatives.
- Lows fixed: 5d verdicts, (c) note in the table, below-intrinsic bias and node-distance caveats,
  test comment. Carried forward: stress prices only the default Cheyette variant (rejected on all
  real Bermudans); the 3m x 20y cell rests on one 150m print; 5d window cannot identify the smile
  (all starts at gamma bound).

**Lead check:** 256/256 tests (17.1 s single-thread), 80 Python tests. 20d: 537 trades,
27 of 48 cells observed, pooled rho0 -0.077 rho1 0.078 nu0 0.661 gamma 0.556 (11 of 13 starts),
median |res| 5.3 bp, RMSE 17.3 (11.8 without 13 gross prints) vs flat-ATM 18.4. Book reserve
136,751 sum / 53,540 netted; kappa 87% of it. Only 5nc1 passes the verdict basis: (a) kappa
dominates held, (b) Cheyette variants rejected held, (c) not held (fails on synthetic too),
(d) netting held (61%); 10nc2 / 20nc5 fill-dependent, 10nc5 3% support; 5d not testable.
