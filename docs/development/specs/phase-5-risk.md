# Phase 5: Rates and vol risk (DV01, gamma, bucketed vega, SABR parameter risk)

Read `docs/development/PLAN.md` (conventions), `docs/development/phase-log.md` (Phases 1-4: decisions and Lows; in
particular the Phase 2 flat-zeta accuracy note and the Phase 4 rules for MC risk), then the APIs:
`rvx/curve/discount_curve.hpp` (`bootstrap_par_curve`), `rvx/market/market_data.hpp`,
`rvx/vol/sabr_cube.hpp` (`SabrCube`, `bumped_atm_vol / bumped_rho / bumped_nu`), `rvx/vol/sabr_risk.hpp`,
`rvx/calib/{sabr,lgm,cheyette}_calibrator.hpp`, `rvx/model/{lgm_swaption,lgm_bermudan}.hpp`,
`rvx/mc/{lsm,path_generator}.hpp` (`LsmRule`, frozen rules), `rvx/trade/swaption.hpp`.

## Goal
A bump-and-revalue risk engine that runs the full chain par curve -> discount curve -> SABR cube
-> model calibration -> price, and reports for a book of European and Bermudan swaptions:
bucketed DV01 per curve pillar, parallel DV01 and gamma, vega bucketed on the swaption expiry x
tenor grid, SABR rho / nu risk per cell, and the effect of the smile-dynamics assumption
(sticky ATM / SABR backbone / sticky strike) on delta. LGM grid pricing gives noise-free model
risk; Cheyette risk uses common random numbers and a frozen exercise rule.

## 1. Market state and scenarios: `rvx/risk/market_state.hpp`
- `MarketState { ParCurveQuotes par; SabrCube cube; SmileDynamics dynamics; }` with
  `curve()`; building a state from par quotes bootstraps the curve.
- Curve scenarios: `bump_pillar(i, h)` (one par quote +h, re-bootstrap), `bump_parallel(h)`.
  After a curve bump the cube is rebuilt on the new curve according to `SmileDynamics`:
  - `StickyAtm` (default): every cell keeps its ATM normal vol, rho and nu; alpha is re-solved at
    the new forward (the smile moves with the forward, ATM vol unchanged).
  - `SabrBackbone`: every cell keeps (alpha, beta, rho, nu); the ATM vol moves along the SABR
    backbone (for beta = 0 the ATM vol changes only through the nu / rho terms).
  - `StickyStrike`: the normal vol at each absolute strike is kept: each cell is refitted
    (`AtmExact` SABR, beta as in the base cube) to the base cube's vols at the base absolute
    strikes F_old + {-200..+200} bp (the Phase 1 fixture offsets) evaluated at the new forward;
    report the refit RMSE.
  Add the needed cube constructor / factory (`SabrCube::rebased(new_curve, dynamics, ...)` or a
  free function); do not change existing cube behaviour.
- Vol scenarios: cell ATM vol +h, all-cells ATM vol +h (parallel vega), cell rho +h, cell nu +h
  (existing bump helpers; parallel by applying to every cell).
- Bump sizes (configurable): curve 1 bp (central differences, +-h), gamma 10 bp parallel; vol 1 bp
  normal (central); rho 0.01; nu 0.01. Risk is reported per 1 bp (DV01, vega) and per 0.01
  (rho, nu), in price units (notional x bp of notional in reports).

## 2. Pricers behind one interface: `rvx/risk/pricer.hpp`
`class BookPricer { virtual double price(const Trade&, const MarketState&) const = 0; }` with:
- `SabrEuropeanPricer`: European swaption from the cube (Bachelier on the cube vol at the strike).
- `LgmBermudanPricer`: calibrate LGM (StrikeMatched by default, kappa fixed, option to recalibrate
  or keep the base zeta: `Recalibrate::Yes / No`) and price on the grid. Also prices a European
  (calibrated to itself; the model then reproduces the cube price by construction).
- `CheyetteBermudanPricer`: calibrate Cheyette (Phase 3 defaults, b refitted or fixed) and price
  by LSM with **common random numbers** (same seeds for every scenario) and the **base exercise
  rule frozen** (computed once on the base scenario with >= 2^17 regression paths, then applied
  to each scenario's pricing paths); pricing paths Sobol with replicates. The frozen-rule
  derivative is the pathwise-consistent estimator (rule optimality makes first-order rule changes
  irrelevant); document it.
- `Trade` = `std::variant<EuropeanSwaption, BermudanSwaption>`; `Book` = list of (trade id,
  trade, signed quantity, pricer choice). Book risk = sum of quantity x trade risk.

## 3. Risk engine: `rvx/risk/risk_engine.hpp`
For each trade (and the book):
- Bucketed DV01 per par pillar (central), parallel DV01, sum of buckets minus parallel (should be
  small: second order + interpolation; report), parallel gamma (+-10 bp).
- Bucketed vega matrix (expiry x tenor, central 1 bp), parallel vega, sum minus parallel.
- Rho and nu risk matrices (per cell, ATM vol kept).
- Delta under the three smile dynamics (parallel, 1 bp central) side by side.
- For LGM Bermudans: DV01 and vega with recalibration and with zeta held (model sensitivity vs
  market sensitivity), so the desk sees how much of the risk is the calibration chain.
- Outputs: `RiskReport` struct; CSV writers: `risk_dv01.csv` (trade x pillar), `risk_vega.csv`
  (trade x expiry x tenor), `risk_sabr.csv` (trade x cell x {rho, nu}), `risk_summary.csv`
  (per trade: price, parallel DV01, gamma, parallel vega, sums vs parallels, dynamics deltas).
- Parallelism: OpenMP over scenarios (each scenario independent); results deterministic.
- Budget: full LGM / SABR risk of the demo book (section 4) < 3 s on all threads; Cheyette parallel
  DV01 + parallel vega for one Bermudan < 10 s.

## 4. Demo, plots
`rvx_risk_demo`: fixture curve + cube; book:
- Europeans (SABR): long 5y10y payer ATM, short 2y10y receiver ATM-50 bp, long 10y10y payer
  ATM+100 bp; notional 100m each.
- Bermudans (LGM, kappa 0.03, StrikeMatched): long 10nc2 payer ATM, short 20nc5 receiver ATM,
  long 10nc5 payer ATM+100 bp; 100m each.
- Cheyette check on the 10nc2 payer ATM: parallel DV01, gamma and parallel vega under LSM (CRN,
  frozen rule) next to LGM.
Writes the four CSVs; `python/plot_risk.py` (stdlib SVG): vega heatmap per Bermudan and for the
book, DV01 bar chart by pillar. Write-up (now `docs/results.md`): Phase 5 section with the book's risk profile, where the
Bermudan vega sits on the grid (co-terminal diagonal), recalibration vs held-zeta DV01, sticky
dynamics comparison, and Cheyette vs LGM risk.

## Acceptance tests
1. ATM European at a grid node, `StickyAtm`, rho / nu unchanged: bucketed vega is entirely in that
   cell and equals annuity x Bachelier vega x 1 bp to 1e-8 relative (dsigma(K = F)/dsigma_ATM = 1).
   Off-node: the bucket vegas are the bilinear weights x the node-equivalent vega to 1e-6.
2. European rho / nu risk equals an independent finite difference of the SABR formula with alpha
   re-solved to keep the ATM vol (written in the test from `sabr_normal_vol` and `sabr_atm_alpha`)
   to 1e-6 relative.
3. Delta regimes for a European: `StickyAtm` ATM delta = annuity-aware closed form you derive in
   the test (Bachelier delta with vol fixed, plus the annuity / forward dependence on the curve,
   computed independently from bumped curves); `SabrBackbone` delta - `StickyAtm` delta equals
   the vega x d sigma_ATM / dF along the backbone implied by the formula (to 1e-5 relative);
   `StickyStrike` at K = F_old reproduces the base vol at the old ATM strike.
4. LGM European consistency: a European priced by `LgmBermudanPricer` (calibrated to itself,
   Recalibrate::Yes) has DV01 and bucketed vega equal to `SabrEuropeanPricer`'s to 1e-6 relative.
5. Additivity: sum of bucketed DV01 vs parallel DV01 within the second-order bound
   0.5 x |gamma per bp^2| x h x n_pillars (state it), same for vega; book risk = sum of
   quantity x trade risk exactly.
6. Central-difference accuracy: halving h changes DV01 / vega by O(h^2) (show the ratio ~4 on
   an LGM Bermudan).
7. LGM Bermudan vega lives on the co-terminal strip: cells not touched by the strip's
   interpolation stencil have |vega| < 1e-10 x notional.
8. Cheyette frozen-rule risk: with b = 0, c = 0 (1-factor Gaussian Cheyette) and lambda fixed
   (no recalibration), the parallel DV01 of a 10nc2 Bermudan via LSM (CRN + frozen rule) agrees
   with the LGM grid DV01 of the equivalent zeta (held) within 4 s.e. + stated Euler / rule bias
   bounds; the CRN s.e. of the DV01 is < 5% of its value (shows the noise control works). Keep it
   cheap (single-thread suite now ~14 s; add <= ~4 s).
9. Determinism: risk reports bit-identical for 1 thread vs all threads.
10. Validation: bad pillar index, h <= 0, unknown cell, StickyStrike refit failure reported
    (status), book with zero quantity allowed.
11. Budgets (bench) as in section 3.

## Out of scope
Multi-curve (OIS/SOFR basis), vanna/volga cross gammas beyond parallel gamma, AAD, P&L explain,
real-data risk (Phase 7), Cheyette full bucketed risk in tests (demo only if affordable).
