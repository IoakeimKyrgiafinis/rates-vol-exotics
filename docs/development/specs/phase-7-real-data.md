# Phase 7 (optional): Real data — Eris SOFR curve, DTCC swaption smiles, reserve study on a real cube

Read `docs/development/PLAN.md` (conventions; raw downloads live in `data/`, gitignored), `docs/development/phase-log.md`
(all entries, in particular Phase 6: the secondary-fit rule, the kappa band, the McCache, and its
Lows), then the APIs: `rvx/curve/discount_curve.hpp` (`bootstrap_par_curve`, `coupon_freq`),
`rvx/market/market_data.hpp`, `rvx/vol/{sabr,sabr_cube}.hpp`, `rvx/calib/sabr_calibrator.hpp`
(LM), `rvx/risk/market_state.hpp`, `rvx/reserve/*.hpp`, `examples/reserve_demo.cpp`.

The data pipeline already exists in the companion counterparty-credit-risk project (a separate checkout):
`python/ccr_download.py`, `python/eris_curve.py`, `python/dtcc_swaptions.py` (its docstring
documents the real DTCC layout and every filter step), their tests `python/tests/test_*.py` and
fixtures (`python/tests/fixtures/dtcc_sample.csv`, `tests/fixtures/eris_sample.csv`). Its cache
already holds the raw files: `data/eris/Eris_2026xxxx_EOD_DiscountFactors_SOFR.csv` up to
2026-11-20 and `data/dtcc/CFTC_CUMULATIVE_RATES_2026_10_26 .. 2026_11_20.{zip,csv}`.
Never write into the companion project's folder; read from it only.

## Data findings that shape this phase (lead's survey, 2026-11-24)
The companion project's cleaned output for 20 business days ending 2026-11-20 has 797 trades (363
receivers, 305 payers, 129 straddles), all moneyness. Cells with >= 8 trades: 21 of the
(expiry {0.25..10} x tenor {1,2,5,10,20,30}) grid; the best are 1y10y (44), 1y30y (44),
3m10y (30), 1y1y (24), 1y5y (21); moneyness spans about -150 .. +150 bp, and only 0-12 trades per
cell lie beyond 50 bp. Expiries 7y are empty and 10y has one cell (10y10y, 9 trades).
**Consequence: per-cell SABR smiles are not identifiable from this data; the smile parameters
must be pooled across cells, the ATM level is fitted per observed cell, and most of the cube that
long Bermudans need is filled, not observed.** The phase must report this honestly rather than
hide it.

## 1. Data pipeline: `python/rvx_data/` (stdlib only)
- Copy `ccr_download.py`, `eris_curve.py`, `dtcc_swaptions.py` and their Python tests and fixtures
  into `python/rvx_data/` (and `python/rvx_data/tests/`), renamed `rvx_download.py`, ...; keep the
  logic and the docstrings (they document the real layouts), change only: the data directory
  (this repo's `data/`), the import names, and the implied-vol call (use the `rvx` binding
  `bachelier_*` / an implied normal vol function — add `implied_normal_vol` to the bindings if
  missing — or a stdlib bisection on the Bachelier price; state which). Same network rules as
  the companion project: only the hosts files.erisfutures.com and pddata.dtcc.com, generic User-Agent, >= 1 s
  between requests, cached files never re-downloaded.
- `python/rvx_data/seed_cache.py`: copies the cached raw files from the companion project's `data/eris` and
  `data/dtcc` into this repo's `data/` (the source folder is a required `--source` argument; read-only on the
  source; skip existing files) so no
  download is needed for the 2026-11-20 run.
- New stage, no ATM filter: the cleaned trade file keeps **all moneyness within +-200 bp**
  (configurable) and every trade's own expiry (years), underlying tenor (years), strike, forward
  (its execution day's Eris curve), annuity, normal vol, notional, option type (payer / receiver /
  STRADDLE), execution date. Pooling window: 20 business days ending 2026-11-20 (default), and a
  5-day variant for the sensitivity in section 5.
- Committed derived inputs (public DTCC dissemination and Eris EOD files; derived numbers may be
  committed, raw files may not): `market/real/sofr_par_2026-11-20.csv` (section 2) and
  `market/real/swaption_trades_2026-11-20_{20d,5d}.csv` (the cleaned trades, a few hundred rows).
  Each has a header comment with source, date, window and the filter counts. Nothing under `data/`
  is committed.
- Python tests: the copied companion-project tests pass under the new names (`python -m unittest`).

## 2. Real curve
- Eris DFs of 2026-11-20 -> annual-fixed single-curve SOFR par swap rates at the pillars
  {1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 30} y plus money-market points {1m, 3m, 6m} from the
  DFs -> `market/real/sofr_par_2026-11-20.csv` in the `load_par_curve_csv` format ->
  `bootstrap_par_curve(..., coupon_freq = 1)`. If `ParCurveQuotes` / `MarketState` cannot carry
  the coupon frequency, add a field (default 2, existing behaviour unchanged) and report it.
- Check and report: max |zero rate (bootstrapped) - zero rate (Eris)| over 0.5..30y in bp
  (target < 0.5 bp at the pillars; state the between-pillar interpolation difference), and the
  1/2/5/10/30y par rates.

## 3. Pooled SABR surface fit and gap filling: `rvx/calib/sabr_surface_fit.hpp`
Grid: expiries {0.25, 0.5, 1, 2, 3, 5, 7, 10} x tenors {1, 2, 5, 10, 20, 30}; beta = 0 (as the
fixture), no shift needed for SOFR at ~4% (keep the option).
- Input: trades (T_i, n_i, K_i, F_i, sigma_i, weight w_i), each assigned to the nearest grid cell
  with the companion project's bucketing rule (expiry window max(min(0.25, b/3), 0.15 b); tenor nearest
  within 0.5 y; else unassigned and reported). Weight: sqrt of notional, capped at its 90th
  percentile (state it). A STRADDLE enters as one quote at its strike with its straddle vol.
- Model: per **observed cell** c (>= `min_cell_trades`, default 3, with >= 1 trade within +-50 bp)
  a free ATM normal vol sigma_c; pooled smile parameters shared by all cells:
  rho(T) = rho_0 + rho_1 ln(T), clipped to [-0.95, 0.95]; nu(T) = nu_0 T^(-gamma), nu_0 > 0,
  gamma in [0, 1]. A trade's model vol = Hagan normal vol (beta 0) at its own K, F_i, T_i with
  alpha re-solved (ATM-exact) from sigma_c and (rho(T_i), nu(T_i)). One joint bounded LM on
  weighted residuals (there is no generic LM in `rvx/math`: factor the LM loop of
  `src/calib/sabr_calibrator.cpp` into `rvx/math/levenberg_marquardt.hpp` — n parameters, box
  via the same unconstrained mapping, analytic or finite-difference Jacobian — and make the SABR
  calibrator use it with bit-identical Phase 1 results; if that refactor would change any Phase 1
  number, write the generic LM alongside instead and leave the SABR calibrator untouched) with a Huber loss (delta 10 bp vol,
  configurable; IRLS or the LM on sqrt-Huber residuals — state which).
- Outputs: per cell ATM vol, count, observed / filled flag, weighted residual RMSE; the pooled
  parameters with LM status; the per-trade residual list. Diagnostic: for cells with >= 20
  trades also an **independent per-cell** SABR fit (Phase 1 calibrator on the cell's trades
  treated as one smile at the cell's median F and T) and its (rho, nu) next to the pooled ones,
  so the report can show how much (or how little) the per-cell smiles say.
- Gap filling to a full rectangular cube (the `SabrCube` requires every cell): ATM vol of a
  filled cell by bilinear interpolation in (ln T, ln tenor) of the observed cells' ATM vols where
  the cell lies inside their hull along both axes (interpolate first along tenor within an
  expiry row that has >= 2 observed cells, then along expiry), flat extrapolation otherwise
  (nearest observed in ln T, then ln tenor); rho, nu from the pooled functions at the cell's T.
  Every filled cell carries `filled = true` and its fill method (`interp` / `extrap`).
- Build the `SabrCube` with alpha re-solved per cell at the cube curve's forward.
- **Data support** per trade (section 4): the share of the bilinear interpolation weight of the
  trade's co-terminal strip (all exercise dates) that falls on observed cells; report it.

## 4. Reserve study on the real market: `examples/real_reserve_demo.cpp`
`rvx_real_reserve_demo` (args: trades CSV, par CSV, out dir; `--quick`):
- Build `MarketState` (real curve, real cube, StickyAtm), print the fit report (section 3).
- Book (100m each, signed, ATM strikes from the real curve): Europeans long 1y10y payer, short
  2y10y receiver, long 1y5y payer; Bermudans long 5nc1 payer, long 10nc2 payer, short 10nc5
  receiver (annual). Plus the Phase 6 demo's three Bermudans (10nc2 payer, 20nc5 receiver,
  10nc5 payer ATM+100) for the comparison with the synthetic study.
- Run the Phase 6 chain unchanged (kappa implied with band, `value_book` with the secondary-fit
  rule, reserves, limits, delta sensitivity at 0.5 / 2 / 5 bp; stress at least parallel +-20 bp
  and the kappa shift). No structure-limit grid (cost). Use the McCache.
- Outputs in `results/real/`: the Phase 6 CSV set (same writers) plus `real_cube.csv` (cell,
  ATM vol, rho, nu, observed / filled, method, count, RMSE), `real_fit_trades.csv` (trade,
  cell, model vol, market vol, residual) and `real_support.csv` (trade, data support).
- `python/run_real_report.py` (stdlib): `results/real/real_report.md` and SVGs: observed vs
  filled cube heatmap with counts, smile per well-populated cell (trades as dots, pooled fit
  line, per-cell fit line where available), residuals vs moneyness, kappa RMSE curves.

## 5. Robustness of the conclusions
- Rerun the reserve with the **5-day** trade window (same curve) and report kappa*, band and
  reserve per trade side by side with the 20-day run (level drift of 4 weeks pooled vs fewer
  trades).
- A **synthetic vs real** table: per comparable Bermudan (10nc2 payer, 20nc5 receiver, 10nc5
  payer +100) kappa*, band, RMSE*, reserve, binding variant, attribution, admitted Cheyette
  variants; and the Phase 6 conclusions (kappa dominates; most Cheyette variants fail the
  secondary-fit rule) marked held / not held / not testable, with the reason.
- Write-up (now `docs/results.md`): Phase 7 section with the numbers above, data counts (trades after each filter, observed
  cells, data support), and the caveats: public dissemination is a sample of the market (capped
  notionals, block trades excluded, premia not mid-quotes), 4-week pooling, single-curve, beta 0,
  pooled smile, filled cells, Euler / LSM biases as in Phase 6.

## Acceptance tests (C++; add <= ~1.5 s single-thread: the suite is at 28 s of the 30 s limit)
1. Curve: par rates built from a smooth synthetic DF set in the Eris layout, bootstrapped with
   coupon_freq 1, reproduce the DFs at the pillars to 1e-10 and par rates to 1e-12.
2. Surface-fit recovery: trades generated noise-free from a known pooled surface (rho_0, rho_1,
   nu_0, gamma, ATM vols on 6 cells, scattered T / tenor / strikes like the real data, gaps)
   recover the parameters to 1e-6 and every trade vol to 1e-8 bp.
3. Huber: one gross outlier (+80 bp) moves the recovered parameters less than a stated bound,
   while plain least squares moves them more (show both).
4. Gap filling: observed cells unchanged; a filled cell between two observed cells in a row
   equals the hand-computed ln-ln interpolation; outside the hull flat; flags and methods set;
   resulting cube is full and `SabrCube` accepts it.
5. Bucketing: the expiry / tenor windows on hand-built edge cases; unassigned trades counted.
6. Data support: a trade whose strip stencil touches only observed cells -> 1; only filled -> 0;
   a mixed case equals the hand-computed weight share.
7. Validation (std::invalid_argument naming the input): no observed cell, fewer observed cells
   than 2, non-positive vol / notional, NaN fields, empty trade list.
8. Determinism of the fit (bit-identical twice and for 1 vs all threads if threaded).
Python tests: the copied companion-project tests pass.

## Run once on the real data and report
Trades per filter step, observed cells, pooled parameters and LM status, cell RMSEs, the
per-cell vs pooled comparison, the curve check, data support per Bermudan, the 20d vs 5d table,
the synthetic vs real table and the demo runtime. Any data problem found (odd premia, a cell
driven by one dealer's quotes, Cheyette calibration failures on the real cube) is reported,
not silently fixed.

## Out of scope
New downloads beyond missing days of the window, multi-curve (OIS discount vs SOFR projection is
one curve here), bid / ask, per-cell beta, stochastic-vol smile models, regulatory AVA.
