# rvx - rates volatility & exotics (SABR, LGM, Cheyette, LSM)

[![CI](https://github.com/IoakeimKyrgiafinis/rates-vol-exotics/actions/workflows/ci.yml/badge.svg)](https://github.com/IoakeimKyrgiafinis/rates-vol-exotics/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**How do smile, term-structure and model choices move the marks and hedges of a European / Bermudan swaption book, and what model
reserve and which desk limits does the disagreement between a 1-factor LGM, a 2-factor Cheyette and SABR-normal justify?**
`rvx` is a C++20 library that answers it end to end: a SABR volatility cube on a bootstrapped curve, co-terminal calibration of LGM and
Cheyette, grid and Longstaff-Schwartz Bermudan pricers with an Andersen-Broadie upper bound, a bump-and-revalue risk engine that runs
the whole chain in every scenario, and a model-uncertainty layer that turns model disagreement into a reserve, limits and stress tests.
It is tested twice: on a synthetic market, and on real data (Eris SOFR curve and DTCC public swaption prints of 2026-11-20).

## Highlights

- **SABR cube**: 24 swaption smiles (9 strikes each) fitted with the ATM vol matched exactly, all converged, worst RMSE **0.33 bp**
  (0.21 - 0.33 bp); the whole 24-cell calibration takes about 0.8 ms.
- **LSM vs the LGM grid**: the Longstaff-Schwartz low price (mean of 8 independent rules) is within **0.16%** of the 1-factor LGM grid price on
  all 24 test Bermudans, the grid lies inside [low - 2 s.e., upper + 2 s.e.] in 23 of 24, and the Andersen-Broadie gap is 0.01 - 0.39% of the price.
- **Model disagreement**: a calibrated 2-factor Cheyette prices the ATM Bermudans **5 - 27 bp of notional (1.5 - 4.3%) below** the 1-factor LGM
  while the co-terminal Europeans agree to within 1.5 bp; almost all of it is switch premium (9 - 19% less optionality).
- **Risk**: bucketed DV01, vega on the expiry x tenor grid and SABR rho / nu risk through the calibration chain; a 10nc2 payer has DV01
  **28.3k recalibrated vs 25.7k with the LGM calibration held**, i.e. the calibration chain adds 10%. The whole six-position book (181
  market scenarios) is risked in 64 ms on 16 threads.
- **Reserve and limits**: the book reserve (143,792 on the six-position synthetic book, 136,751 on the eight-position real book) is dominated by the unobservable mean reversion kappa (**73%** of it on the
  synthetic book, **87%** on the real one). Two review fixes, kappa fitted at the forward and a secondary-fit admissibility rule, cut the synthetic reserve from
  626,756 to 143,792; it doubles when the tolerance goes from 0.5 to 2 bp.
- **Real data**: **537 usable trades** survive the cleaning of 446,226 DTCC reports; 27 of the 48 expiry x tenor cells are observed, the rest is filled
  and the reserve can move by a factor 2.5 with the fill. Of the four synthetic-market conclusions, three hold on real data (kappa dominates, most
  Cheyette variants are rejected, netting diversifies by 60.8%) and one, that normalising to equal Europeans shrinks the Bermudan divergence, fails on the synthetic book too and the real cube confirms it; only the
  5nc1 Bermudan has enough data support to count, and the 5-day window is not testable.
- **Engineering**: 256 C++ tests and 81 Python tests; all reports are bit-identical for any thread count (`-ffp-contract=off`, seed per path block).

## Result gallery

<table>
<tr>
<td><img src="results/sabr_smiles_tenor_10y.svg" width="420" alt="SABR smiles, 10y tenor"><br><sub>SABR fit to the 10y-tenor smiles of the synthetic cube.</sub></td>
<td><img src="results/risk_vega_b_10nc2_payer_atm.svg" width="420" alt="Vega of a 10nc2 Bermudan"><br><sub>Vega of a 10nc2 Bermudan on the expiry x tenor grid: it sits on the co-terminal diagonal.</sub></td>
</tr>
<tr>
<td><img src="results/kappa_rmse_b_10nc2_payer_atm.svg" width="420" alt="Secondary-set RMSE against kappa"><br><sub>The co-terminal strip does not identify kappa; the secondary set gives kappa* and an admissible band.</sub></td>
<td><img src="results/reserve_divergence_b_10nc2_payer_atm.svg" width="420" alt="Divergence from the desk model"><br><sub>Divergence of the model variants from the desk model, raw and normalised.</sub></td>
</tr>
<tr>
<td><img src="results/real/real_cube_heatmap.svg" width="420" alt="Real cube heatmap"><br><sub>Real cube (2026-11-20): observed cells against cells filled by the gap rule.</sub></td>
<td><img src="results/real/real_smile_1y_10y.svg" width="420" alt="Real smile 1y x 10y"><br><sub>Real DTCC prints and the pooled SABR smile in the 1y x 10y cell.</sub></td>
</tr>
</table>

## Architecture

```mermaid
flowchart LR
  subgraph REAL["Real-data pipeline (python/rvx_data)"]
    ERIS["Eris SOFR discount factors"]
    DTCC["DTCC public swaption trades"]
    CLEAN["Cleaned trades"]
    FIT["Pooled SABR fit + gap filling"]
    RCUBE["Real cube"]
    DTCC --> CLEAN --> FIT --> RCUBE
    ERIS --> CLEAN
  end
  PAR["Par quotes"] --> CURVE["Discount curve"]
  CURVE --> CUBE["SABR cube"]
  ERIS --> PAR
  RCUBE --> CUBE
  CUBE --> CAL["Calibration: LGM / Cheyette"]
  CAL --> PRICE["Pricers: grid / LSM"]
  PRICE --> RISK["Risk engine"]
  RISK --> RES["Reserve / limits / stress"]
```

| Module (`include/rvx/...`) | Contents |
|---|---|
| `math` | Sobol with random digital shift, Brownian bridge, normal cdf / inverse, Levenberg-Marquardt and Nelder-Mead, quadrature, compensated sums |
| `curve` | Discount curve and par-curve bootstrap |
| `market` | CSV loaders for par curves, swaption smiles and cleaned DTCC trades |
| `vol` | Shifted SABR (Hagan normal-vol expansion), expiry x tenor cube, SABR risk, density diagnostic |
| `calib` | SABR smile calibrator, pooled SABR surface fit with gap filling, LGM co-terminal calibration, Cheyette strip calibration |
| `model` | Bachelier, 1-factor LGM (Jamshidian swaption, grid Bermudan), 2-factor Cheyette and its swaption approximation, G2++ as a test oracle |
| `trade` | Fixed-leg schedules, European and Bermudan swaptions |
| `mc` | Exact LGM and Euler Cheyette simulators, path generators with branching, Longstaff-Schwartz, Andersen-Broadie upper bound |
| `risk` | Market state (curve and vol bumps, smile dynamics), pricers, bump-and-revalue risk engine |
| `reserve` | Model set, market-implied kappa, divergence, reserve, desk limits, stress tests, tolerance sensitivity |

Other folders: `src/` (implementation), `tests/` (GoogleTest), `examples/` (the demos below), `bench/` (benchmarks with budgets), `bindings/` (pybind11 module `_rvx`),
`python/` (data pipeline, plots and reports, standard library only), `market/` (inputs), `results/` (committed outputs), `docs/`.

## Build and test

Prerequisites: CMake >= 3.20, a C++20 compiler (tested: GCC 13 and Clang 18 on Ubuntu 24.04 in CI, MinGW-w64 GCC 16 on Windows; MSVC and macOS are untested), Ninja, Eigen 3 and GoogleTest (fetched automatically if not installed);
optional OpenMP (parallel Monte Carlo and risk, results unchanged) and optional pybind11 + Python for the bindings.

```bash
# Linux (macOS untested)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/rvx_tests            # 256 tests; ctest --test-dir build runs the same binary as one ctest entry
```

```bash
# Windows, MSYS2 UCRT64 (Git Bash)
export PATH="/c/msys64/ucrt64/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=C:/msys64/ucrt64/bin/python.exe
cmake --build build && ./build/rvx_tests.exe
```

`-DPython_EXECUTABLE=...` is optional: it only tells CMake which Python to use for the bindings when another Python comes first on the `PATH`.

| CMake option | Default | Meaning |
|---|---|---|
| `RVX_BUILD_TESTS` | ON | Build the GoogleTest suite (`rvx_tests`) |
| `RVX_BUILD_PYTHON` | ON | Build the pybind11 module `_rvx` if pybind11 and Python are found |
| `RVX_NATIVE` | ON | Compile with `-march=native`; pass `-DRVX_NATIVE=OFF` for portable binaries |

Python tests of the data pipeline (standard library only): `python -m unittest discover -s python/rvx_data/tests`.

Determinism: GCC / Clang builds use `-ffp-contract=off` (no fused multiply-adds, which made identical calibrations differ in the last ulps), and every
Monte Carlo stream is seeded per path block, so results are bit-identical for any thread count.

## Reproduce the results

Each demo writes CSVs into `results/` (overwriting the committed ones); the Python scripts turn them into SVG charts and markdown reports. Timings are for a
16-thread machine. The two reserve demos accept `--quick` (small path counts, a smoke test rather than the study).

| Demo | Writes | Time | Then |
|---|---|---|---|
| `rvx_sabr_demo` | `sabr_fit.csv`, `sabr_smiles.csv`, `sabr_smiles_dense.csv` | not timed (calibration 0.8 ms) | `python python/plot_smiles.py` |
| `rvx_lgm_demo` | `lgm_bermudans.csv`, `lgm_kappa_scan.csv`, `lgm_boundary.csv` | not timed (grid Bermudan 0.4 - 0.6 ms) | (CSV only) |
| `rvx_cheyette_demo` | `cheyette_fit.csv`, `cheyette_smile_check.csv`, `cheyette_param_scan.csv` | about 1.5 s | (CSV only) |
| `rvx_lsm_demo` | `lsm_bermudans.csv`, `lsm_exercise.csv` | about 40 s | (CSV only) |
| `rvx_risk_demo` | `risk_dv01.csv`, `risk_vega.csv`, `risk_sabr.csv`, `risk_summary.csv` | about 1.5 s | `python python/plot_risk.py` |
| `rvx_reserve_demo` | `reserve_*.csv`, `kappa_implied.csv` | about 5 min (`--quick`: about 15 s) | `python python/run_reserve_report.py` |
| `rvx_real_reserve_demo` | `results/real/*` (real cube, fits, reserve set, fill sensitivity) | 101 s (`--quick`: about 8 s) | `python python/run_real_report.py` |

`./build/rvx_bench` prints the calibration, pricing and risk timings against their budgets. The synthetic smile fixture is regenerated with `python python/make_smile_fixture.py`.

## Data

- `market/` holds **synthetic** fixtures: a hand-made par curve and ATM vol grid, and `sample_swaption_smiles.csv`, generated deterministically by `python/make_smile_fixture.py` from a beta = 0 normal-SABR surface (rho and nu vary with expiry, plus a 0.3 bp perturbation; the header says how). They show the method, not a market.
- `market/real/` holds **derived inputs** built from public data: the SOFR par curve of 2026-11-20 from Eris Futures end-of-day discount factors, and cleaned USD swaption trades (20 and 5 business days) from the DTCC public price dissemination (CFTC cumulative RATES reports). The header of each file lists the source and the filter counts.
- Raw downloads go to `data/` and are **never committed** (it is git-ignored). The pipeline in `python/rvx_data/` rebuilds the derived files; `--offline` uses the cache only:
  ```bash
  python python/rvx_data/make_sofr_par_curve.py --date 2026-11-20
  python python/rvx_data/rvx_dtcc_swaptions.py --date 2026-11-20 --days 20 --max-moneyness-bp 200 --vol-band 2   # add --offline to use the cache only
  ```
  Without `--offline` the polite downloader fetches the missing days (only `files.erisfutures.com` and `pddata.dtcc.com`, rate-limited, cached).

## Documentation

- [`docs/results.md`](docs/results.md): the full per-phase write-up (SABR, LGM, Cheyette, LSM, risk, reserve, real data) with every table and caveat.
- [`results/README.md`](results/README.md): what each output file is and which demo regenerates it.
- [`docs/development/PLAN.md`](docs/development/PLAN.md), [`docs/development/phase-log.md`](docs/development/phase-log.md) and [`docs/development/specs/`](docs/development/specs/): the plan, the review log and the per-phase specs (see [`docs/development/README.md`](docs/development/README.md)).

## Limitations

- **Single curve**: one discount / forwarding curve (no OIS-SOFR basis), ACT/365F year fractions, no holiday calendars, no notice lags or cash settlement.
- **Synthetic market**: a beta = 0 normal-SABR fixture and a hand-made curve; the numbers on it show the method, not a market.
- **Real cube**: beta = 0 and one smile pooled across cells (rho(T), nu(T)); the ATM level is the only per-cell freedom, 21 of 48 cells are filled, and the fit is outlier-dominated (13 gross prints carry 55% of the weighted squared error). The reserve of a strip with low data support is a statement about the fit.
- **Finite model set**: the reserve covers an LGM kappa band, one Atm calibration and a (rho, kappa2) grid of one 2-factor model with a linear local-vol skew (no stochastic vol, so no smile curvature); models outside the set are not reserved for. The result also rests on the secondary-fit tolerance (the reserve doubles at 2 bp).
- **Monte Carlo**: Longstaff-Schwartz prices are low-biased, the Cheyette Euler bias is +0.1 to +0.5% of the price for long Bermudans at 24 steps / year, the Andersen-Broadie bound is loose by its inner-sample bias, and the stress runs price only the default Cheyette variant (rejected on this book, so the stress reserve is an LGM reserve).
- **DTCC data is a sample**: notionals are capped, block trades are excluded, there is no dealer id or bid / ask, and premia are trade prices; the roughly 15% of in-the-money vanillas that price below intrinsic are dropped, which biases the kept in-the-money vols upward.
- **Desk reserve, not AVA**: the reserve is the cost of marking at the desk model instead of the most conservative admissible model of a finite set, not the regulatory prudent-valuation calculation.
- **Risk**: no AAD, no P&L explain, no cross gammas beyond the parallel gamma; the gamma of the frozen-rule Cheyette price is indicative only.

## Credits

The numerical core (Sobol, Brownian bridge, Levenberg-Marquardt / Nelder-Mead, quadrature, discount curve and par bootstrap, Bachelier, G2++ test oracle) and the Eris / DTCC
download pipeline come from the companion counterparty-credit-risk project, [counterparty-credit-risk-xva](https://github.com/IoakeimKyrgiafinis/counterparty-credit-risk-xva).
The raw Eris Futures and DTCC files are public but not redistributed here.

## License

MIT, see [`LICENSE`](LICENSE).
