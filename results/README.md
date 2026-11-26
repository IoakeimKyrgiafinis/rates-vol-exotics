# Results

Committed outputs of the demos and report scripts. Everything here can be regenerated (see "Reproduce the results" in the
[top-level README](../README.md)); the numbers are discussed in [`docs/results.md`](../docs/results.md).

| Files | Produced by | Content |
|---|---|---|
| `sabr_fit.csv`, `sabr_smiles.csv`, `sabr_smiles_dense.csv` | `rvx_sabr_demo` | SABR calibration of the 24 synthetic cells, fitted and market smiles |
| `sabr_smiles_tenor_*y.svg` | `python/plot_smiles.py` | Market vs SABR smiles, one chart per tenor |
| `lgm_bermudans.csv`, `lgm_kappa_scan.csv`, `lgm_boundary.csv` | `rvx_lgm_demo` | LGM Bermudan prices, kappa scan, exercise boundary |
| `cheyette_fit.csv`, `cheyette_smile_check.csv`, `cheyette_param_scan.csv` | `rvx_cheyette_demo` | Cheyette calibration, approximation vs Monte Carlo, (rho, kappa2) scan |
| `lsm_bermudans.csv`, `lsm_exercise.csv` | `rvx_lsm_demo` | Longstaff-Schwartz low price, Andersen-Broadie upper bound and exercise diagnostics for 24 Bermudans (LGM, Cheyette, Gaussian 2F) |
| `risk_dv01.csv`, `risk_vega.csv`, `risk_sabr.csv`, `risk_summary.csv` | `rvx_risk_demo` | Bucketed DV01, vega grid, SABR rho / nu risk and the book summary |
| `risk_dv01_*.svg`, `risk_vega_*.svg` | `python/plot_risk.py` | DV01 bars and vega heatmaps (book and each Bermudan) |
| `reserve_models.csv`, `reserve_trades.csv`, `reserve_book.csv`, `reserve_limits.csv`, `reserve_stress.csv`, `reserve_delta_sensitivity.csv`, `kappa_implied.csv` | `rvx_reserve_demo` | Model-uncertainty study on the synthetic book: variants, reserves, structure limits, stress, tolerance sensitivity, market-implied kappa |
| `reserve_report.md`, `reserve_divergence_*.svg`, `kappa_rmse_*.svg`, `reserve_by_structure_*.svg` | `python/run_reserve_report.py` | Markdown report and charts of the study above |
| `real/*.csv` (`real_cube`, `real_fit_*`, `real_support`, `real_robustness`, `real_fill_sensitivity`, `real_vs_synthetic`, ..., and the reserve set `reserve_*.csv`, `kappa_implied.csv`) | `rvx_real_reserve_demo` | The same study on the real cube (Eris SOFR + DTCC, 2026-11-20); `_5d` files are the 5-business-day window |
| `real/real_report.md`, `real/*.svg` | `python/run_real_report.py` | Report and charts of the real-data study (cube heatmap, smiles, residuals, kappa curves) |

The real-data demo reads `market/real/`, which is rebuilt from public data by `python/rvx_data/` (see "Data" in the top-level README).
