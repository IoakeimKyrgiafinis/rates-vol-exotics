# rvx: rates volatility and exotics (SABR, LGM, Cheyette) — C++20

Question the project answers: **how do a rates desk's smile, term-structure and model choices move
the marks and hedges of a European / Bermudan swaption book, and how large a model reserve and
which risk limits does the disagreement between 1-factor LGM, 2-factor Cheyette and SABR-normal
justify?**

## Roadmap

| Phase | Component | Status |
|---|---|---|
| 0 | Scaffold: CMake, GoogleTest, pybind11; numerical core copied from Project 21 (Sobol, Brownian bridge, normal, LM / Nelder-Mead, Gauss-Kronrod, discount curve + par bootstrap, Bachelier, G2++ as test oracle) renamed to `rvx` | done |
| 1 | SABR (Hagan normal-vol expansion, any beta, shifted), ATM-exact alpha, LM calibration loop per smile, SABR cube over expiry x tenor, parameter sensitivities, Bartlett delta, density / arbitrage check, MC validation | planned |
| 2 | 1-factor LGM: H(t), zeta(t), closed-form ZCB / Jamshidian European swaption, co-terminal bootstrap calibration (strike-matched to the SABR cube), exact simulation, 1-D grid rollback Bermudan (benchmark) | planned |
| 3 | 2-factor Cheyette (quasi-Gaussian) with linear local-vol skew: state x (2), y (2x2), ZCB reconstruction, Euler simulator, frozen-gradient displaced-diffusion swaption approximation, calibration of lambda(t) and skew; G2++ limit check | planned |
| 4 | Longstaff-Schwartz Bermudan swaption engine on any path generator (LGM, Cheyette): regression basis, two-pass low-biased estimator, Andersen-Broadie dual upper bound, exercise boundary output; validated against the LGM grid | planned |
| 5 | Risk: multi-pillar DV01 and gamma (curve bump -> recalibrate -> reprice, CRN), vega bucketing over the swaption grid, SABR alpha / rho / nu risk through the calibration chain, sticky-strike vs sticky-ATM, risk report | planned |
| 6 | Model uncertainty: book valued under SABR-normal, LGM (ATM- and strike-calibrated), Cheyette 2F (parameter grid); divergence per trade, reserve sizing, vega-normalised desk limits, stress tests, markdown + SVG report | planned |
| 7 (optional) | Real smiles: Eris SOFR curve + DTCC public swaption trades (pipeline from Project 21) -> SABR fits and the reserve study on real data | planned |

## Build

```bash
export PATH="/c/msys64/ucrt64/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=C:/msys64/ucrt64/bin/python.exe
cmake --build build && ./build/rvx_tests.exe
```

## Provenance

The numerical core (Sobol, Brownian bridge, LM, quadrature, discount curve, Bachelier, G2++) is copied from Project 21 (CounterpartyCreditRisk).

## Known limitation

Known limitation: single-curve framework (one discount / forwarding curve), as in Project 21.
