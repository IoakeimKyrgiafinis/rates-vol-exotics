# rvx plan: Rates Volatility and Exotics (SABR, LGM, Cheyette)

Question the project answers: **how do a rates desk's smile, term-structure and model choices move
the marks and hedges of a European / Bermudan swaption book, and how large a model reserve and
which risk limits does the disagreement between 1-factor LGM, 2-factor Cheyette and SABR-normal
justify?**

Risk focus: curve / rate risk (multi-pillar DV01, gamma), smile and vol risk (vega bucketed on the
swaption expiry x tenor grid, SABR alpha / rho / nu sensitivities) and model risk (cross-model
valuation divergence, reserve sizing, desk limits).

## Phases

| Phase | Spec | Delivers | Depends on |
|---|---|---|---|
| 0 | (scaffold brief) | Scaffold: CMake, GoogleTest, pybind11; numerical core copied from the companion counterparty-credit-risk project (Sobol, Brownian bridge, normal, LM / Nelder-Mead, Gauss-Kronrod, discount curve + par bootstrap, Bachelier, G2++ as test oracle) renamed to `rvx` | - |
| 1 | [specs/phase-1-sabr.md](specs/phase-1-sabr.md) | SABR (Hagan normal-vol expansion, any beta, shifted), ATM-exact alpha, LM calibration loop per smile, SABR cube over expiry x tenor, parameter sensitivities, Bartlett delta, density / arbitrage check, MC validation | 0 |
| 2 | specs/phase-2-lgm.md | 1-factor LGM: H(t), zeta(t), closed-form ZCB / Jamshidian European swaption, co-terminal bootstrap calibration (strike-matched to the SABR cube), exact simulation, 1-D grid rollback Bermudan (benchmark) | 1 |
| 3 | specs/phase-3-cheyette.md | 2-factor Cheyette (quasi-Gaussian) with linear local-vol skew: state x (2), y (2x2), ZCB reconstruction, Euler simulator, frozen-gradient displaced-diffusion swaption approximation, calibration of lambda(t) and skew; G2++ limit check | 1 |
| 4 | specs/phase-4-lsm.md | Longstaff-Schwartz Bermudan swaption engine on any path generator (LGM, Cheyette): regression basis, two-pass low-biased estimator, Andersen-Broadie dual upper bound, exercise boundary output; validated against the LGM grid | 2, 3 |
| 5 | specs/phase-5-risk.md | Risk: multi-pillar DV01 and gamma (curve bump -> recalibrate -> reprice, CRN), vega bucketing over the swaption grid, SABR alpha / rho / nu risk through the calibration chain, sticky-strike vs sticky-ATM, risk report | 1-4 |
| 6 | specs/phase-6-reserve.md | Model uncertainty: book valued under SABR-normal, LGM (ATM- and strike-calibrated), Cheyette 2F (parameter grid); divergence per trade, reserve sizing, vega-normalised desk limits, stress tests, markdown + SVG report | 1-5 |
| 7 (optional) | specs/phase-7-real-data.md | Real smiles: Eris SOFR curve + DTCC public swaption trades (pipeline from the companion counterparty-credit-risk project) -> SABR fits and the reserve study on real data | 6 |

Specs for Phases 2-7 are written by the lead when the previous phase is committed, so they
can build on the API that was actually delivered.

## Workflow per phase (fixed, one round only)

The roles are an `implementer`, a `reviewer` and a lead who owns the specs, the decisions, the
verification and the commits. A large phase may be split into several implementation packages, and
mechanical chores (fixtures, README, CSVs, plotting) are handed to a separate, narrowly briefed pass.

1. **Implementation** takes the phase spec, implements it in full, adds tests, builds, runs the whole
   test suite, and reports: files changed, test results, any spec deviation and why. Open choices and
   contradictions with the spec go back to the lead as an explicit open question, never guessed.
2. **Independent review** (fresh context) takes the spec, the implementer's file list and a checklist of
   the riskiest points written by the lead. It reads the code, builds, runs the tests, and
   writes its own probes (in the scratchpad, never in the repo) to check the maths and edge cases.
   It does **not** edit repo files. It reports findings graded:
   - **High**: wrong numbers, broken build/tests, crash/UB, a spec acceptance criterion not met, or an
     API that makes a later phase impossible without rework.
   - **Medium**: correct on the tested cases but wrong or fragile on plausible inputs, a missing input
     check the spec asks for, a test gap that would hide a likely bug, or a performance problem that
     breaks a later phase's budget.
   - **Low**: style, naming, comments, minor performance, nice-to-haves.
   Each finding: severity, file:line, what is wrong, concrete repro or failing input, suggested fix.
3. **Triage**: the lead confirms each High and Medium (reruns the repro or checks the
   derivation) and drops false alarms, recording why. This is not a second review.
4. **Fix run**: a **fresh** implementer, briefed with only the confirmed findings and their file:line
   references, fixes every High and Medium finding, adds a regression test for each where testable,
   rebuilds and reruns everything. Lows are listed in the phase log but not fixed. If the
   implementer disagrees with a finding it must say why in its report instead of silently skipping it.
5. The lead checks the build and tests personally, records the outcome in `docs/development/phase-log.md`,
   **commits the phase** (one commit per phase on `main`, message `Phase N: <title>` with a short
   summary of what was built and fixed), and starts the next phase. There is no second review round.

Implementers and reviewers never commit or touch git state; the lead does. Reviewers see the phase's changes
with `git status` / `git diff HEAD` (everything since the previous phase commit).

## Data
Unit tests use small committed synthetic fixtures in `market/` and `tests/fixtures/`. Every
synthetic fixture says in a header comment how it was generated. Raw downloads (Phase 7) live in
`data/` (gitignored).

## Conventions (all phases)

- C++20, namespace `rvx::<area>`, headers in `include/rvx/<area>/`, sources in `src/<area>/`,
  tests in `tests/test_<area>_*.cpp`, all registered in `CMakeLists.txt`. Library target `rvx`,
  test binary `rvx_tests`, demos `rvx_<name>_demo`.
- Areas: `math`, `curve`, `market`, `vol` (SABR, cube), `model` (Bachelier, LGM, Cheyette, G2++
  oracle), `calib`, `trade` (schedules, swaps, European / Bermudan swaptions), `mc` (simulators,
  Longstaff-Schwartz), `risk`, `reserve`.
- Time is in **year fractions** (ACT/365F from the valuation date). No holiday calendars. Rates
  continuously compounded unless a spec says otherwise. Single-curve framework (one discount /
  forwarding curve), as in the companion counterparty-credit-risk project; say so in the README.
- Vols are **normal (Bachelier) vols**; in CSVs and reports they are in bp, in the code in absolute
  rate units (1 bp = 1e-4) unless a name ends in `_bp`.
- Swaption conventions (all phases): fixed leg `fixed_freq` payments per year (default 1),
  accrual = period length in years, annuity A(t) = sum tau_i P(t, T_i), forward swap rate
  S = (P(t, T_0) - P(t, T_n)) / A. Payer swaption value = A * Bachelier(S, K, sigma_N, T). Physical
  settlement for Bermudans.
- Linear algebra with Eigen; OpenMP over paths. Results must be **bit-identical for any thread count**
  (seed per path block, not per thread).
- Randomness: `std::mt19937_64` + `inv_norm_cdf`, or `SobolSequence` with random digital shift. Every
  MC result reports a standard error (independent batches / shifts for QMC).
- Errors: invalid inputs throw `std::invalid_argument` with a message saying which input.
- Calibrators report an honest status (`Converged` / `Stalled` / `MaxIter`) and which parameters
  sit at a bound, following the `ccr::calib` pattern of the companion counterparty-credit-risk project.
- Python bindings (`bindings/py_bindings.cpp`) use `pybind11/stl.h` with lists/dicts only: the MSYS2
  Python has **no numpy/scipy/matplotlib**. Python scripts use the standard library only; plots are
  hand-written SVG (pattern: the SVG plotting script of the companion counterparty-credit-risk project).
- Build/test commands (Git Bash):
  ```bash
  export PATH="/c/msys64/ucrt64/bin:$PATH"
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=C:/msys64/ucrt64/bin/python.exe
  cmake --build build && ./build/rvx_tests.exe
  ```
  The full test suite must stay under ~30 s in Release.
- Tests compare against closed forms, limits or independent computations, not against numbers the
  code itself produced. Tolerances must be justified (an MC error such as 4 standard errors, a
  discretisation order, or an expansion error) in a comment next to the tolerance.
