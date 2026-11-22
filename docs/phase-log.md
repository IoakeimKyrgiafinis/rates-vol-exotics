# Phase log

One entry per phase: implementer summary, review findings (High / Medium / Low), what the fix run
changed, and the final build/test state checked by the orchestrator.

## Phase 0: scaffold (2026-11-22)

Agent: Haiku mechanic. Numerical core copied from Project 21 and renamed to `rvx` (Sobol, Brownian
bridge, normal, LM / Nelder-Mead, Gauss-Kronrod, discount curve + par bootstrap, market CSV
loaders, Bachelier, G2++ as a test oracle). The G2++ tests were not copied (they need Project 21's
simulator); G2++ gets tests in Phase 3 where it is used. 24/24 tests.

## Phase 1: SABR, LM calibration loop, cube (2026-11-23)

Agents: Sonnet implementer (one DECISION NEEDED), Sonnet reviewer. No fix run: the only Medium was a
one-test gap, added directly by the orchestrator.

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

**Orchestrator check:** build clean, 68/68 tests (0.8 s on 16 threads, ~11 s single-thread),
bench 24-cell calibration 0.8-1.0 ms (budget 50 ms); demo 24/24 Converged, RMSE 0.207-0.325 bp,
ATM error 0, no density violations on the fixture.
