# Development notes

`rvx` was built in eight phases (0 scaffold, 1 SABR, 2 LGM, 3 Cheyette, 4 Longstaff-Schwartz, 5 risk, 6 reserve, 7 real data).
Every phase followed the same loop, one round only:

1. A **written spec** (`specs/phase-N-*.md`) fixing the API, the maths, the acceptance tests and the performance budget.
2. An **implementation** with tests, built and run against the whole suite.
3. An **independent review** by a reviewer with a fresh context, who builds the code, writes throwaway probes and grades every
   finding **High / Medium / Low** with a repro.
4. **One fix pass** for every confirmed High and Medium finding, with a regression test where testable (Lows are only logged).
5. **Verification** by the lead: clean build, full test suite, benchmark budgets, demo numbers.
6. **One commit per phase** (`Phase N: <title>`).

Files:

- [`PLAN.md`](PLAN.md): the question, the phases, the fixed workflow and the conventions shared by all phases.
- [`phase-log.md`](phase-log.md): one entry per phase with the implementation summary, every review finding (High, Medium and Low), the decisions taken and the final verification.
- [`specs/`](specs/): the seven phase specs.

References to "the README" in the log and the specs mean the per-phase write-up, which now lives in [`../results.md`](../results.md).
