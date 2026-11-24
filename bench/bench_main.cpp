// rvx_bench entry point: runs the per-phase benchmarks in order and returns 1 if any budget is missed.
#include <cstdio>

int run_bench_phase1();
int run_bench_phase2();
int run_bench_phase3();
int run_bench_phase4();
int run_bench_phase5();

int main() {
    std::printf("== Phase 1: SABR ==\n");
    const int r1 = run_bench_phase1();
    std::printf("\n== Phase 2: LGM ==\n");
    const int r2 = run_bench_phase2();
    std::printf("\n== Phase 3: Cheyette ==\n");
    const int r3 = run_bench_phase3();
    std::printf("\n== Phase 4: Longstaff-Schwartz ==\n");
    const int r4 = run_bench_phase4();
    std::printf("\n== Phase 5: risk ==\n");
    const int r5 = run_bench_phase5();
    return (r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0 || r5 != 0) ? 1 : 0;
}
