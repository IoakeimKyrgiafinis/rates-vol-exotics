cmake_minimum_required(VERSION 3.20)
project(rvx VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(RVX_BUILD_TESTS "Build the GoogleTest suite" ON)
option(RVX_BUILD_PYTHON "Build the pybind11 module (needs pybind11 + Python dev)" ON)
option(RVX_NATIVE "Optimise for the host CPU (-march=native)" ON)

# No version in find_package: Eigen 3.4 configs accept only their own major version (SameMajorVersion) and Eigen 5 is a
# different major, so a range or a minimum would reject one of them. Check the minimum explicitly instead.
find_package(Eigen3 REQUIRED NO_MODULE)
if(Eigen3_VERSION VERSION_LESS 3.3)
  message(FATAL_ERROR "rvx needs Eigen >= 3.3 (found ${Eigen3_VERSION})")
endif()
find_package(OpenMP)

add_library(rvx STATIC
  src/math/normal.cpp
  src/math/sobol.cpp
  src/math/brownian_bridge.cpp
  src/curve/discount_curve.cpp
  src/market/market_data.cpp
  src/market/swaption_trades.cpp
  src/model/g2pp.cpp
  src/model/bachelier.cpp
  src/vol/sabr.cpp
  src/vol/sabr_risk.cpp
  src/vol/sabr_cube.cpp
  src/vol/sabr_density.cpp
  src/calib/sabr_calibrator.cpp
  src/calib/sabr_surface_fit.cpp
  src/trade/swaption.cpp
  src/model/lgm.cpp
  src/model/lgm_swaption.cpp
  src/model/lgm_bermudan.cpp
  src/calib/lgm_calibrator.cpp
  src/mc/lgm_simulator.cpp
  src/model/cheyette.cpp
  src/model/cheyette_swaption.cpp
  src/mc/cheyette_simulator.cpp
  src/calib/cheyette_calibrator.cpp
  src/mc/path_generator.cpp
  src/mc/lsm.cpp
  src/mc/lsm_upper.cpp
  src/risk/market_state.cpp
  src/risk/pricer.cpp
  src/risk/risk_engine.cpp
  src/reserve/model_set.cpp
  src/reserve/kappa_implied.cpp
  src/reserve/divergence.cpp
  src/reserve/reserve.cpp
  src/reserve/limits.cpp
  src/reserve/stress.cpp
  src/reserve/sensitivity.cpp
)
target_include_directories(rvx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rvx PUBLIC Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(rvx PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  target_compile_options(rvx PRIVATE /W4 /permissive-)
else()
  target_compile_options(rvx PRIVATE -Wall -Wextra -Wpedantic)
  # No FMA contraction, PUBLIC so tests / bench / demos / bindings compile alike. At -O3 -march=native GCC auto-vectorises loops such as those of
  # LgmSwaptionPricer (lgm_swaption.cpp) and contracts a*b+c into FMAs differently in the vector body and in the scalar peel / epilogue; which
  # elements land in which part depends on the heap alignment of the std::vector, so the same price came out differently from two pricer objects
  # built from identical data (last-ulp differences), and the machine-precision Brent solves of the calibrators amplify that: 137-280 of ~300
  # repeated LGM calibrations of one strip returned different zeta. Results must be bit-identical (PLAN conventions), hence no contraction.
  target_compile_options(rvx PUBLIC -ffp-contract=off)
  if(RVX_NATIVE)
    target_compile_options(rvx PUBLIC -march=native)
  endif()
endif()

if(RVX_BUILD_TESTS)
  find_package(GTest)
  if(NOT GTest_FOUND)
    # No system GoogleTest (e.g. a bare Windows / macOS toolchain): fetch a pinned release.
    message(STATUS "GoogleTest not found: fetching googletest v1.15.2")
    include(FetchContent)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(googletest)
    if(NOT TARGET GTest::gtest_main)
      add_library(GTest::gtest_main ALIAS gtest_main)
    endif()
  endif()
  enable_testing()
  add_executable(rvx_tests
    tests/test_normal.cpp
    tests/test_sobol_bridge.cpp
    tests/test_math_quadrature.cpp
    tests/test_math_optimize.cpp
    tests/test_curve_discount.cpp
    tests/test_model_bachelier.cpp
    tests/test_vol_sabr.cpp
    tests/test_vol_sabr_risk.cpp
    tests/test_calib_sabr.cpp
    tests/test_calib_sabr_surface.cpp
    tests/test_vol_cube.cpp
    tests/test_vol_density.cpp
    tests/test_trade_swaption.cpp
    tests/test_model_lgm.cpp
    tests/test_model_lgm_bermudan.cpp
    tests/test_calib_lgm.cpp
    tests/test_mc_lgm.cpp
    tests/test_model_cheyette.cpp
    tests/test_model_cheyette_swaption.cpp
    tests/test_mc_cheyette.cpp
    tests/test_calib_cheyette.cpp
    tests/test_mc_path_generator.cpp
    tests/test_mc_lsm.cpp
    tests/test_mc_lsm_upper.cpp
    tests/test_risk_market_state.cpp
    tests/test_risk_engine.cpp
    tests/test_risk_cheyette.cpp
    tests/test_reserve_arith.cpp
    tests/test_reserve_kappa.cpp
    tests/test_reserve_valuation.cpp
    tests/test_reserve_stress.cpp
  )
  target_link_libraries(rvx_tests PRIVATE rvx GTest::gtest_main)
  target_compile_definitions(rvx_tests PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                               RVX_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  # One ctest entry for the whole binary: per-test discovery would start the process once per test (256x) and multiply the CI run time.
  add_test(NAME rvx_tests COMMAND rvx_tests)
endif()

if(RVX_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG)
  if(pybind11_FOUND AND Python_FOUND)
    pybind11_add_module(_rvx bindings/py_bindings.cpp)
    target_link_libraries(_rvx PRIVATE rvx)
    message(STATUS "Building Python module _rvx for ${Python_EXECUTABLE}")
  else()
    message(WARNING "pybind11 or Python not found: skipping the Python module.")
  endif()
endif()

# Phase 1 + 2 + 3 + 4 benchmarks: 24-cell SABR calibration (< 50 ms) and per-call formula costs; LGM calibration (< 2 ms), grid Bermudan (< 5 ms) and
# 10,000 x 40 simulation (< 10 ms) budgets; Cheyette simulation (< 100 ms), approximate swaption (< 20 us) and 10nc1 calibration (< 50 ms); Longstaff-Schwartz 10nc1
# on LGM (< 0.5 s) and Cheyette (< 3 s) with 2 x 50,000 paths and the Andersen-Broadie upper bound on LGM with the defaults (< 2 s).
# Phase 5: full LGM / SABR risk of the six-position demo book (< 3 s) and Cheyette parallel DV01 + vega of a 10nc2 incl. the frozen rule (< 10 s).
# bench_main.cpp runs bench_phase1 / bench_phase2 / bench_phase3 / bench_phase4 / bench_phase5 in order.
add_executable(rvx_bench bench/bench_main.cpp bench/bench_phase1.cpp bench/bench_phase2.cpp bench/bench_phase3.cpp bench/bench_phase4.cpp bench/bench_phase5.cpp)
target_link_libraries(rvx_bench PRIVATE rvx)
target_compile_definitions(rvx_bench PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market")

# Phase 1 demo: calibrate the sample smile grid, build the SABR cube, write results/sabr_fit.csv, sabr_smiles.csv and
# sabr_smiles_dense.csv (python/plot_smiles.py turns them into one SVG per tenor).
add_executable(rvx_sabr_demo examples/sabr_demo.cpp)
target_link_libraries(rvx_sabr_demo PRIVATE rvx)
target_compile_definitions(rvx_sabr_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                 RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")

# Phase 2 demo: SABR cube -> 1-factor LGM calibrated on the co-terminal strip -> grid Bermudan prices for 10nc1 / 10nc2 / 10nc5 / 20nc5,
# StrikeMatched vs Atm calibration, kappa scan; writes results/lgm_bermudans.csv, lgm_kappa_scan.csv and lgm_boundary.csv.
add_executable(rvx_lgm_demo examples/lgm_demo.cpp)
target_link_libraries(rvx_lgm_demo PRIVATE rvx)
target_compile_definitions(rvx_lgm_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")

# Phase 3 demo: SABR cube -> 2-factor Cheyette calibrated on the co-terminal strips of 10nc1 / 10nc2 / 20nc5 (lambda(t) + skew b), smile check against the
# model's own Monte Carlo and the LGM, rho / kappa2 scan; writes results/cheyette_fit.csv, cheyette_smile_check.csv and cheyette_param_scan.csv.
add_executable(rvx_cheyette_demo examples/cheyette_demo.cpp)
target_link_libraries(rvx_cheyette_demo PRIVATE rvx)
target_compile_definitions(rvx_cheyette_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                     RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")

# Phase 4 demo: LGM grid vs Longstaff-Schwartz low price and Andersen-Broadie upper bound, and Bermudan prices under the calibrated 2-factor Cheyette and the Gaussian
# 2-factor model for 10nc1 / 10nc2 / 10nc5 / 20nc5 payer and receiver at ATM and ATM +- 100 bp; writes results/lsm_bermudans.csv and lsm_exercise.csv.
add_executable(rvx_lsm_demo examples/lsm_demo.cpp)
target_link_libraries(rvx_lsm_demo PRIVATE rvx)
target_compile_definitions(rvx_lsm_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")

# Phase 5 demo: bump-and-revalue risk of a book of European (SABR cube) and Bermudan (LGM) swaptions: bucketed DV01, gamma, bucketed vega, SABR rho / nu risk, smile dynamics,
# recalibrated vs held-zeta DV01, and a Cheyette (LSM, CRN, frozen rule) check; writes results/risk_dv01.csv, risk_vega.csv, risk_sabr.csv and risk_summary.csv.
add_executable(rvx_risk_demo examples/risk_demo.cpp)
target_link_libraries(rvx_risk_demo PRIVATE rvx)
target_compile_definitions(rvx_risk_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                 RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")

# Phase 6 demo: model uncertainty (SABR floor, LGM kappa band / Atm, Cheyette grid), raw and normalised divergence, model reserve per trade and for the book, vega-normalised desk
# limits, the structure limit table, stress tests and the delta sensitivity; writes results/reserve_models.csv, reserve_trades.csv, reserve_book.csv, reserve_limits.csv, reserve_stress.csv,
# reserve_delta_sensitivity.csv and
# kappa_implied.csv (python/run_reserve_report.py turns them into the markdown report and SVGs). Several minutes on all threads; --quick is a smoke test with small path counts.
add_executable(rvx_reserve_demo examples/reserve_demo.cpp)
target_link_libraries(rvx_reserve_demo PRIVATE rvx)
target_compile_definitions(rvx_reserve_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                    RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")

# Phase 7 demo: the Phase 6 reserve study on the real market (Eris SOFR curve, DTCC swaption trades, pooled SABR surface fit); writes results/real/*.csv (python/run_real_report.py turns
# them into results/real/real_report.md and SVGs). Several minutes on all threads; --quick is a smoke test with small path counts.
add_executable(rvx_real_reserve_demo examples/real_reserve_demo.cpp)
target_link_libraries(rvx_real_reserve_demo PRIVATE rvx)
target_compile_definitions(rvx_real_reserve_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                         RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")
