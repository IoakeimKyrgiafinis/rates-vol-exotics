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

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenMP)

add_library(rvx STATIC
  src/math/normal.cpp
  src/math/sobol.cpp
  src/math/brownian_bridge.cpp
  src/curve/discount_curve.cpp
  src/market/market_data.cpp
  src/model/g2pp.cpp
  src/model/bachelier.cpp
  src/vol/sabr.cpp
  src/vol/sabr_risk.cpp
  src/vol/sabr_cube.cpp
  src/vol/sabr_density.cpp
  src/calib/sabr_calibrator.cpp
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
  if(RVX_NATIVE)
    target_compile_options(rvx PUBLIC -march=native)
  endif()
endif()

if(RVX_BUILD_TESTS)
  find_package(GTest REQUIRED)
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
    tests/test_vol_cube.cpp
    tests/test_vol_density.cpp
  )
  target_link_libraries(rvx_tests PRIVATE rvx GTest::gtest_main)
  target_compile_definitions(rvx_tests PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                               RVX_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  include(GoogleTest)
  gtest_discover_tests(rvx_tests DISCOVERY_TIMEOUT 60)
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

# Phase 1 benchmark: 24-cell SABR calibration budget (< 50 ms) and per-call formula costs.
add_executable(rvx_bench bench/bench_phase1.cpp)
target_link_libraries(rvx_bench PRIVATE rvx)
target_compile_definitions(rvx_bench PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market")

# Phase 1 demo: calibrate the sample smile grid, build the SABR cube, write results/sabr_fit.csv, sabr_smiles.csv and
# sabr_smiles_dense.csv (python/plot_smiles.py turns them into one SVG per tenor).
add_executable(rvx_sabr_demo examples/sabr_demo.cpp)
target_link_libraries(rvx_sabr_demo PRIVATE rvx)
target_compile_definitions(rvx_sabr_demo PRIVATE RVX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/market"
                                                 RVX_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results")
