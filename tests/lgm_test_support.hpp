#pragma once
// Shared by the LGM tests: the SABR cube of the fixture smiles (sample curve, 24 calibrated cells), built once.
#include "rvx/curve/discount_curve.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include "sabr_test_support.hpp"
#include "test_helpers.hpp"

namespace rvx::test {

inline const vol::SabrCube& fixture_cube() {
    static const vol::SabrCube cube(sample_curve(), calibrate_fixture(sample_curve()));
    return cube;
}

} // namespace rvx::test
