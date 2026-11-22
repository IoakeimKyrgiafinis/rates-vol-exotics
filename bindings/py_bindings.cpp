// Minimal pybind11 module for rvx. Exposes the Bachelier (normal) price from rvx/model/bachelier.hpp.
#include "rvx/model/bachelier.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_rvx, m) {
    m.doc() = "rvx: rates volatility and exotics (C++20 core) Python bindings.";

    m.def("bachelier_price", &rvx::model::bachelier_price, py::arg("F"), py::arg("K"), py::arg("T"),
          py::arg("sigma"), py::arg("annuity"), py::arg("is_call"),
          "Bachelier (normal) price of a European option on forward F with absolute normal vol sigma "
          "over time T, scaled by the annuity. Raises ValueError for T < 0, sigma < 0 or annuity <= 0.");
}
