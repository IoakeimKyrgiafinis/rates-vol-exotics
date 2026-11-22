#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rvx::math {

// A primitive polynomial over GF(2): x^degree + a_1 x^(degree-1) + ... + a_(degree-1) x + 1,
// with the inner coefficients packed into `a` (a_1 is the most significant bit), the same
// encoding as the Joe-Kuo direction-number files.
struct PrimitivePolynomial {
    unsigned degree;
    std::uint32_t a;
};

// True if the polynomial with full bit pattern `poly` (bit k = coefficient of x^k) is
// primitive, i.e. x has multiplicative order 2^degree - 1 modulo it.
[[nodiscard]] bool is_primitive(std::uint64_t poly, unsigned degree);

// The first `count` primitive polynomials, ordered by degree and then by `a`.
[[nodiscard]] std::vector<PrimitivePolynomial> primitive_polynomials(std::size_t count);

// Sobol low-discrepancy sequence (Gray-code construction, 32-bit resolution).
//
// Dimension 0 is the van der Corput sequence; dimensions 1-15 use Joe-Kuo
// initial direction numbers; higher dimensions use primitive polynomials found
// by search with fixed pseudo-random odd initial direction numbers (always a
// valid Sobol sequence, just without Joe-Kuo's 2-D projection tuning).
//
// scramble_seed != 0 applies a random digital shift (XOR) per dimension. That
// keeps the (t,s)-net structure and makes the estimator unbiased, so independent
// shifts give an honest randomised-QMC error estimate.
class SobolSequence {
public:
    explicit SobolSequence(std::size_t dims, std::uint64_t scramble_seed = 0);

    // Writes the next point (dims values in (0,1)) into out.
    void next(std::span<double> out);
    [[nodiscard]] std::vector<double> next();

    // Position the sequence so that the next call to next() returns point `index` (0-based),
    // in O(dims * 32) via the Gray-code closed form. Used to start path blocks independently.
    void skip_to(std::uint64_t index);

    [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
    [[nodiscard]] std::uint64_t index() const noexcept { return index_; }

private:
    std::size_t dims_;
    std::uint64_t index_{0};
    std::vector<std::uint32_t> directions_; // dims_ x 32
    std::vector<std::uint32_t> state_;
    std::vector<std::uint32_t> shift_;
};

} // namespace rvx::math
