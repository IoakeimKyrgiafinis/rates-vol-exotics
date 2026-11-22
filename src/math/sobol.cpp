#include "rvx/math/sobol.hpp"

#include <algorithm>
#include <bit>
#include <random>
#include <stdexcept>

namespace rvx::math {

namespace {

// Joe & Kuo (2008) initial direction numbers for the first 15 non-trivial dimensions.
struct InitEntry {
    unsigned degree;
    std::uint32_t a;
    std::uint32_t m[6];
};
constexpr InitEntry kJoeKuo[] = {
    {1, 0, {1}},
    {2, 1, {1, 3}},
    {3, 1, {1, 3, 1}},
    {3, 2, {1, 1, 1}},
    {4, 1, {1, 1, 3, 3}},
    {4, 4, {1, 3, 5, 13}},
    {5, 2, {1, 1, 5, 5, 17}},
    {5, 4, {1, 1, 5, 5, 5}},
    {5, 7, {1, 1, 7, 11, 19}},
    {5, 11, {1, 1, 5, 1, 1}},
    {5, 13, {1, 1, 1, 3, 11}},
    {5, 14, {1, 3, 5, 5, 31}},
    {6, 1, {1, 3, 3, 9, 7, 49}},
    {6, 13, {1, 1, 1, 15, 21, 21}},
    {6, 16, {1, 3, 1, 13, 27, 49}},
};
constexpr std::size_t kJoeKuoCount = sizeof(kJoeKuo) / sizeof(kJoeKuo[0]);

// Multiply two polynomials over GF(2) modulo `poly` of the given degree.
std::uint64_t mulmod(std::uint64_t a, std::uint64_t b, std::uint64_t poly, unsigned degree) {
    std::uint64_t result = 0;
    const std::uint64_t top = std::uint64_t{1} << degree;
    while (b) {
        if (b & 1u) result ^= a;
        b >>= 1;
        a <<= 1;
        if (a & top) a ^= poly;
    }
    return result;
}

std::uint64_t powmod_x(std::uint64_t e, std::uint64_t poly, unsigned degree) {
    std::uint64_t result = 1;
    std::uint64_t base = degree == 1 ? (2 ^ poly) & 1u : 2; // x mod poly
    while (e) {
        if (e & 1u) result = mulmod(result, base, poly, degree);
        base = mulmod(base, base, poly, degree);
        e >>= 1;
    }
    return result;
}

std::vector<std::uint64_t> prime_factors(std::uint64_t n) {
    std::vector<std::uint64_t> f;
    for (std::uint64_t p = 2; p * p <= n; ++p) {
        if (n % p == 0) {
            f.push_back(p);
            while (n % p == 0) n /= p;
        }
    }
    if (n > 1) f.push_back(n);
    return f;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

} // namespace

bool is_primitive(std::uint64_t poly, unsigned degree) {
    if (degree == 0 || degree > 40) return false;
    if (!(poly & 1u) || !((poly >> degree) & 1u) || (poly >> (degree + 1))) return false;
    const std::uint64_t order = (std::uint64_t{1} << degree) - 1;
    if (powmod_x(order, poly, degree) != 1) return false;
    for (std::uint64_t p : prime_factors(order)) {
        if (powmod_x(order / p, poly, degree) == 1) return false;
    }
    return true;
}

std::vector<PrimitivePolynomial> primitive_polynomials(std::size_t count) {
    std::vector<PrimitivePolynomial> out;
    out.reserve(count);
    for (unsigned s = 1; out.size() < count; ++s) {
        if (s > 31) throw std::runtime_error("Too many Sobol dimensions requested.");
        for (std::uint32_t a = 0; a < (std::uint32_t{1} << (s - 1)) && out.size() < count; ++a) {
            const std::uint64_t poly = (std::uint64_t{1} << s) | (std::uint64_t{a} << 1) | 1u;
            if (is_primitive(poly, s)) out.push_back({s, a});
        }
    }
    return out;
}

SobolSequence::SobolSequence(std::size_t dims, std::uint64_t scramble_seed)
    : dims_(dims), directions_(dims * 32), state_(dims, 0), shift_(dims, 0) {
    if (dims == 0) throw std::invalid_argument("Sobol sequence needs at least one dimension.");

    // Dimension 0: van der Corput.
    for (unsigned k = 0; k < 32; ++k) directions_[k] = std::uint32_t{1} << (31 - k);

    const auto polys = dims > 1 ? primitive_polynomials(dims - 1) : std::vector<PrimitivePolynomial>{};
    std::mt19937_64 init_rng(0x5EEDF00Dull);

    for (std::size_t d = 1; d < dims; ++d) {
        const auto [s, a] = polys[d - 1];
        std::uint32_t m[33] = {};
        if (d - 1 < kJoeKuoCount) {
            const auto& e = kJoeKuo[d - 1];
            if (e.degree != s || e.a != a) throw std::logic_error("Sobol polynomial table mismatch.");
            for (unsigned k = 1; k <= s; ++k) m[k] = e.m[k - 1];
        } else {
            for (unsigned k = 1; k <= s; ++k) {
                // Random odd integer below 2^k.
                m[k] = static_cast<std::uint32_t>(((init_rng() % (std::uint64_t{1} << (k - 1))) << 1) | 1u);
            }
        }
        for (unsigned k = s + 1; k <= 32; ++k) {
            std::uint32_t v = m[k - s] ^ (m[k - s] << s);
            for (unsigned i = 1; i < s; ++i) {
                if ((a >> (s - 1 - i)) & 1u) v ^= m[k - i] << i;
            }
            m[k] = v;
        }
        for (unsigned k = 1; k <= 32; ++k) directions_[d * 32 + (k - 1)] = m[k] << (32 - k);
    }

    if (scramble_seed != 0) {
        std::uint64_t x = scramble_seed;
        for (std::size_t d = 0; d < dims; ++d) {
            x = splitmix64(x);
            shift_[d] = static_cast<std::uint32_t>(x >> 32);
        }
    }
}

void SobolSequence::next(std::span<double> out) {
    if (out.size() < dims_) throw std::invalid_argument("Sobol output buffer too small.");
    if (index_ > 0) {
        // Gray code: flip the direction of the lowest zero bit of (index - 1).
        const unsigned c = static_cast<unsigned>(std::countr_one(index_ - 1));
        if (c >= 32) throw std::overflow_error("Sobol sequence exhausted (2^32 points).");
        for (std::size_t d = 0; d < dims_; ++d) state_[d] ^= directions_[d * 32 + c];
    }
    ++index_;
    constexpr double kScale = 1.0 / 4294967296.0; // 2^-32
    for (std::size_t d = 0; d < dims_; ++d) {
        // Mid-point of the 2^-32 cell keeps u strictly inside (0, 1).
        out[d] = (static_cast<double>(state_[d] ^ shift_[d]) + 0.5) * kScale;
    }
}

void SobolSequence::skip_to(std::uint64_t index) {
    if (index >= (std::uint64_t{1} << 32)) throw std::overflow_error("Sobol skip_to beyond 2^32 points.");
    // After next() has produced point i, state_ holds the XOR of the directions selected by the
    // bits of gray(i) = i ^ (i >> 1). next() at index_ = index moves from gray(index - 1).
    std::fill(state_.begin(), state_.end(), 0u);
    index_ = index;
    if (index == 0) return;
    const std::uint64_t g = (index - 1) ^ ((index - 1) >> 1);
    for (unsigned k = 0; k < 32; ++k) {
        if ((g >> k) & 1u) {
            for (std::size_t d = 0; d < dims_; ++d) state_[d] ^= directions_[d * 32 + k];
        }
    }
}

std::vector<double> SobolSequence::next() {
    std::vector<double> out(dims_);
    next(out);
    return out;
}

} // namespace rvx::math
