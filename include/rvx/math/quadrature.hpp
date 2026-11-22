#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace rvx::math {

namespace detail {
// Gauss-Kronrod 7/15 nodes and weights on [-1, 1] (QUADPACK qk15).
inline constexpr double kXgk[8] = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                                   0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                                   0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                                   0.207784955007898467600689403773245, 0.000000000000000000000000000000000};
inline constexpr double kWgk[8] = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                                   0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                                   0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                                   0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
inline constexpr double kWg[4] = {0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
                                  0.381830050505118944950369775488975, 0.417959183673469387755102040816327};

struct Segment {
    double a, b, value, err;
};

// One G7-K15 rule on [a, b]; err = |K15 - G7| (a conservative bound for smooth integrands:
// K15 is exact for degree-22 polynomials, so its true error is usually orders of magnitude smaller).
template <class F>
Segment gk15(F& f, double a, double b) {
    const double c = 0.5 * (a + b), h = 0.5 * (b - a);
    const double fc = f(c);
    double rk = fc * kWgk[7];
    double rg = fc * kWg[3];
    for (int j = 0; j < 7; ++j) {
        const double dx = h * kXgk[j];
        const double s = f(c - dx) + f(c + dx);
        rk += kWgk[j] * s;
        if (j % 2 == 1) rg += kWg[j / 2] * s;
    }
    return {a, b, rk * h, std::abs((rk - rg) * h)};
}
} // namespace detail

// Globally adaptive Gauss-Kronrod (7/15) quadrature of f on [a, b] (QUADPACK qag strategy):
// repeatedly bisect the segment with the largest error estimate until the summed estimate is
// below abs_tol or max_segments is reached.
template <class F>
double integrate_adaptive(F&& f, double a, double b, double abs_tol = 1e-12, int max_segments = 500) {
    std::vector<detail::Segment> segs;
    segs.reserve(64);
    segs.push_back(detail::gk15(f, a, b));
    double total_err = segs[0].err;
    auto cmp = [](const detail::Segment& l, const detail::Segment& r) { return l.err < r.err; };
    while (total_err > abs_tol && static_cast<int>(segs.size()) < max_segments) {
        std::pop_heap(segs.begin(), segs.end(), cmp);
        const detail::Segment worst = segs.back();
        segs.pop_back();
        const double m = 0.5 * (worst.a + worst.b);
        const detail::Segment l = detail::gk15(f, worst.a, m);
        const detail::Segment r = detail::gk15(f, m, worst.b);
        segs.push_back(l);
        std::push_heap(segs.begin(), segs.end(), cmp);
        segs.push_back(r);
        std::push_heap(segs.begin(), segs.end(), cmp);
        total_err = 0.0;
        for (const auto& s : segs) total_err += s.err; // re-sum: avoids drift from subtraction
    }
    double sum = 0.0;
    for (const auto& s : segs) sum += s.value;
    return sum;
}

} // namespace rvx::math
