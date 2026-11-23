// Phase 3: the approximate European swaption (frozen gradient, projected skew, skew averaging): gradient, quadrature, G2++ limit (acceptance 2c),
// skew direction (acceptance 6), continuity at b = 0, the displaced-diffusion formula and input validation (part of 8).
// The comparison with the model's own Monte Carlo (acceptance 5) is in test_mc_cheyette.cpp.
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/cheyette_swaption.hpp"
#include "rvx/model/g2pp.hpp"
#include "rvx/trade/swaption.hpp"

#include "cheyette_test_support.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;
using model::CheyetteModel;
using model::CheyetteSwaptionApprox;
using model::CheyetteY;
using trade::FixedLeg;

namespace {

constexpr double kPi = 3.14159265358979323846;

CheyetteModel make(double b, bool flat_lambda = false) {
    return CheyetteModel(test::sample_curve(), flat_lambda ? test::cheyette_const_params(0.0085, b) : test::cheyette_params(b));
}

// Gauss-Legendre nodes / weights on [-1, 1] by Newton on P_n.
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.assign(static_cast<std::size_t>(n), 0.0);
    w.assign(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), pp = 1.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[static_cast<std::size_t>(i)] = z;
        w[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
}

// int_a^b f(z) dz with n-point Gauss-Legendre
template <class F>
double integrate(F&& f, double a, double b, int n = 200) {
    static std::vector<double> x, w;
    static int cached = 0;
    if (cached != n) {
        gauss_legendre(n, x, w);
        cached = n;
    }
    double s = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) s += w[i] * f(0.5 * (b - a) * x[i] + 0.5 * (b + a));
    return 0.5 * (b - a) * s;
}

} // namespace

TEST(CheyetteSwaption, ForwardAnnuityAndSwapRateAtTheOrigin) {
    const auto curve = test::sample_curve();
    const CheyetteModel m = make(10.0);
    for (const FixedLeg leg : {FixedLeg{1.0, 6.0, 1}, FixedLeg{5.0, 15.0, 2}, FixedLeg{0.5, 3.5, 4}}) {
        const CheyetteSwaptionApprox ap(m, leg);
        const auto ref = trade::leg_par_rate(curve, leg);
        EXPECT_NEAR(ap.forward(), ref.forward, 1e-14);
        EXPECT_NEAR(ap.annuity(), ref.annuity, 1e-14);
        EXPECT_EQ(ap.expiry(), leg.start);
        EXPECT_NEAR(model::cheyette_swap_rate(m, leg, 0.0, 0.0, 0.0, CheyetteY{}), ref.forward, 1e-14); // S(0, 0, 0) is the curve forward
        EXPECT_GT(ap.total_variance(), 0.0);
        EXPECT_NEAR(ap.gaussian_vol() * std::sqrt(leg.start), std::sqrt(ap.total_variance()), 1e-15);
    }
}

TEST(CheyetteSwaption, GradientMatchesFiniteDifferencesAndTheKernel) {
    const CheyetteModel m = make(10.0);
    const FixedLeg leg{8.0, 15.0, 1};
    const double h = 1e-6;
    for (double t : {0.3, 2.5, 7.9}) {
        CheyetteY y = m.y_bar(t);
        y.y11 *= 1.3;
        y.y12 *= 0.7;
        y.y22 *= 1.1; // an arbitrary (symmetric) y: the analytic gradient is valid for any state
        for (const std::array<double, 2>& x : {std::array<double, 2>{0.0, 0.0}, std::array<double, 2>{0.012, -0.004}}) {
            const auto g = model::cheyette_swap_rate_gradient(m, leg, t, x[0], x[1], y);
            const double d1 = (model::cheyette_swap_rate(m, leg, t, x[0] + h, x[1], y) - model::cheyette_swap_rate(m, leg, t, x[0] - h, x[1], y)) / (2 * h);
            const double d2 = (model::cheyette_swap_rate(m, leg, t, x[0], x[1] + h, y) - model::cheyette_swap_rate(m, leg, t, x[0], x[1] - h, y)) / (2 * h);
            // central difference error ~ h^2 f'''/6 ~ 1e-12 relative, rounding 1e-16 S / h ~ 1e-11: 1e-8 relative is generous
            EXPECT_NEAR(g[0], d1, 1e-8 * std::abs(g[0])) << "t " << t;
            EXPECT_NEAR(g[1], d2, 1e-8 * std::abs(g[1])) << "t " << t;
        }
        // the kernel used in the integrals: gradient at (0, y_bar), sigma_S = || q^T sigma_r(t, 0) ||, beta = 1^T y_bar q / (q^T y_bar q)
        const auto proj = model::cheyette_swap_projection(m, leg, t);
        const CheyetteY yb = m.y_bar(t);
        const auto gq = model::cheyette_swap_rate_gradient(m, leg, t, 0.0, 0.0, yb);
        EXPECT_NEAR(proj.q1, gq[0], 1e-12 * std::abs(gq[0]));
        EXPECT_NEAR(proj.q2, gq[1], 1e-12 * std::abs(gq[1]));
        const Eigen::Vector2d q(gq[0], gq[1]);
        EXPECT_NEAR(proj.sigma_s, (q.transpose() * m.sigma_r(t, 0.0, 0.0)).norm(), 1e-12 * proj.sigma_s);
        const Eigen::Vector2d one(1.0, 1.0);
        EXPECT_NEAR(proj.beta, (one.transpose() * yb.matrix() * q).value() / (q.transpose() * yb.matrix() * q).value(), 1e-12 * std::abs(proj.beta));
    }
}

namespace {

// Independent evaluation of V, beta_avg and mu(T_e) of the approximation (steps 2-4 with the centring of 3b): midpoint scheme with 1/200-year steps
// (V and b_bar: error O(h^2), v at the midpoint = start + half a step of sigma_S^2 l^2), the ODE for m = E^A[x] by RK4 on half steps with the
// kernel read from cheyette_swap_projection / y_bar (a different code path from the integrals in the library).
struct Independent {
    double V{}, beta_avg{}, mu_end{};
};
Independent independent_integrals(const CheyetteModel& m, const FixedLeg& leg) {
    const auto& p = m.params();
    const double k[2] = {p.kappa1, p.kappa2}, c_rho = p.c * p.rho, c2 = p.c * p.c;
    auto rhs = [&](double t, double lam, const double mm[2], double out[2]) {
        const auto pr = model::cheyette_swap_projection(m, leg, t);
        const auto y = m.y_bar(t);
        out[0] = y.y11 + y.y12 - lam * lam * (pr.ghat1 + c_rho * pr.ghat2) - k[0] * mm[0];
        out[1] = y.y12 + y.y22 - lam * lam * (c_rho * pr.ghat1 + c2 * pr.ghat2) - k[1] * mm[1];
    };
    auto rk4 = [&](double t, double hs, double lam, double mm[2]) {
        double k1[2], k2[2], k3[2], k4[2], tmp[2];
        rhs(t, lam, mm, k1);
        for (int i = 0; i < 2; ++i) tmp[i] = mm[i] + 0.5 * hs * k1[i];
        rhs(t + 0.5 * hs, lam, tmp, k2);
        for (int i = 0; i < 2; ++i) tmp[i] = mm[i] + 0.5 * hs * k2[i];
        rhs(t + 0.5 * hs, lam, tmp, k3);
        for (int i = 0; i < 2; ++i) tmp[i] = mm[i] + hs * k3[i];
        rhs(t + hs, lam, tmp, k4);
        for (int i = 0; i < 2; ++i) mm[i] += hs / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    };
    const double T = leg.start;
    const int n = static_cast<int>(std::ceil(T * 200.0));
    const double h = T / n;
    double mm[2] = {0.0, 0.0}, v = 0.0, num = 0.0;
    for (int i = 0; i < n; ++i) {
        const double tmid = (i + 0.5) * h, lam = m.lambda(tmid); // steps never straddle a knot (knots are integers, h divides 1 or T is a multiple of 1/200)
        rk4(i * h, 0.5 * h, lam, mm);
        const auto pr = model::cheyette_swap_projection(m, leg, tmid);
        const double lev = std::max(1.0 + p.b * (mm[0] + mm[1]), p.phi_min);
        const double sc = pr.sigma_s * pr.sigma_s * lev * lev;
        num += h * (pr.beta / lev) * sc * (v + 0.5 * h * sc);
        v += h * sc;
        rk4(tmid, 0.5 * h, lam, mm);
    }
    return {v, num / (0.5 * v * v), mm[0] + mm[1]};
}

} // namespace

TEST(CheyetteSwaption, QuadratureIsConvergedAndMatchesIndependentIntegrals) {
    // (a) the default panels (1 year, 4 Gauss-Legendre nodes) against 0.05-year panels: V, the averaged beta / l and mu(T_e) agree to 1e-8 relative
    //     (observed <= 3e-10);
    // (b) b = 0 (no centring): V against an independent composite 6-point Gauss-Legendre integral of sigma_S^2 from cheyette_swap_projection (~1e-13);
    // (c) b = +-10: V, beta_avg and mu(T_e) against independent_integrals above (midpoint scheme, 1/200-year steps: 1e-4 relative stated tolerance for
    //     V and beta_avg, whose error is O(h^2); RK4 for mu: 1e-6).
    for (const double b : {10.0, -10.0, 0.0}) {
        const CheyetteModel m = make(b);
        for (const FixedLeg leg : {FixedLeg{10.0, 20.0, 1}, FixedLeg{2.0, 7.0, 2}, FixedLeg{0.25, 5.25, 1}}) {
            const CheyetteSwaptionApprox ap(m, leg);
            model::CheyetteApproxOptions fine;
            fine.max_panel = 0.05;
            const CheyetteSwaptionApprox ref(m, leg, fine);
            EXPECT_NEAR(ap.total_variance() / ref.total_variance(), 1.0, 1e-8);
            EXPECT_NEAR(ap.beta_average() / ref.beta_average(), 1.0, 1e-8);
            EXPECT_NEAR(ap.centring_mu() / ref.centring_mu(), 1.0, 1e-8);

            const double T = leg.start;
            if (b == 0.0) {
                const int n_panels = static_cast<int>(std::ceil(T / 0.05));
                const double hp = T / n_panels;
                double v_ind = 0.0;
                for (int i = 0; i < n_panels; ++i) {
                    // panel edges are multiples of hp; the knots (integers) are panel edges up to rounding, nodes are interior so lambda(t) is unambiguous
                    v_ind += integrate([&](double t) { const double s = model::cheyette_swap_projection(m, leg, t).sigma_s; return s * s; }, i * hp, (i + 1) * hp, 6);
                }
                EXPECT_NEAR(ap.total_variance() / v_ind, 1.0, 1e-10) << "T " << T;
            }
            const Independent ind = independent_integrals(m, leg);
            EXPECT_NEAR(ap.total_variance() / ind.V, 1.0, 1e-4) << "b " << b << " T " << T;
            EXPECT_NEAR(ap.beta_average() / ind.beta_avg, 1.0, 1e-4) << "b " << b << " T " << T;
            EXPECT_NEAR(ap.centring_mu() / ind.mu_end, 1.0, 1e-6) << "b " << b << " T " << T;
            if (b == 10.0 && T == 10.0) std::printf("[ centre ] 10y expiry, 10y tenor: mu(T_e) = E^A[x1 + x2] = %.2f bp\n", 1e4 * ap.centring_mu());
        }
    }
}

TEST(CheyetteSwaption, GaussianLimitAgainstG2ppClosedForm) {
    // Acceptance 2c: b = 0 (b_bar = 0 exactly: the formula is Bachelier with sigma^2 T = V, flat in strike) against the G2++ closed form of the same model
    // (a = kappa1, b = kappa2, sigma = lambda, eta = c lambda). The gap is the curve-induced skew of the Gaussian model (the swap rate is convex in
    // the state, the frozen gradient ignores it): measured ATM <= 0.15 bp, 0.32 bp at +-40, 0.58 bp at +-100 and 1.02 bp at +-200 over expiries 1-10y
    // and tenors 2-10y, i.e. below the expected 0.5 bp only for |offset| <~ 80 bp. Asserted: gap <= 0.2 + 0.0045 |offset_bp| bp (a straight line through
    // the measured envelope with 8-18% margin; ~0.35 bp per 100 bp is the G2++ smile slope). Strikes >= 40 bp from ATM (Phase 2's oracle note); OTM side.
    const auto curve = test::sample_curve();
    const double lambda = 0.0085;
    const CheyetteModel m = make(0.0, true);
    const auto& p = m.params();
    const model::G2pp g2(curve, {p.kappa1, p.kappa2, lambda, p.c * lambda, p.rho});
    double worst_by_off[7] = {};
    const double offs[7] = {-200, -100, -40, 0, 40, 100, 200};
    for (double e : {1.0, 2.0, 5.0, 10.0}) {
        for (double ten : {2.0, 5.0, 10.0}) {
            const CheyetteSwaptionApprox ap(m, FixedLeg{e, e + ten, 1});
            const double flat = ap.gaussian_vol();
            for (int i = 0; i < 7; ++i) {
                if (offs[i] == 0.0) continue;
                const double K = ap.forward() + 1e-4 * offs[i];
                EXPECT_NEAR(ap.implied_vol(K) / flat, 1.0, 1e-9); // exactly flat at b = 0
                const bool payer = offs[i] > 0.0;
                const double pg = g2.swaption(model::SwaptionSpec::regular(e, ten, K, payer));
                const double vg = model::bachelier_implied_vol(pg, ap.forward(), K, e, ap.annuity(), payer);
                const double gap_bp = 1e4 * std::abs(ap.implied_vol(K) - vg);
                worst_by_off[i] = std::max(worst_by_off[i], gap_bp);
                EXPECT_LE(gap_bp, 0.2 + 0.0045 * std::abs(offs[i])) << "expiry " << e << " tenor " << ten << " offset " << offs[i];
            }
        }
    }
    std::printf("[ g2pp   ] worst |approx - G2++| vol gap (bp) by offset -200/-100/-40/+40/+100/+200: %.2f %.2f %.2f %.2f %.2f %.2f\n", worst_by_off[0], worst_by_off[1],
                worst_by_off[2], worst_by_off[4], worst_by_off[5], worst_by_off[6]);
}

TEST(CheyetteSwaption, SkewDirection) {
    // Acceptance 6: b > 0 gives implied normal vols strictly increasing in strike, b < 0 strictly decreasing; b = 0 is flat in the approximation, and the exact
    // b = 0 model (G2++) has only the curve-induced skew, which is bounded: |vol(+100) - vol(-100)| < 1.0 bp for expiries 1-10y, tenors 5-10y (measured <= 0.86 bp).
    for (double b : {-10.0, -1.0, 1.0, 10.0, 25.0}) {
        const CheyetteModel m = make(b);
        for (const FixedLeg leg : {FixedLeg{1.0, 6.0, 1}, FixedLeg{5.0, 15.0, 1}}) {
            const CheyetteSwaptionApprox ap(m, leg);
            double prev = b > 0 ? -1.0 : 1e9;
            for (int off = -200; off <= 200; off += 50) {
                const double v = ap.implied_vol(ap.forward() + 1e-4 * off);
                if (b > 0) EXPECT_GT(v, prev) << "b " << b << " offset " << off;
                else EXPECT_LT(v, prev) << "b " << b << " offset " << off;
                prev = v;
            }
        }
    }
    const auto curve = test::sample_curve();
    const double lambda = 0.0085;
    const auto& p = make(0.0, true).params();
    const model::G2pp g2(curve, {p.kappa1, p.kappa2, lambda, p.c * lambda, p.rho});
    double worst = 0.0;
    for (double e : {1.0, 2.0, 5.0, 10.0}) {
        for (double ten : {5.0, 10.0}) {
            const double F = trade::leg_par_rate(curve, FixedLeg{e, e + ten, 1}).forward, A = trade::leg_par_rate(curve, FixedLeg{e, e + ten, 1}).annuity;
            auto vol = [&](double off) {
                const bool payer = off > 0;
                const double K = F + 1e-4 * off;
                return model::bachelier_implied_vol(g2.swaption(model::SwaptionSpec::regular(e, ten, K, payer)), F, K, e, A, payer);
            };
            worst = std::max(worst, 1e4 * std::abs(vol(100.0) - vol(-100.0)));
        }
    }
    EXPECT_LT(worst, 1.0);
    std::printf("[ skew   ] exact b = 0 model: worst |vol(+100) - vol(-100)| = %.2f bp\n", worst);
}

TEST(CheyetteSwaption, PriceIsContinuousAcrossZeroSkew) {
    // |b_bar| sqrt(V) < 1e-6 switches to Bachelier. Just below (0.6e-6) and just above (1.4e-6) the switch the price agrees with b = 0 to 1e-8 relative
    // (at the money the formulas differ by O((b_bar sqrt V)^2) ~ 2e-12 plus Black rounding at tiny total vol ~3e-10; away from the money by the genuine
    // first-order smile term b_bar (K - F) that the Bachelier branch drops, observed <= 1.4 b_bar (K - F); and with the centring of step 3b the total
    // variance itself moves at first order in b (V ~ V_0 (1 + 2 b mu)), so the tolerance is 1e-8 + 4 |b_bar (K - F)| + 3 |b mu(T_e)|).
    const FixedLeg leg{5.0, 10.0, 1};
    const CheyetteSwaptionApprox base(make(1.0), leg);
    const double unit = base.skew() * std::sqrt(base.total_variance()); // b_bar sqrt(V) for b = 1
    const CheyetteSwaptionApprox zero(make(0.0), leg);
    for (double target : {0.6e-6, 1.4e-6}) {
        for (double sign : {1.0, -1.0}) {
            const CheyetteSwaptionApprox ap(make(sign * target / unit), leg);
            for (double off : {-100.0, 0.0, 60.0}) {
                const double K = ap.forward() + 1e-4 * off;
                for (bool payer : {true, false}) {
                    const double p0 = zero.price(K, payer).price, p1 = ap.price(K, payer).price;
                    EXPECT_NEAR(p1 / p0, 1.0, 1e-8 + 4.0 * std::abs(ap.skew() * (K - ap.forward())) + 3.0 * std::abs((sign * target / unit) * ap.centring_mu())) << "b_bar sqrt V " << sign * target << " offset " << off << (payer ? " payer" : " receiver");
                }
            }
        }
    }
}

TEST(CheyetteSwaption, DisplacedDiffusionFormulaMatchesNumericalIntegration) {
    // price = A E[(S_T - K)^+] with S_T = F + (Y - 1) / b_bar, Y lognormal with unit mean and vol |b_bar| sqrt(V): integrated over the normal variate by
    // 200-node Gauss-Legendre on both sides of the kink (relative tolerance 1e-10), including strikes with K_Y <= 0 (intrinsic payer / zero receiver), and
    // payer - receiver = A (F - K).
    const FixedLeg leg{5.0, 10.0, 1};
    for (double b : {25.0, -25.0, 10.0, -3.0}) {
        const CheyetteSwaptionApprox ap(make(b), leg);
        const double bb = ap.skew(), sig = std::abs(bb) * std::sqrt(ap.total_variance());
        for (double off : {-480.0, -150.0, -50.0, 0.0, 80.0, 200.0}) {
            const double K = ap.forward() + 1e-4 * off;
            if (K < 0.0) continue;
            for (bool payer : {true, false}) {
                auto payoff = [&](double z) {
                    const double Y = std::exp(-0.5 * sig * sig + sig * z);
                    const double S = ap.forward() + (Y - 1.0) / bb;
                    return std::exp(-0.5 * z * z) / std::sqrt(2.0 * kPi) * std::max(payer ? S - K : K - S, 0.0);
                };
                // kink at Y = K_Y
                const double k_y = 1.0 + bb * (K - ap.forward());
                const double zk = k_y > 0.0 ? (std::log(k_y) + 0.5 * sig * sig) / sig : -12.0;
                const double zc = std::clamp(zk, -12.0, 12.0);
                const double ref = ap.annuity() * (integrate(payoff, -12.0, zc) + integrate(payoff, zc, 12.0));
                EXPECT_NEAR(ap.price(K, payer).price, ref, 1e-10 * ap.annuity() * 0.01 + 1e-10 * ref) << "b " << b << " offset " << off << (payer ? " payer" : " receiver");
            }
            EXPECT_NEAR(ap.price(K, true).price - ap.price(K, false).price, ap.annuity() * (ap.forward() - K), 1e-12);
        }
    }
}

TEST(CheyetteSwaption, InputValidation) {
    const CheyetteModel m = make(5.0);
    auto bad = [&](auto&& f, const char* what) {
        try {
            f();
            FAIL() << what;
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(what), std::string::npos) << e.what();
        }
    };
    bad([&] { CheyetteSwaptionApprox(m, FixedLeg{0.0, 5.0, 1}); }, "expiry");
    bad([&] { CheyetteSwaptionApprox(m, FixedLeg{3.0, 2.0, 1}); }, "");
    model::CheyetteApproxOptions o;
    o.max_panel = 0.0;
    bad([&] { CheyetteSwaptionApprox(m, FixedLeg{1.0, 5.0, 1}, o); }, "max_panel");
    const CheyetteSwaptionApprox ap(m, FixedLeg{1.0, 5.0, 1});
    bad([&] { (void)ap.price(std::nan("")); }, "strike");
    bad([&] { (void)model::cheyette_swap_projection(m, FixedLeg{1.0, 5.0, 1}, 1.5); }, "t must");
    bad([&] { (void)model::cheyette_swap_rate(m, FixedLeg{1.0, 5.0, 1}, -0.1, 0.0, 0.0, CheyetteY{}); }, "t must");
}
