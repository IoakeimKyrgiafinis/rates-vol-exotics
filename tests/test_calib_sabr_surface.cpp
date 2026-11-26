#include "rvx/calib/sabr_surface_fit.hpp"
#include "rvx/market/swaption_trades.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_cube.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;
using namespace rvx::calib;
using market::SwaptionTrade;
using market::SwaptionTradeType;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Deterministic generator (a 64-bit LCG, top 53 bits) so the scattered data are the same on every platform.
struct Rng {
    std::uint64_t s;
    double u() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(s >> 11) * 0x1p-53;
    }
    double sym() { return 2.0 * u() - 1.0; }
};

// The known pooled surface the trades are generated from. Written out independently of PooledSmile.
struct Truth {
    double rho0 = -0.25, rho1 = 0.04, nu0 = 0.45, gamma = 0.25;
    [[nodiscard]] double rho(double T) const { return std::clamp(rho0 + rho1 * std::log(T), -0.95, 0.95); }
    [[nodiscard]] double nu(double T) const { return nu0 * std::pow(T, -gamma); }
};

double window(double b) { return std::max(std::min(0.25, b / 3.0), 0.15 * b); } // expiry window of the companion counterparty-credit-risk project

// A trade whose market vol is the Hagan normal vol of the ATM-exact SABR smile (atm_bp at its own T and F).
SwaptionTrade make_trade(const Truth& tr, double atm_bp, double T, double tenor, double F, double offset_bp, double notional,
                         SwaptionTradeType type = SwaptionTradeType::Payer) {
    SwaptionTrade t;
    t.expiry = T;
    t.tenor = tenor;
    t.forward = F;
    t.strike = F + 1e-4 * offset_bp;
    t.notional = notional;
    t.type = type;
    const double rho = tr.rho(T), nu = tr.nu(T);
    const double alpha = vol::sabr_atm_alpha(F, T, 1e-4 * atm_bp, 0.0, rho, nu);
    t.normal_vol = vol::sabr_normal_vol(F, t.strike, T, {alpha, 0.0, rho, nu, 0.0});
    return t;
}

struct CellSpec {
    double expiry, tenor, atm_bp;
    int n;
};

// Six observed cells, scattered like the real data: T inside the bucket window, tenor within +-0.4 y of the bucket, own
// forward, strikes -150..+150 bp (the first trade of each cell is within 50 bp of ATM), notionals spread over a decade so
// that the weight cap bites. Cells: 3m10y, 1y2y, 1y10y, 1y30y, 3y10y, 5y5y (rows 0.5, 2, 7, 10 empty).
const std::vector<CellSpec> kCells = {{0.25, 10, 105.0, 24}, {1, 2, 98.0, 20}, {1, 10, 88.0, 28},
                                      {1, 30, 72.0, 22},     {3, 10, 82.0, 20}, {5, 5, 86.0, 18}};

std::vector<SwaptionTrade> clean_trades(const Truth& tr = {}) {
    Rng rng{12345};
    std::vector<SwaptionTrade> out;
    for (const auto& c : kCells)
        for (int k = 0; k < c.n; ++k) {
            const double T = c.expiry + 0.8 * rng.sym() * window(c.expiry);
            const double n = c.tenor + 0.4 * rng.sym();
            const double F = 0.04 + 0.003 * rng.sym();
            const double off = k == 0 ? 10.0 : 150.0 * rng.sym();
            const double notional = 5e6 * std::floor(1.0 + 20.0 * rng.u());
            const auto type = k % 7 == 3 ? SwaptionTradeType::Straddle : k % 2 ? SwaptionTradeType::Receiver : SwaptionTradeType::Payer;
            out.push_back(make_trade(tr, c.atm_bp, T, n, F, off, notional, type));
        }
    return out;
}

// clean_trades plus junk that must not matter: 2 unassigned trades (expiry 1.6 is in no window, tenor 3.5 is 1.5 from both
// neighbours), 2 trades alone in cell 2y5y (below min_cell_trades) and 3 trades in cell 7y10y that all sit 100+ bp away from
// the forward (no trade within the ATM window), all with absurd vols.
std::vector<SwaptionTrade> trades_with_junk(const Truth& tr = {}) {
    auto t = clean_trades(tr);
    auto junk = [&](double T, double tenor, double off) {
        auto x = make_trade(tr, 90.0, T, tenor, 0.04, off, 1e8);
        x.normal_vol = 0.03; // 300 bp
        t.push_back(x);
    };
    junk(1.6, 10.0, 0.0);
    junk(1.0, 3.5, 0.0);
    junk(2.0, 5.0, 0.0);
    junk(2.1, 5.2, 20.0);
    junk(7.0, 10.0, 100.0);
    junk(7.1, 10.0, -110.0);
    junk(6.9, 9.8, 140.0);
    return t;
}



void expect_invalid(const std::vector<SwaptionTrade>& t, const std::string& needle, const SurfaceFitOptions& o = {}) {
    try {
        (void)fit_sabr_surface(t, o);
        FAIL() << "expected std::invalid_argument mentioning '" << needle << "'";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
    }
}

// The fit of the junk-augmented data set, computed once (a few ms; shared by the cube / support tests).
const SurfaceFitResult& shared_fit() {
    static const SurfaceFitResult fit = fit_sabr_surface(trades_with_junk());
    return fit;
}

} // namespace

// ---- acceptance 2: noise-free recovery -------------------------------------------------------------------------------

TEST(SabrSurfaceFit, RecoversKnownSurfaceFromScatteredTrades) {
    const Truth tr;
    const auto trades = trades_with_junk(tr);
    const auto& fit = shared_fit();

    EXPECT_EQ(fit.status, CalibrationStatus::Converged);
    EXPECT_EQ(fit.n_observed(), 6u);
    // Tolerances: the data are exact, so the LM drives the weighted residuals to its 1e-20 relative cost stop (below 1e-9 bp per
    // trade) and the parameter error is that residual divided by the vol sensitivity to the parameter (O(1e2 bp per unit)):
    // 1e-6 on the parameters and 1e-8 bp on the trade vols, as the spec asks.
    EXPECT_NEAR(fit.pooled.rho0, tr.rho0, 1e-6);
    EXPECT_NEAR(fit.pooled.rho1, tr.rho1, 1e-6);
    EXPECT_NEAR(fit.pooled.nu0, tr.nu0, 1e-6);
    EXPECT_NEAR(fit.pooled.gamma, tr.gamma, 1e-6);
    for (const auto& c : kCells) {
        const auto i = static_cast<std::size_t>(std::find(fit.expiries.begin(), fit.expiries.end(), c.expiry) - fit.expiries.begin());
        const auto j = static_cast<std::size_t>(std::find(fit.tenors.begin(), fit.tenors.end(), c.tenor) - fit.tenors.begin());
        const auto& cell = fit.cell(i, j);
        EXPECT_TRUE(cell.observed);
        EXPECT_EQ(cell.method, FillMethod::Observed);
        EXPECT_EQ(cell.count, c.n);
        EXPECT_NEAR(1e4 * cell.atm_vol, c.atm_bp, 1e-6);
        EXPECT_LT(cell.rmse_bp, 1e-8);
        EXPECT_NEAR(cell.rho, tr.rho(c.expiry), 1e-6); // pooled functions at the node expiry
        EXPECT_NEAR(cell.nu, tr.nu(c.expiry), 1e-6);
    }
    // 132 clean trades are used; 2 unassigned, 5 excluded (cells 2y5y and 7y10y)
    EXPECT_EQ(fit.n_trades, trades.size());
    EXPECT_EQ(fit.n_used, 132u);
    EXPECT_EQ(fit.n_unassigned, 2u);
    EXPECT_EQ(fit.n_excluded, 5u);
    ASSERT_EQ(fit.residuals.size(), 132u);
    for (const auto& r : fit.residuals) {
        EXPECT_NEAR(r.residual_bp, 0.0, 1e-8);
        EXPECT_NEAR(r.model_vol_bp, 1e4 * trades[r.trade].normal_vol, 1e-8);
        EXPECT_DOUBLE_EQ(r.market_vol_bp, 1e4 * trades[r.trade].normal_vol);
        EXPECT_LT(r.trade, 132u); // junk trades are appended after the clean ones and never used
    }
    EXPECT_LT(fit.weighted_rmse_bp, 1e-8);
    EXPECT_TRUE(fit.at_bound.empty());
    EXPECT_EQ(fit.n_rho_clipped, 0);
}

TEST(SabrSurfaceFit, LeastSquaresAndHuberAgreeOnCleanData) {
    const Truth tr;
    const auto trades = clean_trades(tr);
    SurfaceFitOptions o;
    o.loss = SurfaceLoss::LeastSquares;
    const auto ls = fit_sabr_surface(trades, o);
    EXPECT_EQ(ls.status, CalibrationStatus::Converged);
    EXPECT_NEAR(ls.pooled.rho0, tr.rho0, 1e-6);
    EXPECT_NEAR(ls.pooled.nu0, tr.nu0, 1e-6);
    EXPECT_NEAR(ls.pooled.gamma, tr.gamma, 1e-6);
    EXPECT_EQ(ls.loss, SurfaceLoss::LeastSquares);
}

TEST(SabrSurfaceFit, WeightCapIsTheNearestRankPercentileOfSqrtNotional) {
    const auto trades = trades_with_junk();
    const auto& fit = shared_fit();
    // independent computation over the assigned trades (all but the 2 unassigned ones): nearest rank ceil(0.9 n), 1-based
    std::vector<double> w;
    for (std::size_t t = 0; t < trades.size(); ++t)
        if (fit.trade_cell[t] >= 0) w.push_back(std::sqrt(trades[t].notional));
    std::sort(w.begin(), w.end());
    ASSERT_EQ(w.size(), 137u);
    const auto rank = static_cast<std::size_t>(std::ceil(0.9 * static_cast<double>(w.size())));
    EXPECT_EQ(rank, 124u);
    EXPECT_DOUBLE_EQ(fit.weight_cap, w[rank - 1]);
    EXPECT_LE(fit.weight_cap, 1e4); // the largest notional of the data is 1e8 (sqrt 1e4)
    // the normalised weights of used trades have mean 1 and the capped ratio is preserved
    double sum = 0.0;
    for (const auto& r : fit.residuals) sum += r.weight;
    EXPECT_NEAR(sum / static_cast<double>(fit.residuals.size()), 1.0, 1e-12);
    for (const auto& r : fit.residuals) {
        const double raw = std::min(std::sqrt(trades[r.trade].notional), fit.weight_cap);
        const double first = std::min(std::sqrt(trades[fit.residuals.front().trade].notional), fit.weight_cap);
        EXPECT_NEAR(r.weight / fit.residuals.front().weight, raw / first, 1e-12);
    }
}

// ---- acceptance 3: Huber vs least squares with one gross outlier ----------------------------------------------------

namespace {
// Largest parameter error of a fit: rho_0, rho_1, nu_0 and gamma in their own units.
double param_error(const SurfaceFitResult& f, const Truth& tr) {
    return std::max({std::abs(f.pooled.rho0 - tr.rho0), std::abs(f.pooled.rho1 - tr.rho1), std::abs(f.pooled.nu0 - tr.nu0),
                     std::abs(f.pooled.gamma - tr.gamma)});
}
} // namespace

TEST(SabrSurfaceFit, HuberLimitsTheInfluenceOfOneGrossOutlier) {
    const Truth tr;
    auto trades = clean_trades(tr);
    // +80 bp on a wing trade of cell 1y10y (cells are generated in kCells order: 1y10y starts at index 24 + 20)
    std::size_t k_out = 0;
    for (std::size_t t = 44; t < 72; ++t)
        if (trades[t].strike - trades[t].forward > 1.0e-2) {
            k_out = t;
            break;
        }
    ASSERT_GT(k_out, 0u);
    trades[k_out].normal_vol += 80e-4;

    SurfaceFitOptions hub, ls;
    ls.loss = SurfaceLoss::LeastSquares;
    const auto fh = fit_sabr_surface(trades, hub);
    const auto fl = fit_sabr_surface(trades, ls);
    const double eh = param_error(fh, tr), el = param_error(fl, tr);
    // The outlier's pull on the estimate is proportional to its score: 2 e for least squares (e ~ 80 bp) and at most 2 delta = 20
    // for Huber, so to first order the Huber shift is delta / 80 = 1/8 of the least-squares shift. Measured here (largest error of
    // rho_0, rho_1, nu_0, gamma, in their own units): Huber 0.013, least squares 0.086 (ratio 6.5). Stated bounds, with margin:
    //   Huber < 0.02, least squares > 0.05, and least squares at least 4x Huber.
    EXPECT_LT(eh, 0.02);
    EXPECT_GT(el, 0.05);
    EXPECT_GT(el, 4.0 * eh);
    // Huber does not chase the outlier: its residual stays within 5 bp of the full +80 bp (measured 79.4 -> |res| ~ 79)
    double rh = 0.0;
    for (const auto& r : fh.residuals)
        if (r.trade == k_out) rh = r.residual_bp;
    EXPECT_NEAR(std::abs(rh), 80.0, 5.0);
    EXPECT_EQ(fh.loss, SurfaceLoss::Huber);
    EXPECT_EQ(fl.loss, SurfaceLoss::LeastSquares);
}

// ---- multi-start ------------------------------------------------------------------------------------------------------------

namespace {
// A weakly identified smile: 6 observed cells of 8 trades (strikes within +-100 bp) with ~20 bp of noise on every vol, seed 2.
// The default single start (rho0 -0.2, rho1 0, nu0 0.4, gamma 0.3) stops in a local minimum (found by a search over seeds).
std::vector<SwaptionTrade> noisy_weak_smile_trades() {
    const Truth tr;
    Rng rng{2 * 7919};
    const std::vector<CellSpec> cells = {{0.25, 10, 105.0, 8}, {1, 2, 98.0, 8}, {1, 10, 88.0, 8}, {1, 30, 72.0, 8}, {3, 10, 82.0, 8}, {5, 5, 86.0, 8}};
    std::vector<SwaptionTrade> out;
    for (const auto& c : cells)
        for (int k = 0; k < c.n; ++k) {
            const double T = c.expiry + 0.8 * rng.sym() * window(c.expiry);
            const double n = c.tenor + 0.4 * rng.sym();
            const double F = 0.04 + 0.003 * rng.sym();
            const double off = k == 0 ? 10.0 : 100.0 * rng.sym();
            const double notional = 5e6 * std::floor(1.0 + 20.0 * rng.u());
            auto t = make_trade(tr, c.atm_bp, T, n, F, off, notional);
            t.normal_vol += 1e-4 * 20.0 * (rng.sym() + rng.sym() + rng.sym()) / std::sqrt(3.0);
            out.push_back(t);
        }
    return out;
}
} // namespace

TEST(SabrSurfaceFit, MultiStartEscapesALocalMinimumOfTheSingleDefaultStart) {
    const auto trades = noisy_weak_smile_trades();
    SurfaceFitOptions single, multi; // multi_start defaults to true
    single.multi_start = false;
    ASSERT_TRUE(multi.multi_start);
    const auto s = fit_sabr_surface(trades, single);
    const auto m = fit_sabr_surface(trades, multi);

    EXPECT_EQ(s.n_starts, 1);
    EXPECT_EQ(s.n_starts_at_best, 1);
    EXPECT_EQ(s.n_starts_failed, 0);
    EXPECT_FALSE(s.has_second_minimum);
    EXPECT_EQ(m.n_starts, 13); // 3 x 2 x 2 grid + the initial guess
    EXPECT_EQ(m.n_starts_failed, 0);
    // measured: single-start cost 3649.8, multi-start 3212.2 (the single start ends at rho1 0.486, the best at rho1 0.163)
    EXPECT_LT(m.cost, 0.95 * s.cost);
    EXPECT_GT(s.cost, 3500.0);
    EXPECT_LT(m.cost, 3300.0);
    EXPECT_GE(m.n_starts_at_best, 2); // the best minimum is reached from several starts (measured 11 of 13)
    EXPECT_LE(m.n_starts_at_best, m.n_starts);
    EXPECT_GT(std::abs(s.pooled.rho1 - m.pooled.rho1), 0.1);
    // the single start of `s` is the last start of the multi-start run, so the multi-start winner can only be better or equal
    EXPECT_LE(m.cost, s.cost);
    EXPECT_EQ(m.status, CalibrationStatus::Converged);
    if (m.has_second_minimum) { // another minimum, worse than the winner and more than 1e-3 away from it in some parameter
        EXPECT_GT(m.second_cost, m.cost);
        const auto& a = m.pooled;
        const auto& b = m.second_pooled;
        EXPECT_GT(std::max({std::abs(a.rho0 - b.rho0), std::abs(a.rho1 - b.rho1), std::abs(a.nu0 - b.nu0), std::abs(a.gamma - b.gamma)}), 1e-3);
    }
}

TEST(SabrSurfaceFit, MultiStartIsDeterministicAndKeepsTheNoiseFreeRecovery) {
    const auto trades = noisy_weak_smile_trades();
    const auto a = fit_sabr_surface(trades);
    const auto b = fit_sabr_surface(trades);
    EXPECT_EQ(a.cost, b.cost); // bit for bit
    EXPECT_EQ(a.pooled.rho0, b.pooled.rho0);
    EXPECT_EQ(a.pooled.rho1, b.pooled.rho1);
    EXPECT_EQ(a.pooled.nu0, b.pooled.nu0);
    EXPECT_EQ(a.pooled.gamma, b.pooled.gamma);
    EXPECT_EQ(a.n_starts_at_best, b.n_starts_at_best);
    EXPECT_EQ(a.has_second_minimum, b.has_second_minimum);
    if (a.has_second_minimum) EXPECT_EQ(a.second_cost, b.second_cost);
    // noise-free data: every start reaches the truth, the multi-start winner is the recovered surface
    const auto& f = shared_fit();
    EXPECT_EQ(f.n_starts, 13);
    EXPECT_EQ(f.n_starts_failed, 0);
    EXPECT_GE(f.n_starts_at_best, 1);
    EXPECT_LT(f.cost, 1e-10);
}

// ---- fit statistics ---------------------------------------------------------------------------------------------------------

TEST(SabrSurfaceFit, FitStatisticsHandComputed) {
    // Ten trades of unit weight in cell 0 with residuals 1, -2, 3, -4, 5, -6, 7, -8, 60, -70 (bp), and cell 1 with two trades.
    SurfaceFitResult fit;
    fit.cells.resize(2);
    fit.loss = SurfaceLoss::Huber;
    fit.huber_delta_bp = 10.0;
    fit.weighted_rmse_bp = 12.5; // stored by the fit; passed through
    const double res[] = {1, -2, 3, -4, 5, -6, 7, -8, 60, -70};
    const double mkt[] = {100, 100, 100, 100, 130, 100, 100, 100, 100, 100}; // cell 0 market vols (bp) for the flat baseline
    for (std::size_t k = 0; k < 10; ++k) fit.residuals.push_back({k, 0, mkt[k] + res[k], mkt[k], res[k], 1.0});
    fit.residuals.push_back({10, 1, 50.0, 50.0, 0.0, 1.0});
    fit.residuals.push_back({11, 1, 50.0, 50.0, 0.0, 1.0});
    const auto st = surface_fit_stats(fit);

    EXPECT_EQ(st.n_used, 12u);
    // |res| ascending: 0 0 1 2 3 4 5 6 7 8 60 70: median (4 + 5) / 2, p90 = nearest rank ceil(10.8) = 11th value
    EXPECT_DOUBLE_EQ(st.median_abs_residual_bp, 4.5);
    EXPECT_DOUBLE_EQ(st.p90_abs_residual_bp, 60.0);
    EXPECT_EQ(st.n_gross, 2u); // 60 and -70
    const double sse = 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64 + 3600 + 4900;
    EXPECT_NEAR(st.gross_sse_share, 8500.0 / sse, 1e-14);
    EXPECT_DOUBLE_EQ(st.rmse_pooled_bp, 12.5);
    EXPECT_NEAR(st.rmse_ex_gross_bp, std::sqrt(204.0 / 10.0), 1e-14); // the 8 small ones plus the two zero residuals of cell 1
    // flat baseline, Huber delta 10: cell 0 vols are nine at 100 and one at 130; the root of 9 (s - 100) + clamp(s - 130) = 0 with
    // clamp = -10 gives s = 100 + 10 / 9; residuals: nine of 10/9 and one of -(130 - 100 - 10/9); cell 1 is exactly flat (0)
    const double s0 = 100.0 + 10.0 / 9.0, e_out = 130.0 - s0;
    EXPECT_NEAR(st.rmse_flat_atm_bp, std::sqrt((9.0 * (s0 - 100.0) * (s0 - 100.0) + e_out * e_out) / 12.0), 1e-9);
    // least squares: the weighted mean of cell 0 (103)
    fit.loss = SurfaceLoss::LeastSquares;
    const auto ls = surface_fit_stats(fit);
    EXPECT_NEAR(ls.rmse_flat_atm_bp, std::sqrt((9.0 * 9.0 + 27.0 * 27.0) / 12.0), 1e-12);
    EXPECT_THROW((void)surface_fit_stats(fit, 0.0), std::invalid_argument);
    // no residuals: NaN statistics, no failure
    const auto empty = surface_fit_stats(SurfaceFitResult{});
    EXPECT_EQ(empty.n_used, 0u);
    EXPECT_TRUE(std::isnan(empty.median_abs_residual_bp));
}

// ---- acceptance 4: gap filling -----------------------------------------------------------------------------------------

namespace {
// The hand-built observed pattern of the default grid (expiries 0.25 0.5 1 2 3 5 7 10 x tenors 1 2 5 10 20 30), values in bp.
struct FillCase {
    std::vector<double> expiries{0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0};
    std::vector<double> tenors{1.0, 2.0, 5.0, 10.0, 20.0, 30.0};
    std::vector<double> atm = std::vector<double>(48, kNaN);
    std::vector<bool> obs = std::vector<bool>(48, false);
    FillCase() {
        auto set = [&](std::size_t i, std::size_t j, double bp) {
            atm[i * 6 + j] = 1e-4 * bp;
            obs[i * 6 + j] = true;
        };
        set(0, 3, 105.0);                 // 3m10y
        set(2, 1, 98.0);                  // 1y2y
        set(2, 3, 88.0);                  // 1y10y
        set(2, 5, 72.0);                  // 1y30y
        set(4, 3, 82.0);                  // 3y10y
        set(5, 2, 86.0);                  // 5y5y
    }
};
} // namespace

TEST(SabrSurfaceFit, GapFillingMatchesHandComputedLogLogInterpolation) {
    const FillCase c;
    const auto f = fill_atm_gaps(c.expiries, c.tenors, c.atm, c.obs); // FillRule::Spec
    auto at = [&](std::size_t i, std::size_t j) { return f.atm[i * 6 + j]; };
    auto m = [&](std::size_t i, std::size_t j) { return f.method[i * 6 + j]; };

    // observed cells unchanged, bit for bit
    for (std::size_t k = 0; k < 48; ++k)
        if (c.obs[k]) {
            EXPECT_EQ(f.atm[k], c.atm[k]);
            EXPECT_EQ(f.method[k], FillMethod::Observed);
        }
    const double tol = 1e-15; // values are ~1e-2: a few ulps of the logs
    // Pass 1 runs only in row 1y (expiry index 2), the one row with >= 2 observed cells (tenors 2, 10, 30).
    // tenor 5 is inside [2, 10]: linear in ln tenor
    const double v5 = 98e-4 + (88e-4 - 98e-4) * std::log(5.0 / 2.0) / std::log(10.0 / 2.0);
    EXPECT_NEAR(at(2, 2), v5, tol);
    EXPECT_EQ(m(2, 2), FillMethod::Interp);
    // tenor 20 is inside [10, 30]
    const double v20 = 88e-4 + (72e-4 - 88e-4) * std::log(20.0 / 10.0) / std::log(30.0 / 10.0);
    EXPECT_NEAR(at(2, 4), v20, tol);
    EXPECT_EQ(m(2, 4), FillMethod::Interp);
    // tenor 1 is below the row's observed range: flat at the 1y2y value
    EXPECT_EQ(at(2, 0), 98e-4);
    EXPECT_EQ(m(2, 0), FillMethod::Extrap);

    // Pass 2 along expiry, column by column, from the 1y row (completed) and the observed cells of the one-observed rows.
    // Rows 0 (3m), 4 (3y) and 5 (5y) have exactly one observed cell and are filled from the expiry direction, NOT flat along tenor.
    // column tenor 1 / 2 / 20 / 30: the only known cell is the 1y row's: flat in every row, Extrap
    for (std::size_t i : {0u, 1u, 3u, 4u, 5u, 6u, 7u}) {
        EXPECT_EQ(at(i, 0), 98e-4);
        EXPECT_EQ(at(i, 1), 98e-4);
        EXPECT_NEAR(at(i, 4), v20, tol);
        EXPECT_NEAR(at(i, 5), 72e-4, tol);
        for (std::size_t j : {0u, 1u, 4u, 5u}) EXPECT_EQ(m(i, j), FillMethod::Extrap);
    }
    // column tenor 10: observed 3m (105), 1y (88), 3y (82). Row 0.5 lies between 3m and 1y: weight ln(0.5/0.25)/ln(1/0.25) = 1/2
    EXPECT_NEAR(at(1, 3), 0.5 * 105e-4 + 0.5 * 88e-4, tol);
    EXPECT_EQ(m(1, 3), FillMethod::Interp);
    // row 2 lies between 1y and 3y: weight ln2/ln3 on the 3y cell
    EXPECT_NEAR(at(3, 3), 88e-4 + (82e-4 - 88e-4) * std::log(2.0) / std::log(3.0), tol);
    EXPECT_EQ(m(3, 3), FillMethod::Interp);
    // rows 5, 7, 10 lie above the highest known cell of the column (3y): flat at 82, Extrap
    for (std::size_t i : {5u, 6u, 7u}) {
        EXPECT_EQ(at(i, 3), 82e-4);
        EXPECT_EQ(m(i, 3), FillMethod::Extrap);
    }
    // column tenor 5: known cells are the 1y row (v5, Interp from pass 1) and the observed 5y5y (86). The single-observed row 3y (hand
    // computation): between 1y and 5y, weight ln(3/1)/ln(5/1) on the 5y cell, both sources non-flat -> Interp
    EXPECT_NEAR(at(4, 2), v5 + (86e-4 - v5) * std::log(3.0) / std::log(5.0), tol);
    EXPECT_EQ(m(4, 2), FillMethod::Interp);
    EXPECT_NEAR(at(3, 2), v5 + (86e-4 - v5) * std::log(2.0) / std::log(5.0), tol);
    EXPECT_EQ(m(3, 2), FillMethod::Interp);
    // below the 1y row (3m, 6m) and above the 5y cell (7y, 10y): flat, Extrap
    for (std::size_t i : {0u, 1u}) {
        EXPECT_EQ(at(i, 2), v5);
        EXPECT_EQ(m(i, 2), FillMethod::Extrap);
    }
    for (std::size_t i : {6u, 7u}) {
        EXPECT_EQ(at(i, 2), 86e-4);
        EXPECT_EQ(m(i, 2), FillMethod::Extrap);
    }
    // every cell filled, finite and positive
    for (std::size_t k = 0; k < 48; ++k) {
        EXPECT_TRUE(std::isfinite(f.atm[k]));
        EXPECT_GT(f.atm[k], 0.0);
    }
}

TEST(SabrSurfaceFit, GapFillingWithoutAnyRowOfTwoObservedCellsUsesAThirdPassAlongTenor) {
    FillCase c;
    c.atm.assign(48, kNaN);
    c.obs.assign(48, false);
    // (2y, 5y) = cell (3, 2) and (5y, 10y) = cell (5, 3): both rows have exactly one observed cell
    c.atm[3 * 6 + 2] = 95e-4;
    c.obs[3 * 6 + 2] = true;
    c.atm[5 * 6 + 3] = 85e-4;
    c.obs[5 * 6 + 3] = true;
    const auto f = fill_atm_gaps(c.expiries, c.tenors, c.atm, c.obs);
    // pass 2: column tenor 5 has the single known cell 95 (all rows flat), column tenor 10 the single known cell 85 (all rows flat);
    // pass 3: columns 1, 2 (below tenor 5) take the tenor-5 value of the row, columns 20, 30 (above tenor 10) the tenor-10 value
    for (std::size_t i = 0; i < 8; ++i)
        for (std::size_t j = 0; j < 6; ++j) {
            const std::size_t k = i * 6 + j;
            if (c.obs[k]) {
                EXPECT_EQ(f.method[k], FillMethod::Observed);
                continue;
            }
            EXPECT_EQ(f.atm[k], j <= 2 ? 95e-4 : 85e-4) << i << "," << j;
            EXPECT_EQ(f.method[k], FillMethod::Extrap) << i << "," << j;
        }
    // observed cells (3,2) and (5,3) kept; the other cell of their columns is flat from them
    EXPECT_EQ(f.atm[5 * 6 + 2], 95e-4);
    EXPECT_EQ(f.atm[3 * 6 + 3], 85e-4);

    // an interior third pass: observed (2y, 1y) = 100 bp and (5y, 30y) = 80 bp: columns 1y and 30y are flat down their column, the
    // columns in between are interpolated in ln tenor row by row
    FillCase d;
    d.atm.assign(48, kNaN);
    d.obs.assign(48, false);
    d.atm[3 * 6 + 0] = 100e-4;
    d.obs[3 * 6 + 0] = true;
    d.atm[5 * 6 + 5] = 80e-4;
    d.obs[5 * 6 + 5] = true;
    const auto g = fill_atm_gaps(d.expiries, d.tenors, d.atm, d.obs);
    for (std::size_t i = 0; i < 8; ++i)
        for (std::size_t j = 1; j < 5; ++j) {
            const double w = std::log(d.tenors[j]) / std::log(30.0);
            EXPECT_NEAR(g.atm[i * 6 + j], 100e-4 + (80e-4 - 100e-4) * w, 1e-15) << i << "," << j;
            EXPECT_EQ(g.method[i * 6 + j], FillMethod::Extrap); // the completed columns are flat extensions
        }
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(g.atm[i * 6 + 0], 100e-4);
        EXPECT_EQ(g.atm[i * 6 + 5], 80e-4);
    }
}

TEST(SabrSurfaceFit, NearestAndIdwFillsMatchHandComputation) {
    // 3 x 3 grid with log-equal steps (ln 2): observed A = (1, 1) 100 bp, B = (4, 4) 200 bp, C = (1, 4) 140 bp (expiry, tenor)
    const std::vector<double> e{1.0, 2.0, 4.0}, t{1.0, 2.0, 4.0};
    std::vector<double> atm(9, kNaN);
    std::vector<bool> obs(9, false);
    atm[0] = 100e-4; obs[0] = true;      // (0, 0)
    atm[8] = 200e-4; obs[8] = true;      // (2, 2)
    atm[2] = 140e-4; obs[2] = true;      // (0, 2)
    const auto nn = fill_atm_gaps(e, t, atm, obs, FillRule::Nearest);
    const auto idw = fill_atm_gaps(e, t, atm, obs, FillRule::Idw);
    for (std::size_t k : {0u, 2u, 8u}) {
        EXPECT_EQ(nn.atm[k], atm[k]);
        EXPECT_EQ(idw.atm[k], atm[k]);
        EXPECT_EQ(nn.method[k], FillMethod::Observed);
        EXPECT_EQ(idw.method[k], FillMethod::Observed);
    }
    auto at = [](const AtmFill& f, std::size_t i, std::size_t j) { return f.atm[i * 3 + j]; };
    // Nearest. (1,1): equal distance to A, B, C (2 u^2) -> the lowest expiry, then lowest tenor: A. (0,1): A and C tie -> lower tenor: A.
    // (1,0): A is nearest (u^2). (2,0): A and B tie (4 u^2) -> lower expiry: A. (1,2): C and B tie (u^2) -> lower expiry: C. (2,1): B.
    EXPECT_EQ(at(nn, 1, 1), 100e-4);
    EXPECT_EQ(at(nn, 0, 1), 100e-4);
    EXPECT_EQ(at(nn, 1, 0), 100e-4);
    EXPECT_EQ(at(nn, 2, 0), 100e-4);
    EXPECT_EQ(at(nn, 1, 2), 140e-4);
    EXPECT_EQ(at(nn, 2, 1), 200e-4);
    // Idw (power 2): (1,1) equal distances -> the plain mean; (0,1): d^2 = u^2 (A), u^2 (C), 5 u^2 (B) -> (100 + 140 + 200 / 5) / 2.2
    EXPECT_NEAR(at(idw, 1, 1), (100e-4 + 140e-4 + 200e-4) / 3.0, 1e-15);
    EXPECT_NEAR(at(idw, 0, 1), (100e-4 + 140e-4 + 200e-4 / 5.0) / 2.2, 1e-15);
    // flags: only (1, 1) lies strictly inside the bounding box of the observed cells
    for (std::size_t k = 0; k < 9; ++k) {
        if (obs[k]) continue;
        EXPECT_EQ(nn.method[k], k == 4 ? FillMethod::Interp : FillMethod::Extrap) << k;
        EXPECT_EQ(idw.method[k], k == 4 ? FillMethod::Interp : FillMethod::Extrap) << k;
    }
    // the same validation as the spec rule
    EXPECT_THROW((void)fill_atm_gaps(e, t, atm, std::vector<bool>(9, false), FillRule::Nearest), std::invalid_argument);
    EXPECT_STREQ(to_string(FillRule::Spec), "spec");
    EXPECT_STREQ(to_string(FillRule::Nearest), "nearest");
    EXPECT_STREQ(to_string(FillRule::Idw), "idw");
}

TEST(SabrSurfaceFit, FillRuleChangesOnlyTheFilledCellsOfAFit) {
    const auto trades = trades_with_junk();
    SurfaceFitOptions spec, near, idw;
    spec.multi_start = near.multi_start = idw.multi_start = false; // the pooled fit does not depend on the fill; keep the test fast
    near.fill_rule = FillRule::Nearest;
    idw.fill_rule = FillRule::Idw;
    const auto a = fit_sabr_surface(trades, spec), b = fit_sabr_surface(trades, near), c = fit_sabr_surface(trades, idw);
    EXPECT_EQ(a.fill_rule, FillRule::Spec);
    EXPECT_EQ(b.fill_rule, FillRule::Nearest);
    EXPECT_EQ(c.fill_rule, FillRule::Idw);
    for (const auto* o : {&b, &c}) {
        EXPECT_EQ(o->cost, a.cost);
        EXPECT_EQ(o->pooled.rho0, a.pooled.rho0);
        EXPECT_EQ(o->pooled.gamma, a.pooled.gamma);
    }
    std::size_t n_diff_nearest = 0, n_diff_idw = 0;
    for (std::size_t k = 0; k < a.cells.size(); ++k) {
        EXPECT_EQ(a.cells[k].observed, b.cells[k].observed);
        EXPECT_TRUE(std::isfinite(b.cells[k].atm_vol) && b.cells[k].atm_vol > 0.0);
        EXPECT_TRUE(std::isfinite(c.cells[k].atm_vol) && c.cells[k].atm_vol > 0.0);
        if (a.cells[k].observed) {
            EXPECT_EQ(a.cells[k].atm_vol, b.cells[k].atm_vol);
            EXPECT_EQ(a.cells[k].atm_vol, c.cells[k].atm_vol);
        } else {
            n_diff_nearest += a.cells[k].atm_vol != b.cells[k].atm_vol;
            n_diff_idw += a.cells[k].atm_vol != c.cells[k].atm_vol;
        }
    }
    EXPECT_GT(n_diff_nearest, 0u);
    EXPECT_GT(n_diff_idw, 0u);
}

TEST(SabrSurfaceFit, GapFillingValidation) {
    const FillCase c;
    EXPECT_THROW((void)fill_atm_gaps(c.expiries, c.tenors, c.atm, std::vector<bool>(48, false)), std::invalid_argument);
    EXPECT_THROW((void)fill_atm_gaps(c.expiries, c.tenors, std::vector<double>(47, 0.01), c.obs), std::invalid_argument);
    EXPECT_THROW((void)fill_atm_gaps({}, c.tenors, {}, {}), std::invalid_argument);
}

TEST(SabrSurfaceFit, FitFillsTheGridAndTheCubeAcceptsIt) {
    const Truth tr;
    const auto& fit = shared_fit();
    ASSERT_EQ(fit.cells.size(), 48u);
    // flags: observed cells are the six specs, everything else filled with a method
    std::size_t n_interp = 0, n_extrap = 0;
    for (const auto& c : fit.cells) {
        const bool spec = std::any_of(kCells.begin(), kCells.end(), [&](const CellSpec& s) { return s.expiry == c.expiry && s.tenor == c.tenor; });
        EXPECT_EQ(c.observed, spec);
        EXPECT_EQ(c.method == FillMethod::Observed, spec);
        EXPECT_TRUE(std::isfinite(c.atm_vol));
        EXPECT_GT(c.atm_vol, 0.0);
        EXPECT_NEAR(c.rho, tr.rho(c.expiry), 1e-6);
        EXPECT_NEAR(c.nu, tr.nu(c.expiry), 1e-6);
        EXPECT_EQ(std::isfinite(c.rmse_bp), c.observed);
        n_interp += c.method == FillMethod::Interp;
        n_extrap += c.method == FillMethod::Extrap;
    }
    EXPECT_EQ(n_interp + n_extrap, 42u);
    EXPECT_GT(n_extrap, 0u);
    EXPECT_GT(n_interp, 0u);
    // a filled cell equals the hand computation from the TRUE ATM vols (the fit recovers them to 1e-6 bp)
    EXPECT_NEAR(1e4 * fit.cell(2, 2).atm_vol, 98.0 + (88.0 - 98.0) * std::log(5.0 / 2.0) / std::log(10.0 / 2.0), 1e-6);
    EXPECT_EQ(fit.cell(2, 2).method, FillMethod::Interp);
    EXPECT_NEAR(1e4 * fit.cell(2, 0).atm_vol, 98.0, 1e-6);
    EXPECT_EQ(fit.cell(2, 0).method, FillMethod::Extrap);

    // the SabrCube accepts the full grid; node ATM vols reproduce the fitted / filled ones
    const auto curve = test::sample_curve();
    const auto cube = build_real_cube(curve, fit);
    EXPECT_EQ(cube.expiries(), fit.expiries);
    EXPECT_EQ(cube.tenors(), fit.tenors);
    EXPECT_EQ(cube.beta(), 0.0);
    for (std::size_t i = 0; i < fit.expiries.size(); ++i)
        for (std::size_t j = 0; j < fit.tenors.size(); ++j) {
            const auto& c = fit.cell(i, j);
            EXPECT_NEAR(cube.cell_atm_vol(i, j), c.atm_vol, 1e-14);
            EXPECT_DOUBLE_EQ(cube.cell(i, j).params.rho, c.rho);
            EXPECT_DOUBLE_EQ(cube.cell(i, j).params.nu, c.nu);
            EXPECT_EQ(cube.cell(i, j).status, CalibrationStatus::Converged);
            const auto fa = vol::swap_forward_annuity(curve, c.expiry, c.tenor);
            EXPECT_DOUBLE_EQ(cube.cell(i, j).forward, fa.forward);
        }
    // a query at a node returns the node's smile
    EXPECT_NEAR(cube.atm_vol(1.0, 10.0), fit.cell(2, 3).atm_vol, 1e-14);
    EXPECT_GT(cube.normal_vol(2.5, 7.0, cube.forward(2.5, 7.0) - 0.01), cube.atm_vol(2.5, 7.0)); // downside wing above ATM (rho < 0, convex)
}

// ---- acceptance 5: bucketing ------------------------------------------------------------------------------------------

TEST(SabrSurfaceFit, ExpiryWindowsFollowTheCompanionProjectRule) {
    EXPECT_DOUBLE_EQ(expiry_bucket_window(0.25), 0.25 / 3.0);
    EXPECT_DOUBLE_EQ(expiry_bucket_window(0.5), 0.5 / 3.0);
    EXPECT_DOUBLE_EQ(expiry_bucket_window(1.0), 0.25);
    EXPECT_DOUBLE_EQ(expiry_bucket_window(2.0), 0.3);
    EXPECT_DOUBLE_EQ(expiry_bucket_window(5.0), 0.75);
    EXPECT_DOUBLE_EQ(expiry_bucket_window(10.0), 1.5);
}

TEST(SabrSurfaceFit, ExpiryBucketEdgeCases) {
    const std::vector<double> E{0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0};
    struct Case {
        double T;
        int expect; // grid index, -1 = unassigned
    };
    const Case cases[] = {
        {0.25, 0},   {1.0 / 6.0, 0},  // lower edge of the 3m window (1/6): inside by the 1e-12 tolerance
        {0.16, -1},  {0.1, -1},       // just outside
        {1.0 / 3.0, 0},               // shared edge of the 3m and 6m windows: the nearest (3m) wins
        {0.34, 1},   {0.5, 1},        {2.0 / 3.0, 1}, {0.67, -1}, {0.7, -1}, {0.7499, -1},
        {0.75, 2},   {1.25, 2},       {1.26, -1},     {1.69, -1}, {1.7, 3},  {2.3, 3},  {2.31, -1},
        {2.55, 4},   {3.45, 4},       {3.46, -1},     {4.2, -1},  {4.25, 5}, {5.75, 5}, {5.76, -1},
        {5.94, -1},  {5.95, 6},       {8.05, 6},      {8.06, -1}, {8.49, -1}, {8.5, 7}, {11.5, 7}, {11.6, -1},
    };
    for (const auto& c : cases) {
        const auto r = assign_expiry_bucket(E, c.T);
        EXPECT_EQ(r ? static_cast<int>(*r) : -1, c.expect) << "T = " << c.T;
    }
}

TEST(SabrSurfaceFit, TenorBucketEdgeCases) {
    const std::vector<double> N{1.0, 2.0, 5.0, 10.0, 20.0, 30.0};
    struct Case {
        double n;
        int expect;
    };
    const Case cases[] = {{1.0, 0},   {1.5, 0},   // tie between 1 and 2 at distance 0.5: the smaller
                          {1.5001, 1}, {0.5, 0},   // exactly 0.5 below the first bucket: inside
                          {0.4, -1},   {2.5, 1},   // 2.5 is 0.5 from 2: inside; 2.5 from 5
                          {3.5, -1},   {4.6, 2},   {5.4, 2}, {5.6, -1}, {7.5, -1}, {10.4, 3},
                          {19.6, 4},   {30.5, 5},  {31.0, -1}};
    for (const auto& c : cases) {
        const auto r = assign_tenor_bucket(N, c.n);
        EXPECT_EQ(r ? static_cast<int>(*r) : -1, c.expect) << "tenor = " << c.n;
    }
    EXPECT_FALSE(assign_tenor_bucket(N, 1.6, 0.4).has_value() && *assign_tenor_bucket(N, 1.6, 0.4) == 0); // tolerance is a parameter
    EXPECT_EQ(*assign_tenor_bucket(N, 1.6, 0.4), 1u);
}

TEST(SabrSurfaceFit, UnassignedAndExcludedTradesAreCountedAndMapped) {
    const auto trades = trades_with_junk();
    const auto& fit = shared_fit();
    ASSERT_EQ(fit.trade_cell.size(), trades.size());
    EXPECT_EQ(fit.trade_cell[132], -1); // expiry 1.6
    EXPECT_EQ(fit.trade_cell[133], -1); // tenor 3.5
    const auto nt = static_cast<int>(fit.tenors.size());
    EXPECT_EQ(fit.trade_cell[134], 3 * nt + 2); // 2y5y
    EXPECT_EQ(fit.trade_cell[136], 6 * nt + 3); // 7y10y
    EXPECT_FALSE(fit.cell(3, 2).observed);
    EXPECT_EQ(fit.cell(3, 2).count, 2);
    EXPECT_EQ(fit.cell(6, 3).count, 3);
    EXPECT_EQ(fit.cell(6, 3).count_near_atm, 0);
    EXPECT_FALSE(fit.cell(6, 3).observed);
    EXPECT_EQ(fit.n_unassigned, 2u);
    EXPECT_EQ(fit.n_excluded, 5u);
}

TEST(SabrSurfaceFit, ObservedCellNeedsMinTradesAndOneTradeWithinTheWindow) {
    const Truth tr;
    auto base = clean_trades(tr);
    auto three = [&](double offset_of_first_bp) {
        auto t = base;
        // cell 2y10y: 3 trades, the closest to the forward at the given offset, the others 100 and -120 bp away
        t.push_back(make_trade(tr, 90.0, 2.0, 10.0, 0.04, offset_of_first_bp, 1e7));
        t.push_back(make_trade(tr, 90.0, 2.05, 10.1, 0.04, 100.0, 1e7));
        t.push_back(make_trade(tr, 90.0, 1.95, 9.9, 0.04, -120.0, 1e7));
        return t;
    };
    EXPECT_EQ(fit_sabr_surface(three(50.0)).n_observed(), 7u);   // exactly on the +-50 bp edge: inside
    EXPECT_EQ(fit_sabr_surface(three(-50.0)).n_observed(), 7u);
    const auto no = fit_sabr_surface(three(50.5));               // 50.5 bp: no trade in the window
    EXPECT_EQ(no.n_observed(), 6u);
    EXPECT_EQ(no.cell(3, 3).count, 3);
    EXPECT_FALSE(no.cell(3, 3).observed);
    EXPECT_EQ(no.n_excluded, 3u);
    SurfaceFitOptions o;
    o.min_cell_trades = 4; // now the three-trade cell fails on the count even with a trade at ATM
    EXPECT_EQ(fit_sabr_surface(three(0.0), o).n_observed(), 6u);
    o.min_cell_trades = 3;
    o.atm_window_bp = 120.0; // a wider window makes the 50.5 bp case observed
    EXPECT_EQ(fit_sabr_surface(three(50.5), o).n_observed(), 7u);
}

// ---- acceptance 6: data support -----------------------------------------------------------------------------------------

TEST(SabrSurfaceFit, DataSupportHandComputed) {
    const std::vector<double> E{1.0, 2.0, 3.0}, N{1.0, 2.0, 3.0};
    auto flags = [&](std::initializer_list<std::pair<int, int>> cells) {
        std::vector<bool> f(9, false);
        for (auto [i, j] : cells) f[static_cast<std::size_t>(i * 3 + j)] = true;
        return f;
    };
    // strip of the semi-annual Bermudan with exercises 1.5, 2, 2.5 and end 3: (expiry, remaining tenor) =
    // (1.5, 1.5), (2, 1), (2.5, 0.5)
    //   (1.5, 1.5): expiry between nodes 1 and 2 (w 1/2), tenor between 1 and 2 (w 1/2): (1,1) (1,2) (2,1) (2,2) at 1/4 each
    //   (2, 1)    : the node (2, 1) with weight 1
    //   (2.5, 0.5): expiry between 2 and 3 (w 1/2), tenor below the grid (flat): (2,1) and (3,1) at 1/2 each
    trade::BermudanSwaption b;
    b.exercise_times = {1.5, 2.0, 2.5};
    b.end = 3.0;
    b.freq = 2;
    b.strike = 0.04;
    b.payer = true;
    b.notional = 1e8;
    // all four stencil cells observed -> 1
    EXPECT_DOUBLE_EQ(data_support(E, N, flags({{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 0}}), b), 1.0);
    // only cells outside every stencil observed -> 0
    EXPECT_DOUBLE_EQ(data_support(E, N, flags({{2, 2}, {0, 2}, {1, 2}}), b), 0.0);
    EXPECT_DOUBLE_EQ(data_support(E, N, flags({}), b), 0.0);
    // mixed: observed (1,1) and (2,1) only (0-based (0,0) and (1,0)):
    //   exercise 1: 1/4 + 1/4 = 1/2; exercise 2: 1; exercise 3: (2,1) 1/2 observed, (3,1) not -> 1/2; mean (1/2 + 1 + 1/2) / 3 = 2/3
    EXPECT_NEAR(data_support(E, N, flags({{0, 0}, {1, 0}}), b), 2.0 / 3.0, 1e-15);

    // the default grid with a 5nc1 annual Bermudan: strip (1, 4), (2, 3), (3, 2), (4, 1)
    //   (1, 4): expiry node 1 (weight 1 on i = 1y), tenor 4 in [2, 5] (w 2/3 on tenor 5): (1y,2y) 1/3, (1y,5y) 2/3
    //   (2, 3): expiry node 2y, tenor 3 in [2, 5] (w 1/3 on tenor 5): (2y,2y) 2/3, (2y,5y) 1/3
    //   (3, 2): the node (3y, 2y)
    //   (4, 1): expiry 4 in [3, 5] (w 1/2), tenor node 1: (3y,1y) 1/2, (5y,1y) 1/2
    const std::vector<double> E2{0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0}, N2{1.0, 2.0, 5.0, 10.0, 20.0, 30.0};
    auto flags2 = [&](std::initializer_list<std::pair<int, int>> cells) {
        std::vector<bool> f(48, false);
        for (auto [i, j] : cells) f[static_cast<std::size_t>(i * 6 + j)] = true;
        return f;
    };
    const auto b5 = trade::make_bermudan_nc(5.0, 1.0, 1, 0.04, true, 1e8);
    ASSERT_EQ(b5.exercise_times.size(), 4u);
    // observed (1y,5y) (2y,2y) (3y,2y) (5y,1y)
    const double expected = (2.0 / 3.0 + 2.0 / 3.0 + 1.0 + 0.5) / 4.0;
    EXPECT_NEAR(data_support(E2, N2, flags2({{2, 2}, {3, 1}, {4, 1}, {5, 0}}), b5), expected, 1e-15);
    // out-of-grid strip is clamped flat: a 20nc15 Bermudan has exercises 15..19 (expiry above 10y -> clamped to the 10y row), tenors 5..1
    const auto b20 = trade::make_bermudan_nc(20.0, 15.0, 1, 0.04, true, 1e8);
    // row 10y, tenors 5, 4, 3, 2, 1: weights (10y,5y) 1 ; (10y, 4): 2y 1/3, 5y 2/3 ; (10y,3): 2y 2/3, 5y 1/3 ; (10y,2) 1; (10y,1) 1
    // observing (10y,5y) and (10y,1y): (1 + 2/3 + 1/3 + 0 + 1) / 5 = 3/5
    EXPECT_NEAR(data_support(E2, N2, flags2({{7, 2}, {7, 0}}), b20), 3.0 / 5.0, 1e-15);
}

TEST(SabrSurfaceFit, DataSupportThroughFitAndCube) {
    const auto& fit = shared_fit();
    const auto curve = test::sample_curve();
    const auto cube = build_real_cube(curve, fit);
    // 5nc1: strip (1,4) (2,3) (3,2) (4,1); observed cells of the fit are 3m10y, 1y2y, 1y10y, 1y30y, 3y10y, 5y5y:
    //   (1,4): (1y,2y) 1/3 observed, (1y,5y) 2/3 not -> 1/3;  (2,3): (2y,2y) (2y,5y) not -> 0;
    //   (3,2): (3y,2y) not (3y,10y is observed but not in the stencil) -> 0;  (4,1): (3y,1y) (5y,1y) not -> 0; mean 1/12
    const auto b5 = trade::make_bermudan_nc(5.0, 1.0, 1, 0.04, true, 1e8);
    EXPECT_NEAR(data_support(fit, b5), 1.0 / 12.0, 1e-15);
    EXPECT_DOUBLE_EQ(data_support(fit, cube, b5), data_support(fit, b5));
    // 10y coterminal strip anchored at the observed 3m10y / 1y... : a one-exercise "Bermudan" (a European) at an observed node
    trade::BermudanSwaption eu;
    eu.exercise_times = {1.0};
    eu.end = 11.0;
    eu.freq = 1;
    eu.strike = 0.04;
    eu.notional = 1e8;
    EXPECT_DOUBLE_EQ(data_support(fit, eu), 1.0); // 1y10y
    eu.end = 2.0;
    EXPECT_DOUBLE_EQ(data_support(fit, eu), 0.0); // 1y1y: filled
    // a cube on another grid is rejected
    SurfaceFitOptions o;
    o.expiries = {1.0, 3.0};
    o.tenors = {2.0, 10.0};
    const auto small = fit_sabr_surface(trades_with_junk(), o);
    EXPECT_THROW((void)data_support(small, cube, b5), std::invalid_argument);
}

// ---- acceptance 7: validation --------------------------------------------------------------------------------------------

TEST(SabrSurfaceFit, RejectsInvalidInputsNamingThem) {
    const auto good = clean_trades();
    expect_invalid({}, "trades is empty");
    {
        auto t = good;
        t[3].normal_vol = 0.0;
        expect_invalid(t, "trades[3].normal_vol");
        t[3].normal_vol = -1e-4;
        expect_invalid(t, "trades[3].normal_vol");
        t[3].normal_vol = kNaN;
        expect_invalid(t, "trades[3].normal_vol");
    }
    {
        auto t = good;
        t[5].notional = 0.0;
        expect_invalid(t, "trades[5].notional");
        t[5].notional = -1.0;
        expect_invalid(t, "trades[5].notional");
        t[5].notional = kNaN;
        expect_invalid(t, "trades[5].notional");
    }
    {
        auto t = good;
        t[7].strike = kNaN;
        expect_invalid(t, "trades[7].strike");
        t = good;
        t[8].forward = kNaN;
        expect_invalid(t, "trades[8].forward");
        t = good;
        t[9].expiry = kNaN;
        expect_invalid(t, "trades[9].expiry");
        t[9].expiry = 0.0;
        expect_invalid(t, "trades[9].expiry");
        t = good;
        t[10].tenor = kNaN;
        expect_invalid(t, "trades[10].tenor");
        t[10].tenor = -1.0;
        expect_invalid(t, "trades[10].tenor");
        t = good;
        t[11].strike = std::numeric_limits<double>::infinity();
        expect_invalid(t, "trades[11].strike");
    }
    {   // beta > 0 needs positive forward and strike (+ shift)
        SurfaceFitOptions o;
        o.beta = 0.5;
        auto t = good;
        t[2].strike = -0.001;
        expect_invalid(t, "trades[2].strike", o);
        t = good;
        t[4].forward = -0.001;
        expect_invalid(t, "trades[4].forward", o);
    }
    {   // no observed cell: every trade alone in its own cell
        std::vector<SwaptionTrade> t;
        const Truth tr;
        t.push_back(make_trade(tr, 100.0, 1.0, 10.0, 0.04, 0.0, 1e7));
        t.push_back(make_trade(tr, 100.0, 2.0, 10.0, 0.04, 0.0, 1e7));
        t.push_back(make_trade(tr, 100.0, 3.0, 5.0, 0.04, 0.0, 1e7));
        expect_invalid(t, "no observed cell");
        // all unassigned
        t = {make_trade(tr, 100.0, 1.6, 10.0, 0.04, 0.0, 1e7), make_trade(tr, 100.0, 1.6, 10.0, 0.04, 0.0, 1e7),
             make_trade(tr, 100.0, 1.6, 10.0, 0.04, 0.0, 1e7)};
        expect_invalid(t, "no observed cell");
        // three trades in one cell but none within 50 bp
        t = {make_trade(tr, 100.0, 1.0, 10.0, 0.04, 80.0, 1e7), make_trade(tr, 100.0, 1.0, 10.0, 0.04, -90.0, 1e7),
             make_trade(tr, 100.0, 1.0, 10.0, 0.04, 120.0, 1e7)};
        expect_invalid(t, "no observed cell");
    }
    {   // exactly one observed cell
        std::vector<SwaptionTrade> t;
        const Truth tr;
        for (double off : {0.0, 40.0, -60.0, 100.0}) t.push_back(make_trade(tr, 100.0, 1.0, 10.0, 0.04, off, 1e7));
        t.push_back(make_trade(tr, 100.0, 2.0, 10.0, 0.04, 0.0, 1e7));
        expect_invalid(t, "fewer than 2 observed cells");
    }
    {   // options
        SurfaceFitOptions o;
        o.expiries = {};
        expect_invalid(good, "options.expiries", o);
        o = {};
        o.tenors = {2.0, 1.0};
        expect_invalid(good, "options.tenors", o);
        o = {};
        o.huber_delta_bp = 0.0;
        expect_invalid(good, "options.huber_delta_bp", o);
        o = {};
        o.beta = 1.5;
        expect_invalid(good, "options.beta", o);
        o = {};
        o.min_cell_trades = 0;
        expect_invalid(good, "options.min_cell_trades", o);
        o = {};
        o.gamma_init = 1.0;
        expect_invalid(good, "options.gamma_init", o);
    }
}

// ---- acceptance 8: determinism -----------------------------------------------------------------------------------------

namespace {
void expect_identical(const SurfaceFitResult& a, const SurfaceFitResult& b) {
    EXPECT_EQ(a.pooled.rho0, b.pooled.rho0);
    EXPECT_EQ(a.pooled.rho1, b.pooled.rho1);
    EXPECT_EQ(a.pooled.nu0, b.pooled.nu0);
    EXPECT_EQ(a.pooled.gamma, b.pooled.gamma);
    EXPECT_EQ(a.iterations, b.iterations);
    EXPECT_EQ(a.cost, b.cost);
    EXPECT_EQ(a.gradient_measure, b.gradient_measure);
    EXPECT_EQ(a.status, b.status);
    ASSERT_EQ(a.cells.size(), b.cells.size());
    for (std::size_t k = 0; k < a.cells.size(); ++k) {
        EXPECT_EQ(a.cells[k].atm_vol, b.cells[k].atm_vol);
        EXPECT_EQ(a.cells[k].rho, b.cells[k].rho);
        EXPECT_EQ(a.cells[k].nu, b.cells[k].nu);
        EXPECT_EQ(a.cells[k].method, b.cells[k].method);
        EXPECT_EQ(a.cells[k].count, b.cells[k].count);
        EXPECT_EQ(std::isnan(a.cells[k].rmse_bp), std::isnan(b.cells[k].rmse_bp));
        if (!std::isnan(a.cells[k].rmse_bp)) EXPECT_EQ(a.cells[k].rmse_bp, b.cells[k].rmse_bp);
    }
    ASSERT_EQ(a.residuals.size(), b.residuals.size());
    for (std::size_t k = 0; k < a.residuals.size(); ++k) {
        EXPECT_EQ(a.residuals[k].trade, b.residuals[k].trade);
        EXPECT_EQ(a.residuals[k].model_vol_bp, b.residuals[k].model_vol_bp);
        EXPECT_EQ(a.residuals[k].residual_bp, b.residuals[k].residual_bp);
        EXPECT_EQ(a.residuals[k].weight, b.residuals[k].weight);
    }
}
} // namespace

TEST(SabrSurfaceFit, FitIsBitIdenticalAcrossRunsAndThreadCounts) {
    // a noisy set so the LM takes several non-trivial steps: +-3 bp deterministic noise and one outlier
    auto trades = trades_with_junk();
    Rng rng{99};
    for (std::size_t t = 0; t < 132; ++t) trades[t].normal_vol += 1e-4 * 3.0 * rng.sym();
    trades[50].normal_vol += 60e-4;
    const auto a = fit_sabr_surface(trades);
    const auto b = fit_sabr_surface(trades);
    expect_identical(a, b);
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto one = fit_sabr_surface(trades);
    omp_set_num_threads(saved);
    const auto all = fit_sabr_surface(trades);
    expect_identical(one, all);
    expect_identical(a, one);
#endif
}

// ---- per-cell diagnostic ----------------------------------------------------------------------------------------------------

TEST(SabrSurfaceFit, PerCellDiagnosticRecoversTheCellSmileNextToThePooledOne) {
    const Truth tr;
    Rng rng{7};
    std::vector<SwaptionTrade> t;
    // cells 1y10y (30 trades) and 3y10y (24 trades) at their node expiry exactly, varying forwards; cell 1y2y has 10 trades only
    auto add = [&](double T, double tenor, double atm_bp, int n, int duplicates) {
        const std::size_t base = t.size();
        for (int k = 0; k < n; ++k) {
            const double off = k == 0 ? 0.0 : 150.0 * rng.sym();
            t.push_back(make_trade(tr, atm_bp, T, tenor, 0.04 + 0.003 * rng.sym(), off, 1e7 * (1.0 + 9.0 * rng.u())));
        }
        // identical strike offsets / forwards as already generated: these merge into one quote each
        for (int k = 0; k < duplicates; ++k) {
            auto d = t[base + static_cast<std::size_t>(k) + 1];
            d.notional *= 2.0;
            t.push_back(d);
        }
    };
    add(1.0, 10.0, 88.0, 30, 3);
    add(3.0, 10.0, 82.0, 24, 0);
    add(1.0, 2.0, 98.0, 10, 0);
    const auto fit = fit_sabr_surface(t);
    EXPECT_EQ(fit.n_observed(), 3u);
    ASSERT_EQ(fit.diagnostics.size(), 2u); // 1y2y has < 20 trades
    const auto& d0 = fit.diagnostics[0];  // cell order: 1y2y (i=2,j=1) comes before 1y10y (i=2,j=3) -> only >= 20 ones are listed
    EXPECT_EQ(d0.i, 2u);
    EXPECT_EQ(d0.j, 3u);
    EXPECT_EQ(d0.n_trades, 33u);
    EXPECT_EQ(d0.n_quotes, 30u); // the 3 duplicate offsets merged
    EXPECT_TRUE(d0.ok) << d0.message;
    EXPECT_DOUBLE_EQ(d0.expiry, 1.0);
    // the cell's trades share T = 1 and the SABR beta-0 vol depends on K - F only, so the independent fit sees the exact smile
    EXPECT_NEAR(d0.params.rho, tr.rho(1.0), 1e-6);
    EXPECT_NEAR(d0.params.nu, tr.nu(1.0), 1e-6);
    EXPECT_NEAR(d0.pooled_rho, tr.rho(1.0), 1e-6);
    EXPECT_NEAR(d0.pooled_nu, tr.nu(1.0), 1e-6);
    EXPECT_LT(d0.weighted_rmse_bp, 1e-6);
    const auto& d1 = fit.diagnostics[1];
    EXPECT_EQ(d1.i, 4u);
    EXPECT_EQ(d1.n_quotes, 24u);
    EXPECT_TRUE(d1.ok) << d1.message;
    EXPECT_NEAR(d1.params.rho, tr.rho(3.0), 1e-6);
    EXPECT_NEAR(d1.params.nu, tr.nu(3.0), 1e-6);
    // the diagnostic can be switched off by a high threshold
    SurfaceFitOptions o;
    o.diagnostic_min_trades = 1000;
    EXPECT_TRUE(fit_sabr_surface(t, o).diagnostics.empty());
}

// ---- trade loader -----------------------------------------------------------------------------------------------------------

TEST(SwaptionTradesCsv, LoadsTheFixtureConvertingBpToAbsoluteVols) {
    const auto trades = market::load_swaption_trades_csv(RVX_FIXTURE_DIR "/swaption_trades_sample.csv");
    ASSERT_EQ(trades.size(), 5u);
    const auto& a = trades[0];
    EXPECT_DOUBLE_EQ(a.expiry, 1.02);
    EXPECT_DOUBLE_EQ(a.tenor, 10.1);
    EXPECT_DOUBLE_EQ(a.strike, 0.0405);
    EXPECT_DOUBLE_EQ(a.forward, 0.0400);
    EXPECT_DOUBLE_EQ(a.normal_vol, 92.5e-4);
    EXPECT_DOUBLE_EQ(a.notional, 1e8);
    EXPECT_DOUBLE_EQ(a.annuity, 8.10);
    EXPECT_EQ(a.type, SwaptionTradeType::Payer);
    EXPECT_EQ(a.execution_date, "2026-11-02");
    EXPECT_FALSE(a.capped);
    EXPECT_EQ(trades[1].type, SwaptionTradeType::Receiver);
    EXPECT_DOUBLE_EQ(trades[1].normal_vol, 101.25e-4);
    EXPECT_EQ(trades[2].type, SwaptionTradeType::Straddle); // "STRADDLE"
    EXPECT_TRUE(trades[2].capped);                            // "True"
    EXPECT_EQ(trades[2].execution_date, "2026-11-03");
    EXPECT_EQ(trades[3].type, SwaptionTradeType::Payer); // "Payer"
    EXPECT_FALSE(trades[3].capped);                       // "0"
    EXPECT_EQ(trades[4].type, SwaptionTradeType::Receiver);
    EXPECT_TRUE(trades[4].capped); // "1"
    EXPECT_DOUBLE_EQ(trades[4].strike, trades[4].forward);
    // the loaded trades go straight into the fit's validation (they are too few to fit: no observed cell)
    EXPECT_THROW((void)fit_sabr_surface(trades), std::invalid_argument);
}

TEST(SwaptionTradesCsv, RejectsBadFilesNamingTheRow) {
    auto parse = [](const std::string& text) {
        std::istringstream in(text);
        return market::parse_swaption_trades_csv(in, "mem.csv");
    };
    const std::string hdr = "expiry_years,tenor_years,strike,forward,normal_vol_bp,notional,option_type\n";
    EXPECT_EQ(parse("# c\n" + hdr + "1,10,0.04,0.04,90,1e7,payer\n").size(), 1u); // minimal columns
    auto expect_msg = [&](const std::string& text, const std::string& needle) {
        try {
            (void)parse(text);
            FAIL() << "expected std::invalid_argument containing '" << needle << "'";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
        }
    };
    // unknown option type: names the file and line (the header is line 1, the bad row line 3)
    expect_msg(hdr + "1,10,0.04,0.04,90,1e7,payer\n1,10,0.04,0.04,90,1e7,swaption\n", "mem.csv:3");
    expect_msg(hdr + "1,10,0.04,0.04,90,1e7,swaption\n", "swaption");
    expect_msg("expiry_years,tenor_years,strike,forward,normal_vol_bp,notional\n1,10,0.04,0.04,90,1e7\n", "option_type");
    expect_msg(hdr + "1,10,0.04,abc,90,1e7,payer\n", "forward");
    expect_msg(hdr + "1,10,0.04,0.04,nan,1e7,payer\n", "normal_vol_bp");
    expect_msg(hdr + "1,10,0.04,0.04,-5,1e7,payer\n", "normal_vol_bp");
    expect_msg(hdr + "0,10,0.04,0.04,90,1e7,payer\n", "expiry_years");
    expect_msg(hdr + "1,10,0.04,0.04,90,0,payer\n", "notional");
    expect_msg(hdr + "1,10,0.04,0.04,90,1e7\n", "columns");
    expect_msg(hdr, "no trades");
    expect_msg("", "no trades");
    EXPECT_THROW((void)market::load_swaption_trades_csv(RVX_FIXTURE_DIR "/no_such_file.csv"), std::invalid_argument);
    EXPECT_EQ(market::parse_swaption_trade_type(" STRADDLE "), SwaptionTradeType::Straddle);
    EXPECT_THROW((void)market::parse_swaption_trade_type("call"), std::invalid_argument);
}
