#pragma once
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/swaption_trades.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace rvx::calib {

// ---------------------------------------------------------------------------------------------------------------------
// Pooled SABR surface fit from scattered swaption trades (Phase 7).
//
// The disseminated trades are thin per expiry x tenor cell (a few to a few dozen, strikes within about +-150 bp), so a
// smile per cell is not identifiable. The model therefore pools the smile across cells and keeps only the ATM level free
// per cell:
//   * per OBSERVED cell c a free ATM normal vol sigma_c;
//   * pooled smile shared by all cells (beta fixed, default 0):
//       rho(T) = clip(rho_0 + rho_1 ln T, -rho_clip, rho_clip),   nu(T) = nu_0 T^(-gamma),   nu_0 > 0, gamma in [0, 1];
//   * trade i (own T_i, F_i, K_i) in cell c: model vol = sabr_normal_vol(F_i, K_i, T_i; alpha, beta, rho(T_i), nu(T_i))
//     with alpha = sabr_atm_alpha(F_i, T_i, sigma_c, beta, rho(T_i), nu(T_i)), i.e. every trade sees the ATM-exact SABR
//     smile of its own expiry and forward whose ATM vol is its cell's sigma_c.
// One joint bounded Levenberg-Marquardt over (rho_0, rho_1, nu_0, gamma, sigma_c ...) using rvx::math::levenberg_marquardt
// (optimize.hpp; forward-difference Jacobian). Box via an unconstrained map like the SABR calibrator's: ln sigma_c free
// (sigma_c > 0), nu_0 in [nu0_min, nu0_max] through a log-logistic map, gamma in (0, 1) through a logistic, rho_0 and
// rho_1 free (rho(T) itself is clipped). Honest status.
//
// Multi-start (SurfaceFitOptions::multi_start, default true): the pooled smile is not convex in (rho_0, rho_1, nu_0, gamma),
// so the LM is run from a deterministic grid of 12 starts, gamma in {0.1, 0.5, 0.9} (outermost) x rho_0 in {-0.4, 0.0} x
// nu_0 in {0.3, 0.8} (rho_1 = rho1_init, the cells' ATM vols from the data as for a single start; grid nu_0 outside the
// (nu0_min, nu0_max) box are skipped), then the options' own initial guess (rho0_init .. gamma_init) as the last start.
// The start with the lowest final cost wins (ties -> the first in that order, so the result is deterministic and does not
// depend on the thread count). With multi_start = false only the initial guess is run (the earlier single-start behaviour,
// bit for bit). SurfaceFitResult reports the number of starts, how many ended within 1e-6 relative (+ 1e-12 absolute) of the
// best cost, the lowest-cost other local minimum (any pooled parameter more than 1e-3 away from the winner's) with its LM
// status, and, as always, which parameters of the winner sit on a bound. A start whose LM ends where the SABR model rejects
// the parameters is counted as failed and cannot win.
//
// Bucketing (rule of the companion counterparty-credit-risk project): expiry bucket b if |T - b| <= max(min(0.25, b/3), 0.15 b) (+1e-12; nearest wins at a
// shared edge, ties -> the smaller); tenor = nearest bucket if within 0.5 y (ties -> the smaller), else unassigned.
// Unassigned trades are counted and excluded.
//
// Weights: w_i = sqrt(notional_i), capped at its `weight_cap_percentile` (default 0.9) over ALL assigned trades by the
// nearest-rank rule (sorted ascending, rank ceil(p n), 1-based); the cap is reported. The LM residual of trade i is
// w_i h(e_i), e_i = model - market in bp, where the weight multiplies the residual (so notional enters the loss as
// w_i^2 = notional up to the cap). Weights are then divided by their mean over the trades used in the fit (a pure scale:
// the minimiser is unchanged, residuals stay O(bp)); the reported weights and RMSEs use the normalised w_i.
//
// Loss: Huber with threshold delta (bp of vol, default 10) implemented as the LM on sqrt-Huber residuals (not IRLS):
//   h(e) = e for |e| <= delta, sign(e) sqrt(2 delta |e| - delta^2) beyond, so h(e)^2 = e^2 (quadratic) or
//   2 delta |e| - delta^2 (linear), C^1 at |e| = delta. LeastSquares: h(e) = e. A parameter set the model rejects
//   (no ATM alpha, non-positive vol) returns the penalty residual w_i * 1e4 (as the SABR calibrator does).
//
// OBSERVED cell: >= min_cell_trades assigned trades (default 3) AND >= 1 trade within +-atm_window_bp (default 50) of its
// own forward. Trades of non-observed cells are excluded from the fit (counted, reported). At least 2 observed cells are
// required. Initial sigma_c: the notional-weighted median vol (smallest vol whose cumulative notional >= 50% of the
// total) of the cell's trades within the ATM window.
//
// Gap filling and the cube: see fill_atm_gaps, build_real_cube. Data support of a Bermudan strip: data_support.
// ---------------------------------------------------------------------------------------------------------------------

enum class SurfaceLoss { LeastSquares, Huber };
[[nodiscard]] const char* to_string(SurfaceLoss l) noexcept;

// How a cell's ATM vol was obtained.
enum class FillMethod {
    Observed, // fitted from the cell's own trades
    Interp,   // linear interpolation in ln tenor / ln expiry strictly inside the observed hull on every axis used
    Extrap,   // at least one flat extension (outside the observed range of a row / of the observed rows) was used
};
[[nodiscard]] const char* to_string(FillMethod m) noexcept;

// How the unobserved cells of the ATM cube are filled (fill_atm_gaps). Spec is the rule of the study; Nearest and Idw exist only to
// measure how much a reserve depends on the fill (all three keep the observed cells and the pooled smile unchanged).
enum class FillRule {
    Spec,    // along tenor inside rows with >= 2 observed cells, then along expiry in every tenor column (see fill_atm_gaps)
    Nearest, // the ATM vol of the nearest observed cell in (ln T, ln tenor), Euclidean; ties -> lower expiry, then lower tenor
    Idw,     // inverse-distance weighting over all observed cells, weights 1 / d^2, same metric
};
[[nodiscard]] const char* to_string(FillRule r) noexcept;

struct SurfaceFitOptions {
    std::vector<double> expiries{0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0}; // strictly increasing, > 0
    std::vector<double> tenors{1.0, 2.0, 5.0, 10.0, 20.0, 30.0};            // strictly increasing, > 0
    double beta{0.0};
    double shift{0.0};
    double tenor_tolerance{0.5};          // years, nearest tenor bucket within this
    std::size_t min_cell_trades{3};
    double atm_window_bp{50.0};
    double weight_cap_percentile{0.9};    // in (0, 1]
    SurfaceLoss loss{SurfaceLoss::Huber};
    double huber_delta_bp{10.0};
    // Initial guess of the pooled smile (sigma_c start from the data).
    double rho0_init{-0.2}, rho1_init{0.0}, nu0_init{0.4}, gamma_init{0.3};
    double rho_clip{0.95};
    double nu0_min{1e-4}, nu0_max{5.0};
    int max_iter{200};
    double tol{1e-12};                    // LM relative cost / step tolerance
    double gtol{1e-4};                    // LM gradient test
    double fd_step{1e-6};                 // LM forward-difference step (relative)
    FillRule fill_rule{FillRule::Spec};   // how the unobserved cells are filled; does not affect the pooled fit
    bool multi_start{true};               // 12 grid starts + the initial guess (see the header comment); false = initial guess only
    // Per-cell independent fit with the Phase 1 calibrator for observed cells with >= this many assigned trades.
    std::size_t diagnostic_min_trades{20};
    AlphaMode diagnostic_alpha_mode{AlphaMode::Free};
    // Throws std::invalid_argument naming the field.
    void validate() const;
};

// The pooled smile functions.
struct PooledSmile {
    double rho0{}, rho1{}, nu0{}, gamma{};
    double rho_clip{0.95};
    [[nodiscard]] double rho(double T) const;
    [[nodiscard]] double nu(double T) const;
};

// One grid cell (row-major in SurfaceFitResult::cells: index i * tenors.size() + j).
struct SurfaceCell {
    std::size_t i{}, j{};              // indices into expiries / tenors
    double expiry{}, tenor{};          // the grid node
    int count{};                       // assigned trades
    int count_near_atm{};              // of which within the ATM window
    bool observed{};
    FillMethod method{FillMethod::Extrap};
    double atm_vol{};                  // absolute normal vol: fitted (observed) or filled
    double rho{}, nu{};                // pooled functions at the node expiry
    double rmse_bp{std::numeric_limits<double>::quiet_NaN()}; // weighted residual RMSE sqrt(sum w^2 e^2 / sum w^2), bp, observed cells only
};

// Residual of a trade used in the fit (trades of observed cells).
struct SurfaceTradeResidual {
    std::size_t trade{};               // index in the input list
    std::size_t cell{};                // flat cell index
    double model_vol_bp{}, market_vol_bp{}, residual_bp{}; // residual = model - market
    double weight{};                   // normalised w_i
};

// Independent per-cell fit (observed cells with >= diagnostic_min_trades assigned trades), next to the pooled smile.
// Construction: the cell's assigned trades form one smile of the Phase 1 calibrator at
//   F = notional-weighted median of the trades' forwards,  T = notional-weighted median of their expiries,
//   tenor = the bucket tenor, quote i at strike F + (K_i - F_i) (each trade's strike offset applied to the common F)
//   with its normal vol; quotes whose strikes agree within 1e-12 are merged (notional-weighted median vol, summed
//   weights); weights passed to the calibrator are w_i^2 (so its residual is w_i e_i, as in the pooled fit);
//   options: beta, shift of the fit, alpha_mode = diagnostic_alpha_mode (default Free: the cell's ATM level is fitted
//   too, as the scattered quotes give no clean ATM point), default bounds, plain least squares (no Huber).
struct CellDiagnostic {
    std::size_t i{}, j{};
    std::size_t n_trades{}, n_quotes{};
    double forward{}, expiry{};        // F and T of the construction
    bool ok{};                         // false when the calibrator rejected / failed on the smile (message says why)
    std::string message;
    vol::SabrParams params;            // cell fit (alpha, rho, nu) when ok
    double weighted_rmse_bp{};
    CalibrationStatus status{CalibrationStatus::MaxIter};
    std::vector<std::string> at_bound;
    double pooled_rho{}, pooled_nu{};  // the pooled functions at `expiry`
};

struct SurfaceFitResult {
    std::vector<double> expiries, tenors;
    double beta{}, shift{};
    SurfaceLoss loss{SurfaceLoss::Huber};
    double huber_delta_bp{};
    FillRule fill_rule{FillRule::Spec};
    PooledSmile pooled;
    std::vector<SurfaceCell> cells;    // full grid, row-major
    // LM
    CalibrationStatus status{CalibrationStatus::MaxIter};
    bool converged{};
    int iterations{};
    double gradient_measure{};
    double cost{};                     // sum of squared LM residuals (weighted, Huber-transformed)
    std::vector<std::string> at_bound; // "nu0", "gamma" within 0.1% of a bound of their (log-)box (of the winning start)
    // multi-start report (n_starts = 1 and the rest empty / zero when options.multi_start is false)
    int n_starts{};                    // LM runs (grid starts + the initial guess)
    int n_starts_failed{};             // runs that ended where the SABR model rejects the parameters (cannot win)
    int n_starts_at_best{};            // runs with final cost <= best * (1 + 1e-6) + 1e-12, the winner included
    bool has_second_minimum{};         // some run ended at a pooled parameter set > 1e-3 away (any parameter) from the winner's
    double second_cost{std::numeric_limits<double>::quiet_NaN()}; // the lowest cost among those runs
    PooledSmile second_pooled;         // and its pooled parameters
    CalibrationStatus second_status{CalibrationStatus::MaxIter};  // and its LM status
    int n_rho_clipped{};               // used trades whose pooled rho(T_i) sits on the clip
    double weighted_rmse_bp{};         // over all used trades, sqrt(sum w^2 e^2 / sum w^2)
    // trade accounting
    std::size_t n_trades{}, n_unassigned{}, n_excluded{}, n_used{};
    double weight_cap{};               // the percentile cap of sqrt(notional)
    std::vector<int> trade_cell;       // per input trade: flat cell index, -1 when unassigned
    std::vector<SurfaceTradeResidual> residuals; // trades used in the fit, in input order
    std::vector<CellDiagnostic> diagnostics;     // observed cells with enough trades, in cell order

    [[nodiscard]] std::size_t n_observed() const;
    [[nodiscard]] const SurfaceCell& cell(std::size_t i, std::size_t j) const { return cells[i * tenors.size() + j]; }
};

// ---- fit statistics ----
// Description of the residual distribution of a fit (trades used in the fit, residual = model - market in bp; the weights
// are the fit's normalised w_i):
//   median_abs_residual_bp  median of |residual| (mean of the two middle values for an even count);
//   p90_abs_residual_bp     90th percentile of |residual|, nearest rank ceil(0.9 n) of the ascending values;
//   n_gross                 trades with |residual| > gross_threshold_bp (default 50 bp, "gross prints");
//   gross_sse_share         their share of the weighted sum of squares sum w^2 e^2 (plain squares, not Huber-transformed);
//   rmse_pooled_bp          the fit's weighted RMSE sqrt(sum w^2 e^2 / sum w^2);
//   rmse_ex_gross_bp        the same over the trades that are not gross;
//   rmse_flat_atm_bp        the same for the FLAT-ATM-PER-CELL baseline: every observed cell fitted with one flat normal vol
//                           and no smile (rho = nu = 0, for which the beta-0 SABR vol of the cell is the constant sigma_c),
//                           sigma_c = argmin sum_i w_i^2 h(sigma - v_i)^2 over the cell's used trades with the SAME loss
//                           and delta as the fit (Huber: root of sum w_i^2 clamp(sigma - v_i, -delta, delta) by bisection;
//                           least squares: the weighted mean), v_i the market vols. Comparing rmse_pooled_bp with it shows
//                           what the pooled smile buys over a level per cell.
// NaN when there are no used trades (rmse_pooled_bp is copied from the fit).
struct SurfaceFitStats {
    std::size_t n_used{};
    double median_abs_residual_bp{std::numeric_limits<double>::quiet_NaN()};
    double p90_abs_residual_bp{std::numeric_limits<double>::quiet_NaN()};
    double gross_threshold_bp{50.0};
    std::size_t n_gross{};
    double gross_sse_share{0.0};
    double rmse_pooled_bp{std::numeric_limits<double>::quiet_NaN()};
    double rmse_ex_gross_bp{std::numeric_limits<double>::quiet_NaN()};
    double rmse_flat_atm_bp{std::numeric_limits<double>::quiet_NaN()};
};
[[nodiscard]] SurfaceFitStats surface_fit_stats(const SurfaceFitResult& fit, double gross_threshold_bp = 50.0);

// ---- bucketing ----
// Half-width of the expiry window of bucket b: max(min(0.25, b / 3), 0.15 b) years.
[[nodiscard]] double expiry_bucket_window(double bucket);
// Index of the grid expiry whose window contains T (nearest wins, ties -> smaller), nullopt when none does.
[[nodiscard]] std::optional<std::size_t> assign_expiry_bucket(const std::vector<double>& expiries, double T);
// Index of the nearest grid tenor within `tolerance` (+1e-12; ties -> smaller), nullopt otherwise.
[[nodiscard]] std::optional<std::size_t> assign_tenor_bucket(const std::vector<double>& tenors, double tenor, double tolerance = 0.5);

// ---- the fit ----
// Throws std::invalid_argument naming the input for: invalid options; an empty trade list; a trade with a non-finite or
// non-positive expiry / tenor / normal_vol / notional, a non-finite strike or forward, or (beta > 0) forward + shift <= 0 or
// strike + shift <= 0 ("trades[3].normal_vol ..."); no observed cell; fewer than 2 observed cells.
[[nodiscard]] SurfaceFitResult fit_sabr_surface(const std::vector<market::SwaptionTrade>& trades, const SurfaceFitOptions& options = {});

// ---- gap filling ----
struct AtmFill {
    std::vector<double> atm;           // row-major ne x nt (observed cells unchanged)
    std::vector<FillMethod> method;
};
// Fills the unobserved cells of a row-major expiries x tenors matrix of ATM vols (observed_atm entries of unobserved
// cells are ignored); observed cells are returned unchanged. Linear in the vol, in (ln T, ln tenor):
// FillRule::Spec
//   pass 1, along tenor inside every expiry row with >= 2 observed cells: linear in ln tenor between the nearest observed
//     cells of the row, flat outside the row's observed range. A row with exactly 1 observed cell is NOT filled here;
//   pass 2, along expiry in every tenor column, from the cells known after pass 1 (the completed rows with >= 2 observed
//     cells PLUS the observed cells of the rows with exactly 1 observed cell, which stay as observed): linear in ln T between
//     the nearest known cells of the column, flat outside. So a row with one observed cell gets its other cells from the
//     expiry direction. The fills of pass 2 are not sources of pass 2;
//   pass 3 (only if no row has >= 2 observed cells, so that some tenor columns had no source in pass 2): every row along
//     tenor from the columns completed by pass 2, linear in ln tenor, flat outside.
//   Method: Observed; else Interp when only interpolation was used (the cell lies strictly between two known cells of the
//     direction used, and neither of them was itself a flat extension); else Extrap.
// FillRule::Nearest / Idw: see FillRule; the method is Interp when the cell lies strictly inside the bounding box of the
//   observed cells in (ln T, ln tenor), else Extrap.
// Throws std::invalid_argument when no cell is observed or the sizes disagree.
[[nodiscard]] AtmFill fill_atm_gaps(const std::vector<double>& expiries, const std::vector<double>& tenors,
                                    const std::vector<double>& observed_atm, const std::vector<bool>& observed,
                                    FillRule rule = FillRule::Spec);

// ---- cube ----
struct RealCubeOptions {
    int fixed_freq{1};
};
// Full rectangular SabrCube on the fit's grid: each cell's ATM vol is the fitted / filled one, rho and nu the pooled
// functions at the node expiry, alpha re-solved ATM-exact at the cube curve's forward (swap_forward_annuity); beta and
// shift as fitted. Every cell gets status Converged (the cell is built ATM-exact; which cells are observed or filled is
// in fit.cells[..].method / observed, the SabrCube has no field for it). Throws std::invalid_argument (naming the cell)
// when no positive alpha exists for a cell.
[[nodiscard]] vol::SabrCube build_real_cube(const curve::DiscountCurve& curve, const SurfaceFitResult& fit,
                                            const RealCubeOptions& options = {});

// ---- data support ----
// Share of the bilinear interpolation weight of the Bermudan's co-terminal strip that lands on observed cells, in [0, 1]:
// for every exercise date k the instrument (expiry t_k, remaining tenor end - t_k) is located on the grid exactly as
// vol::SabrCube does (linear weights in the raw expiry / tenor, flat extrapolation = clamping to the edge node); its
// support is the sum of the weights of the four stencil nodes that are observed; the result is the mean over the
// exercises (the sum over the strip divided by the number of strip instruments). Cells of zero weight do not count.
// `observed` is row-major expiries x tenors. Throws std::invalid_argument for an invalid Bermudan or axes / flags.
[[nodiscard]] double data_support(const std::vector<double>& expiries, const std::vector<double>& tenors,
                                  const std::vector<bool>& observed, const trade::BermudanSwaption& bermudan);
[[nodiscard]] double data_support(const SurfaceFitResult& fit, const trade::BermudanSwaption& bermudan);
// With the grid of a cube (which must equal the fit's grid).
[[nodiscard]] double data_support(const SurfaceFitResult& fit, const vol::SabrCube& cube, const trade::BermudanSwaption& bermudan);

} // namespace rvx::calib
