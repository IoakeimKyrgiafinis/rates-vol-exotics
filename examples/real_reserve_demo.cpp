// Phase 7 demo: the Phase 6 model-reserve study on a REAL market (Eris SOFR curve, DTCC public swaption trades).
//
//   rvx_real_reserve_demo [trades.csv] [par_curve.csv] [out_dir] [--trades5d <trades_5d.csv>] [--quick]
//
// defaults: market/real/swaption_trades_2026-11-20_20d.csv, market/real/sofr_par_2026-11-20.csv, results/real, market/real/swaption_trades_2026-11-20_5d.csv.
// 1. Curve: the annual-coupon par curve (coupon_freq from the file) bootstrapped; optional check against the Eris discount factors (data/eris, gitignored; skipped when absent).
// 2. Pooled SABR surface fit (calib::fit_sabr_surface, defaults: 13 starts of the pooled smile, Huber loss) of the cleaned DTCC trades: a free ATM vol per OBSERVED cell, smile (rho, nu) pooled across cells,
//    the rest of the cube filled (FillRule::Spec); fit report (multi-start outcome, residual distribution, flat-ATM-per-cell baseline), per-cell diagnostic fits next to the pooled (rho, nu), data support of every trade strip on observed cells.
// 3. Book (100m each, signed, ATM strikes from the real curve): Europeans long 1y10y payer, short 2y10y receiver, long 1y5y payer; Bermudans long 5nc1 payer, long 10nc2 payer, short 10nc5
//    receiver, plus the Phase 6 comparison Bermudans short 20nc5 receiver ATM and long 10nc5 payer ATM + 100 bp.
// 4. The Phase 6 chain unchanged (same options as rvx_reserve_demo): kappa implied with band, value_book with the secondary-fit rule and the McCache, reserves (sum and netted),
//    attribution, scores, book limits, stress tests, delta sensitivity. No structure-limit table.
// 5. Robustness: the same fit + cube + kappa + reserve for the 5-day trade window (same curve); a fit / cube / valuation failure is reported as the result, not an abort.
// 6. Synthetic vs real for the three comparison Bermudans (synthetic numbers read from the committed results/ CSVs of Phase 6).
// 7. Fill sensitivity (both windows): the same observed cells and pooled smile with the rest of the cube filled by FillRule::Spec / Nearest / Idw; kappa*, band, RMSE* and reserve of every Bermudan under each.
// Writes into out_dir the Phase 6 CSV set (reserve_models, reserve_trades, reserve_book, reserve_stress, reserve_delta_sensitivity, kappa_implied) plus real_cube.csv, real_fit_trades.csv,
// real_support.csv, real_robustness.csv, real_vs_synthetic.csv, real_smiles.csv, real_curve_check.csv, real_fit_summary.csv, real_fill_sensitivity.csv and real_cell_diagnostics.csv (and the _5d versions of the cube / diagnostics); python/run_real_report.py turns them into results/real/real_report.md and SVGs.
// The run prints progress; --quick uses small Monte Carlo path counts (a smoke test, not the study).
#include "rvx/calib/sabr_surface_fit.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/market/swaption_trades.hpp"
#include "rvx/reserve/divergence.hpp"
#include "rvx/reserve/kappa_implied.hpp"
#include "rvx/reserve/limits.hpp"
#include "rvx/reserve/model_set.hpp"
#include "rvx/reserve/reserve.hpp"
#include "rvx/reserve/sensitivity.hpp"
#include "rvx/reserve/stress.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using namespace rvx;
using namespace rvx::reserve;

namespace {

constexpr double kNotional = 100e6;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kGrossBp = 50.0;     // a used trade with |residual| above this is a "gross print" (real_fit_trades.csv flag, fit statistics)
constexpr double kSupportMin = 0.20;  // verdict basis: a Bermudan counts only with at least this data support ... (see python/run_real_report.py)

trade::EuropeanSwaption european(const curve::DiscountCurve& c, double expiry, double tenor, double offset, bool payer) {
    trade::EuropeanSwaption e;
    e.expiry = expiry;
    e.leg = trade::FixedLeg{expiry, expiry + tenor, 1};
    e.strike = trade::leg_par_rate(c, e.leg).forward + offset;
    e.payer = payer;
    e.notional = kNotional;
    return e;
}

trade::BermudanSwaption bermudan(const curve::DiscountCurve& c, double end, double lockout, double offset, bool payer) {
    const double atm = trade::leg_par_rate(c, trade::FixedLeg{lockout, end, 1}).forward;
    return trade::make_bermudan_nc(end, lockout, 1, atm + offset, payer, kNotional);
}

double bp_of(double amount, double notional) { return 1e4 * amount / notional; }

// A European as the single-exercise Bermudan of the same swap: its strip is the one co-terminal instrument, so data_support is the stencil support of that one cell.
trade::BermudanSwaption single_exercise(const trade::EuropeanSwaption& e) {
    trade::BermudanSwaption b;
    b.exercise_times = {e.expiry};
    b.end = e.leg.end;
    b.freq = e.leg.freq;
    b.strike = e.strike;
    b.payer = e.payer;
    b.notional = e.notional;
    return b;
}

double support_of(const calib::SurfaceFitResult& fit, const risk::Trade& t) {
    if (const auto* b = std::get_if<trade::BermudanSwaption>(&t)) return calib::data_support(fit, *b);
    return calib::data_support(fit, single_exercise(std::get<trade::EuropeanSwaption>(t)));
}

std::size_t n_cheyette_variants(const TradeValuation& tv) {
    std::size_t n = 0;
    for (const auto& v : tv.variants)
        if (v.family == Family::Cheyette) ++n;
    return n;
}

std::size_t n_admitted_cheyette(const TradeValuation& tv) {
    std::size_t n = 0;
    for (const auto& v : tv.variants)
        if (v.family == Family::Cheyette && v.admissible) ++n;
    return n;
}

// ---- small CSV helpers -----------------------------------------------------------------------------------------------------------------------------------------------------
std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool quoted = false;
    for (char c : line) {
        if (c == '"') quoted = !quoted;
        else if (c == ',' && !quoted) { out.push_back(cur); cur.clear(); }
        else cur += c;
    }
    out.push_back(cur);
    return out;
}

using CsvRow = std::map<std::string, std::string>;

// Header-based reader for the committed Phase 6 result files (no quoting issues there); empty when the file is missing.
std::vector<CsvRow> read_csv_rows(const std::string& path) {
    std::vector<CsvRow> rows;
    std::ifstream in(path);
    if (!in) return rows;
    std::string line;
    std::vector<std::string> header;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        auto f = split_csv_line(line);
        if (header.empty()) { header = f; continue; }
        if (f.size() != header.size()) continue;
        CsvRow r;
        for (std::size_t i = 0; i < header.size(); ++i) r[header[i]] = f[i];
        rows.push_back(std::move(r));
    }
    return rows;
}

double to_num(const CsvRow& r, const std::string& key) {
    const auto it = r.find(key);
    if (it == r.end() || it->second.empty()) return kNaN;
    try { return std::stod(it->second); } catch (...) { return kNaN; }
}

std::string to_str(const CsvRow& r, const std::string& key) {
    const auto it = r.find(key);
    return it == r.end() ? std::string() : it->second;
}

std::string csv_text(std::string s) { // free text into one CSV field
    for (char& c : s)
        if (c == ',' || c == '\n' || c == '\r') c = ';';
    return s;
}

struct Csv {
    std::FILE* f{nullptr};
    explicit Csv(const std::string& path, const char* header) {
        f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + path);
        std::fprintf(f, "%s\n", header);
    }
    ~Csv() { if (f) std::fclose(f); }
    Csv(const Csv&) = delete;
    Csv& operator=(const Csv&) = delete;
};

// ---- the Eris curve check ----------------------------------------------------------------------------------------------------------------------------------------------
struct ErisNodes {
    std::vector<double> t, logdf; // t = days / 365 (ACT/365F), ln DF
};

// Eris_<date>_EOD_DiscountFactors_SOFR.csv: Date MM/DD/YYYY, DiscountFactor, ... one row per calendar day, first row = valuation date (DF 1).
bool load_eris(const std::string& path, ErisNodes& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::getline(in, line); // header
    int day0 = -1;
    auto days = [](int y, int m, int d) { // days from civil (Howard Hinnant)
        y -= m <= 2;
        const int era = (y >= 0 ? y : y - 399) / 400;
        const unsigned yoe = static_cast<unsigned>(y - era * 400);
        const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + static_cast<unsigned>(d) - 1;
        const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        return era * 146097 + static_cast<int>(doe) - 719468;
    };
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto f = split_csv_line(line);
        if (f.size() < 2) continue;
        int m = 0, d = 0, y = 0;
        if (std::sscanf(f[0].c_str(), "%d/%d/%d", &m, &d, &y) != 3) continue;
        const int dn = days(y, m, d);
        if (day0 < 0) day0 = dn;
        const double df = std::stod(f[1]);
        if (dn == day0) continue; // t = 0 row
        out.t.push_back((dn - day0) / 365.0);
        out.logdf.push_back(std::log(df));
    }
    return !out.t.empty();
}

double eris_zero(const ErisNodes& e, double t) { // log-linear DF between the daily nodes
    const auto it = std::lower_bound(e.t.begin(), e.t.end(), t);
    if (it == e.t.begin()) return -e.logdf.front() / e.t.front();
    if (it == e.t.end()) return -e.logdf.back() / e.t.back();
    const std::size_t i = static_cast<std::size_t>(it - e.t.begin());
    const double w = (t - e.t[i - 1]) / (e.t[i] - e.t[i - 1]);
    return -((1.0 - w) * e.logdf[i - 1] + w * e.logdf[i]) / t;
}

// ---- reports ---------------------------------------------------------------------------------------------------------------------------------------------------------------
void print_fit_report(const calib::SurfaceFitResult& fit, const std::vector<market::SwaptionTrade>& trades, const calib::SurfaceFitOptions& opt) {
    std::size_t n_exp = 0, n_ten = 0;
    for (const auto& t : trades) {
        if (!calib::assign_expiry_bucket(opt.expiries, t.expiry)) ++n_exp;
        else if (!calib::assign_tenor_bucket(opt.tenors, t.tenor, opt.tenor_tolerance)) ++n_ten;
    }
    std::printf("\n== (1) pooled SABR surface fit (beta %.1f, shift %.4f, loss %s, Huber delta %.1f bp) ==\n", fit.beta, fit.shift, to_string(fit.loss), fit.huber_delta_bp);
    std::printf("trades: %zu in the file | assigned to a grid cell %zu | unassigned %zu (expiry outside every window %zu, tenor not within %.1f y of the grid %zu) | in observed cells (used) %zu | excluded (cell not observed) %zu\n",
                fit.n_trades, fit.n_trades - fit.n_unassigned, fit.n_unassigned, n_exp, opt.tenor_tolerance, n_ten, fit.n_used, fit.n_excluded);
    std::printf("observed cells (>= %zu trades and >= 1 within +-%.0f bp of the forward): %zu of %zu; weight = sqrt(notional) capped at its %.0f-th percentile = %.1f (sqrt currency units)\n",
                opt.min_cell_trades, opt.atm_window_bp, fit.n_observed(), fit.cells.size(), 100.0 * opt.weight_cap_percentile, fit.weight_cap);
    std::printf("LM: status %s, converged %s, %d iterations, gradient measure %.3g, cost %.4g; at bound:", to_string(fit.status), fit.converged ? "yes" : "no", fit.iterations, fit.gradient_measure, fit.cost);
    if (fit.at_bound.empty()) std::printf(" none");
    for (const auto& b : fit.at_bound) std::printf(" %s", b.c_str());
    std::printf("; trades with rho on the clip: %d\n", fit.n_rho_clipped);
    std::printf("pooled smile: rho0 %.4f, rho1 %.4f, nu0 %.4f, gamma %.4f   ->  rho / nu at T = 1y: %.3f / %.4f, 5y: %.3f / %.4f, 10y: %.3f / %.4f\n", fit.pooled.rho0, fit.pooled.rho1,
                fit.pooled.nu0, fit.pooled.gamma, fit.pooled.rho(1.0), fit.pooled.nu(1.0), fit.pooled.rho(5.0), fit.pooled.nu(5.0), fit.pooled.rho(10.0), fit.pooled.nu(10.0));
    std::printf("weighted residual RMSE over all used trades: %.3f bp of normal vol\n", fit.weighted_rmse_bp);
    std::printf("multi-start: %d starts (%d failed), %d of them end within 1e-6 relative of the best cost %.4g (winner at bound:", fit.n_starts, fit.n_starts_failed, fit.n_starts_at_best, fit.cost);
    if (fit.at_bound.empty()) std::printf(" none");
    for (const auto& b : fit.at_bound) std::printf(" %s", b.c_str());
    if (fit.has_second_minimum)
        std::printf("); next distinct minimum: cost %.4g (%+.1f%%), rho0 %.3f rho1 %.3f nu0 %.3f gamma %.3f, LM %s\n", fit.second_cost, 100.0 * (fit.second_cost / fit.cost - 1.0), fit.second_pooled.rho0,
                    fit.second_pooled.rho1, fit.second_pooled.nu0, fit.second_pooled.gamma, to_string(fit.second_status));
    else
        std::printf("); no other distinct minimum among the starts\n");
    const auto st = calib::surface_fit_stats(fit, kGrossBp);
    std::printf("residual distribution (model - market, %zu used trades): median |res| %.1f bp, 90th percentile %.1f bp; %zu gross prints (|res| > %.0f bp) carry %.0f%% of the weighted SSE; weighted RMSE without them %.1f bp\n",
                st.n_used, st.median_abs_residual_bp, st.p90_abs_residual_bp, st.n_gross, st.gross_threshold_bp, 100.0 * st.gross_sse_share, st.rmse_ex_gross_bp);
    std::printf("flat-ATM-per-cell baseline (each observed cell fitted with one flat vol, rho = nu = 0, same %s loss and weights): weighted RMSE %.1f bp vs %.1f bp for the pooled smile -> the smile buys %.1f bp\n",
                to_string(fit.loss), st.rmse_flat_atm_bp, st.rmse_pooled_bp, st.rmse_flat_atm_bp - st.rmse_pooled_bp);

    std::printf("\nobserved cells (expiry y x tenor y):\n%8s %7s %7s %9s %10s %11s\n", "expiry", "tenor", "trades", "near ATM", "ATM vol bp", "RMSE bp");
    for (const auto& c : fit.cells)
        if (c.observed) std::printf("%8.2f %7.0f %7d %9d %10.2f %11.3f\n", c.expiry, c.tenor, c.count, c.count_near_atm, 1e4 * c.atm_vol, c.rmse_bp);

    std::printf("\nper-cell independent SABR fit (cells with >= %zu trades; Phase 1 calibrator, alpha %s) next to the pooled (rho, nu) at the cell's expiry:\n", opt.diagnostic_min_trades,
                opt.diagnostic_alpha_mode == calib::AlphaMode::Free ? "free" : "ATM-exact");
    std::printf("%8s %7s %7s %7s | %9s %9s | %9s %9s | %9s %-10s %s\n", "expiry", "tenor", "trades", "quotes", "cell rho", "pool rho", "cell nu", "pool nu", "RMSE bp", "LM status", "note");
    for (const auto& d : fit.diagnostics) {
        const auto& c = fit.cell(d.i, d.j);
        if (!d.ok) { std::printf("%8.2f %7.0f %7zu %7zu | %9s %9.3f | %9s %9.4f | %9s %-10s %s\n", c.expiry, c.tenor, d.n_trades, d.n_quotes, "-", d.pooled_rho, "-", d.pooled_nu, "-", "failed", d.message.c_str()); continue; }
        std::string bound;
        for (const auto& b : d.at_bound) bound += (bound.empty() ? "" : ",") + b;
        std::printf("%8.2f %7.0f %7zu %7zu | %9.3f %9.3f | %9.4f %9.4f | %9.3f %-10s %s\n", c.expiry, c.tenor, d.n_trades, d.n_quotes, d.params.rho, d.pooled_rho, d.params.nu, d.pooled_nu,
                    d.weighted_rmse_bp, to_string(d.status), bound.empty() ? "" : ("at bound: " + bound).c_str());
    }

    std::size_t n_obs = 0, n_int = 0, n_ext = 0;
    for (const auto& c : fit.cells) {
        if (c.method == calib::FillMethod::Observed) ++n_obs;
        else if (c.method == calib::FillMethod::Interp) ++n_int;
        else ++n_ext;
    }
    std::printf("\ncube cells: %zu observed, %zu filled by interpolation (inside the observed hull), %zu filled by (partly) flat extrapolation; total %zu\n", n_obs, n_int, n_ext, fit.cells.size());
}

void write_cube_csv(const calib::SurfaceFitResult& fit, const std::string& path) {
    Csv f(path, "expiry_years,tenor_years,atm_vol_bp,rho,nu,observed,method,count,count_near_atm,rmse_bp");
    for (const auto& c : fit.cells)
        std::fprintf(f.f, "%g,%g,%.6f,%.6f,%.6f,%d,%s,%d,%d,%.6f\n", c.expiry, c.tenor, 1e4 * c.atm_vol, c.rho, c.nu, c.observed ? 1 : 0, to_string(c.method), c.count, c.count_near_atm, c.rmse_bp);
}

void write_fit_trades_csv(const calib::SurfaceFitResult& fit, const std::vector<market::SwaptionTrade>& trades, const std::string& path) {
    Csv f(path, "trade,execution_date,expiry_years,tenor_years,cell,moneyness_bp,market_vol_bp,model_vol_bp,residual_bp,weight,notional,type,status,gross");
    std::map<std::size_t, const calib::SurfaceTradeResidual*> by_trade;
    for (const auto& r : fit.residuals) by_trade[r.trade] = &r;
    for (std::size_t i = 0; i < trades.size(); ++i) {
        const auto& t = trades[i];
        const auto it = by_trade.find(i);
        const int cell = fit.trade_cell[i];
        const char* status = cell < 0 ? "unassigned" : (it != by_trade.end() ? "used" : "excluded");
        // gross = 1 for a used trade with |residual| > kGrossBp (a gross print), 0 for the other used trades, empty for trades not used in the fit
        const std::string gross = it == by_trade.end() ? "" : (std::abs(it->second->residual_bp) > kGrossBp ? "1" : "0");
        std::fprintf(f.f, "%zu,%s,%.6f,%.6f,%d,%.4f,%.4f,%.4f,%.4f,%.6f,%.0f,%s,%s,%s\n", i, t.execution_date.c_str(), t.expiry, t.tenor, cell, 1e4 * (t.strike - t.forward), 1e4 * t.normal_vol,
                     it != by_trade.end() ? it->second->model_vol_bp : kNaN, it != by_trade.end() ? it->second->residual_bp : kNaN, it != by_trade.end() ? it->second->weight : kNaN, t.notional,
                     market::to_string(t.type), status, gross.c_str());
    }
}

// Pooled smile (cube cell at its node) and the per-cell diagnostic smile on an offset grid, for the report's smile plots.
void write_smiles_csv(const calib::SurfaceFitResult& fit, const vol::SabrCube& cube, const std::string& path) {
    Csv f(path, "cell_i,cell_j,expiry_years,tenor_years,forward,offset_bp,pooled_vol_bp,cell_fit_vol_bp");
    for (const auto& c : fit.cells) {
        if (!c.observed) continue;
        const double F = cube.forward(c.expiry, c.tenor);
        const calib::CellDiagnostic* diag = nullptr;
        for (const auto& d : fit.diagnostics)
            if (d.i == c.i && d.j == c.j && d.ok) diag = &d;
        for (int off = -200; off <= 200; off += 10) {
            double pooled = kNaN, own = kNaN;
            try { pooled = 1e4 * cube.normal_vol(c.expiry, c.tenor, F + 1e-4 * off); } catch (const std::exception&) {}
            if (diag) try { own = 1e4 * vol::sabr_normal_vol(diag->forward, diag->forward + 1e-4 * off, diag->expiry, diag->params); } catch (const std::exception&) {}
            std::fprintf(f.f, "%zu,%zu,%g,%g,%.8f,%d,%.4f,%.4f\n", c.i, c.j, c.expiry, c.tenor, F, off, pooled, own);
        }
    }
}

// One row per trade window: trade accounting, pooled parameters, LM status, filled-cell counts; and the per-cell diagnostic fits next to the pooled (rho, nu).
void write_fit_summary_row(Csv& f, const std::string& window, const calib::SurfaceFitResult& fit, const calib::SurfaceFitOptions& opt, const std::vector<market::SwaptionTrade>& trades) {
    std::size_t n_exp = 0, n_ten = 0, n_int = 0, n_ext = 0;
    for (const auto& t : trades) {
        if (!calib::assign_expiry_bucket(opt.expiries, t.expiry)) ++n_exp;
        else if (!calib::assign_tenor_bucket(opt.tenors, t.tenor, opt.tenor_tolerance)) ++n_ten;
    }
    for (const auto& c : fit.cells) {
        if (c.method == calib::FillMethod::Interp) ++n_int;
        else if (c.method == calib::FillMethod::Extrap) ++n_ext;
    }
    std::string bound;
    for (const auto& b : fit.at_bound) bound += (bound.empty() ? "" : ";") + b;
    const auto st = calib::surface_fit_stats(fit, kGrossBp);
    std::fprintf(f.f, "%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%s,%d,%s,%.4f,%.2f,%zu,%zu,%.4f,%d,%d,%d,%.4f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%zu,%.6f,%.4f,%.4f\n", window.c_str(),
                 fit.n_trades, fit.n_trades - fit.n_unassigned, fit.n_unassigned, n_exp, n_ten, fit.n_used, fit.n_excluded, fit.n_observed(), fit.cells.size(), fit.pooled.rho0, fit.pooled.rho1,
                 fit.pooled.nu0, fit.pooled.gamma, to_string(fit.status), fit.iterations, bound.empty() ? "none" : bound.c_str(), fit.weighted_rmse_bp, fit.weight_cap, n_int, n_ext, fit.cost,
                 fit.n_starts, fit.n_starts_failed, fit.n_starts_at_best, fit.has_second_minimum ? fit.second_cost : kNaN, fit.has_second_minimum ? fit.second_pooled.rho0 : kNaN,
                 fit.has_second_minimum ? fit.second_pooled.rho1 : kNaN, fit.has_second_minimum ? fit.second_pooled.nu0 : kNaN, fit.has_second_minimum ? fit.second_pooled.gamma : kNaN,
                 st.median_abs_residual_bp, st.p90_abs_residual_bp, st.n_gross, st.gross_sse_share, st.rmse_ex_gross_bp, st.rmse_flat_atm_bp);
}

void write_diagnostics_csv(const calib::SurfaceFitResult& fit, const std::string& path) {
    Csv f(path, "expiry_years,tenor_years,n_trades,n_quotes,ok,cell_rho,cell_nu,pooled_rho,pooled_nu,cell_rmse_bp,lm_status,at_bound,message");
    for (const auto& d : fit.diagnostics) {
        const auto& c = fit.cell(d.i, d.j);
        std::string bound;
        for (const auto& b : d.at_bound) bound += (bound.empty() ? "" : ";") + b;
        std::fprintf(f.f, "%g,%g,%zu,%zu,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%s,%s\n", c.expiry, c.tenor, d.n_trades, d.n_quotes, d.ok ? 1 : 0, d.ok ? d.params.rho : kNaN, d.ok ? d.params.nu : kNaN, d.pooled_rho,
                     d.pooled_nu, d.ok ? d.weighted_rmse_bp : kNaN, d.ok ? to_string(d.status) : "failed", bound.c_str(), csv_text(d.message).c_str());
    }
}

// ---- one trade window (fit + cube + valuation) ---------------------------------------------------------------------------------------------------------------------
struct Window {
    std::string name;
    std::string path;
    std::size_t n_trades_file{0};
    bool ok{false};
    std::string failure;
    calib::SurfaceFitResult fit;
    std::unique_ptr<risk::MarketState> state;
    std::vector<TradeValuation> vals;
    std::vector<TradeReserve> res_n, res_r;
    BookReserve bk, bk_raw;
    std::vector<double> support; // per book position
};

std::unique_ptr<risk::MarketState> build_state(const market::ParCurveQuotes& par, const calib::SurfaceFitResult& fit) {
    const auto curve = curve::bootstrap_par_curve(par.tenors, par.par_yields, par.coupon_freq);
    const auto cube = calib::build_real_cube(curve, fit);
    std::vector<vol::SabrCubeCell> cells;
    for (std::size_t i = 0; i < cube.expiries().size(); ++i)
        for (std::size_t j = 0; j < cube.tenors().size(); ++j) cells.push_back(cube.cell(i, j));
    return std::make_unique<risk::MarketState>(par, std::move(cells), risk::SmileDynamics::StickyAtm, 1);
}

void write_robustness_rows(Csv& f, const Window& w, const std::vector<Position>& book) {
    for (std::size_t i = 0; i < book.size(); ++i) {
        if (!w.ok) {
            std::fprintf(f.f, "%s,%s,%.0f,%zu,%zu,%zu,failed,%s,nan,nan,nan,nan,,nan,nan,nan,,nan,nan,nan,nan,nan,nan,nan\n", w.name.c_str(), book[i].id.c_str(), book[i].quantity, w.n_trades_file, w.fit.n_used,
                         w.fit.n_observed(), csv_text(w.failure).c_str());
            continue;
        }
        const auto& tv = w.vals[i];
        const auto& rn = w.res_n[i];
        std::fprintf(f.f, "%s,%s,%.0f,%zu,%zu,%zu,ok,,%.6f,%.6f,%.6f,%.6f,%s,%d,%.2f,%.6f,%s,%zu,%.6f,%.2f,%.2f,%.2f,%.2f,%zu\n", w.name.c_str(), tv.id.c_str(), tv.quantity, w.n_trades_file, w.fit.n_used, w.fit.n_observed(),
                     tv.has_kappa_fit ? tv.kappa.kappa_star : kNaN, tv.has_kappa_fit ? tv.kappa.rmse_star_bp : kNaN, tv.has_kappa_fit ? tv.band_lo : kNaN, tv.has_kappa_fit ? tv.band_hi : kNaN,
                     csv_text(tv.kappa_flags).c_str(), rn.defined ? 1 : 0, rn.defined ? rn.reserve : kNaN, rn.defined ? bp_of(rn.reserve / std::abs(tv.quantity), tv.notional) : kNaN,
                     rn.binding_variant.c_str(), n_admitted_cheyette(tv), w.support.empty() ? kNaN : w.support[i], rn.defined ? rn.attr_kappa : kNaN, rn.defined ? rn.attr_factor : kNaN,
                     rn.defined ? rn.attr_calibration : kNaN, rn.defined ? rn.attr_mc : kNaN, n_cheyette_variants(tv));
    }
}

// ---- fill sensitivity: the same observed cells and pooled smile, three ways of filling the rest of the cube ---------------------------------------------------------------------
struct FillRow {
    std::string window, trade_id;
    calib::FillRule rule{calib::FillRule::Spec};
    bool ok{false};
    std::string failure;
    bool has_kappa{false}, defined{false};
    double kappa_star{kNaN}, rmse_star{kNaN}, band_lo{kNaN}, band_hi{kNaN}, reserve{kNaN}, reserve_bp{kNaN}, support{kNaN};
    std::string binding, flags;
};

FillRow make_fill_row(const std::string& window, calib::FillRule rule, const TradeValuation& tv, const TradeReserve& rn, double support) {
    FillRow r;
    r.window = window;
    r.trade_id = tv.id;
    r.rule = rule;
    r.ok = true;
    r.has_kappa = tv.has_kappa_fit;
    if (tv.has_kappa_fit) {
        r.kappa_star = tv.kappa.kappa_star;
        r.rmse_star = tv.kappa.rmse_star_bp;
        r.band_lo = tv.band_lo;
        r.band_hi = tv.band_hi;
    }
    r.defined = rn.defined;
    if (rn.defined) {
        r.reserve = rn.reserve;
        r.reserve_bp = bp_of(rn.reserve / std::abs(tv.quantity), tv.notional);
    }
    r.binding = rn.binding_variant;
    r.flags = tv.kappa_flags;
    r.support = support;
    return r;
}

// The spec rows come from the window's own valuation; the Nearest / Idw rows refit the window's trades with that fill rule (the pooled fit is identical, only the unobserved cells differ),
// rebuild the market state and value the window's Bermudans with a fresh McCache. A failure of an alternative is recorded as a failed row, not an abort.
std::vector<FillRow> run_fill_sensitivity(const Window& w, const std::vector<market::SwaptionTrade>& trades, const market::ParCurveQuotes& par, const calib::SurfaceFitOptions& fopt,
                                          const std::vector<Position>& book, const ModelSet& models, const ReserveOptions& ropt, const Progress& progress) {
    std::vector<std::size_t> berm; // book positions of the Bermudans
    std::vector<Position> berm_book;
    for (std::size_t i = 0; i < book.size(); ++i)
        if (std::holds_alternative<trade::BermudanSwaption>(book[i].trade)) {
            berm.push_back(i);
            berm_book.push_back(book[i]);
        }
    std::vector<FillRow> rows;
    for (std::size_t k = 0; k < berm.size(); ++k) rows.push_back(make_fill_row(w.name, calib::FillRule::Spec, w.vals[berm[k]], w.res_n[berm[k]], w.support[berm[k]]));
    auto failed_row = [&](calib::FillRule rule, std::size_t k, const std::string& why) {
        FillRow r;
        r.window = w.name;
        r.trade_id = book[berm[k]].id;
        r.rule = rule;
        r.failure = why;
        r.support = w.support[berm[k]];
        return r;
    };
    for (const auto rule : {calib::FillRule::Nearest, calib::FillRule::Idw}) {
        std::unique_ptr<risk::MarketState> state;
        try {
            calib::SurfaceFitOptions o = fopt;
            o.fill_rule = rule;
            state = build_state(par, calib::fit_sabr_surface(trades, o));
        } catch (const std::exception& e) {
            for (std::size_t k = 0; k < berm.size(); ++k) rows.push_back(failed_row(rule, k, e.what()));
            continue;
        }
        McCache cache;
        ValuationOptions vo;
        vo.cache = &cache;
        progress(w.name + " window, fill " + calib::to_string(rule) + ": valuing the Bermudans");
        for (std::size_t k = 0; k < berm.size(); ++k) { // one trade at a time: a trade whose kappa fit fails on this cube is a failed row, the others are still valued
            try {
                const auto vals = value_book({berm_book[k]}, *state, models, vo, progress);
                const auto in = make_reserve_input(vals.front(), ReserveBasis::Normalised);
                rows.push_back(make_fill_row(w.name, rule, vals.front(), compute_reserve(in, ropt), w.support[berm[k]]));
            } catch (const std::exception& e) {
                rows.push_back(failed_row(rule, k, e.what()));
            }
        }
    }
    return rows;
}

const FillRow* find_fill_row(const std::vector<FillRow>& rows, const std::string& id, calib::FillRule rule) {
    for (const auto& r : rows)
        if (r.trade_id == id && r.rule == rule) return &r;
    return nullptr;
}

// A kappa* is inside the spec-fill band when both kappa fits exist and lo <= kappa* <= hi of the spec row.
bool inside_spec_band(const std::vector<FillRow>& rows, const FillRow& r) {
    const FillRow* spec = find_fill_row(rows, r.trade_id, calib::FillRule::Spec);
    if (!spec || !spec->has_kappa || !r.ok || !r.has_kappa) return false;
    return r.kappa_star >= spec->band_lo && r.kappa_star <= spec->band_hi;
}

// Verdict basis (rule fixed before the run): the data support is at least kSupportMin AND kappa* under both alternative fills stays inside the spec-fill band.
bool counts_for_verdicts(const std::vector<FillRow>& rows, const std::string& id) {
    const FillRow* spec = find_fill_row(rows, id, calib::FillRule::Spec);
    const FillRow* nn = find_fill_row(rows, id, calib::FillRule::Nearest);
    const FillRow* idw = find_fill_row(rows, id, calib::FillRule::Idw);
    return spec && nn && idw && spec->support >= kSupportMin && inside_spec_band(rows, *nn) && inside_spec_band(rows, *idw);
}

void write_fill_sensitivity_rows(Csv& f, const std::vector<FillRow>& rows) {
    for (const auto& r : rows)
        std::fprintf(f.f, "%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.2f,%.4f,%s,%s,%d\n", r.window.c_str(), r.trade_id.c_str(), calib::to_string(r.rule), r.ok ? "ok" : "failed", csv_text(r.failure).c_str(),
                     r.support, r.kappa_star, r.rmse_star, r.band_lo, r.band_hi, inside_spec_band(rows, r) ? 1 : 0, r.reserve, r.reserve_bp, csv_text(r.binding).c_str(), csv_text(r.flags).c_str(), r.defined ? 1 : 0);
}

void print_fill_sensitivity(const std::vector<FillRow>& rows, const std::string& window) {
    std::printf("\n%s window: the same observed cells, three fills of the rest of the cube (spec = along tenor in rows with >= 2 observed cells, then along expiry; nearest observed cell; inverse distance^2)\n", window.c_str());
    std::printf("%-24s %7s | %8s %17s %7s %10s | %9s %7s %10s | %8s %7s %10s | %s\n", "trade", "support", "spec k*", "band", "RMSE*", "reserve", "nearest k*", "RMSE*", "reserve", "idw k*", "RMSE*", "reserve", "verdict basis");
    std::vector<std::string> ids;
    for (const auto& r : rows)
        if (r.rule == calib::FillRule::Spec) ids.push_back(r.trade_id);
    for (const auto& id : ids) {
        const FillRow* s = find_fill_row(rows, id, calib::FillRule::Spec);
        const FillRow* n = find_fill_row(rows, id, calib::FillRule::Nearest);
        const FillRow* d = find_fill_row(rows, id, calib::FillRule::Idw);
        std::printf("%-24s %6.1f%% | %8.4f [%7.4f,%7.4f] %7.3f %10.0f |", id.c_str(), 100.0 * s->support, s->kappa_star, s->band_lo, s->band_hi, s->rmse_star, s->reserve);
        for (const FillRow* r : {n, d}) {
            if (!r || !r->ok) std::printf(" %9s %7s %10s |", "failed", "-", "-");
            else std::printf(" %8.4f%s %7.3f %10.0f |", r->kappa_star, inside_spec_band(rows, *r) ? " " : "*", r->rmse_star, r->reserve);
        }
        std::printf(" %s\n", counts_for_verdicts(rows, id) ? "counts" : (s->support < kSupportMin ? "low support, not used" : "fill-dependent, not used"));
    }
    for (const auto& r : rows)
        if (!r.ok) std::printf("  FAILED %s under the %s fill: %s\n", r.trade_id.c_str(), calib::to_string(r.rule), r.failure.c_str());
    std::printf("(* = kappa* outside the spec-fill band; verdict basis: data support >= %.0f%% and kappa* inside the spec band under both alternative fills)\n", 100.0 * kSupportMin);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string trades_path = RVX_MARKET_DIR "/real/swaption_trades_2026-11-20_20d.csv";
        std::string par_path = RVX_MARKET_DIR "/real/sofr_par_2026-11-20.csv";
        std::string out_dir = std::string(RVX_RESULTS_DIR) + "/real";
        std::string trades5d_path = RVX_MARKET_DIR "/real/swaption_trades_2026-11-20_5d.csv";
        std::string eris_path = std::string(RVX_MARKET_DIR) + "/../data/eris/Eris_20261120_EOD_DiscountFactors_SOFR.csv";
        bool quick = false;
        int npos = 0;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--quick") == 0) quick = true;
            else if (std::strcmp(argv[i], "--trades5d") == 0 && i + 1 < argc) trades5d_path = argv[++i];
            else if (std::strcmp(argv[i], "--eris") == 0 && i + 1 < argc) eris_path = argv[++i];
            else if (npos == 0) { trades_path = argv[i]; ++npos; }
            else if (npos == 1) { par_path = argv[i]; ++npos; }
            else if (npos == 2) { out_dir = argv[i]; ++npos; }
            else throw std::invalid_argument(std::string("unexpected argument ") + argv[i]);
        }
        std::filesystem::create_directories(out_dir);
        Csv fsum(out_dir + "/real_fit_summary.csv",
                 "window,n_trades,n_assigned,n_unassigned,n_unassigned_expiry,n_unassigned_tenor,n_used,n_excluded,n_observed_cells,n_cells,rho0,rho1,nu0,gamma,lm_status,iterations,at_bound,weighted_rmse_bp,weight_cap,n_filled_interp,n_filled_extrap,"
                 "cost,n_starts,n_starts_failed,n_starts_at_best,second_cost,second_rho0,second_rho1,second_nu0,second_gamma,median_abs_res_bp,p90_abs_res_bp,n_gross,gross_sse_share,rmse_ex_gross_bp,rmse_flat_atm_bp");
        const auto t0 = std::chrono::steady_clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        const Progress progress = [&](const std::string& what) { std::printf("  [%7.1f s] %s\n", elapsed(), what.c_str()); std::fflush(stdout); };

        // ---- (0) curve ------------------------------------------------------------------------------------------------------------------------------------------------
        const auto par = market::load_par_curve_csv(par_path);
        const auto curve = curve::bootstrap_par_curve(par.tenors, par.par_yields, par.coupon_freq);
        std::printf("Phase 7 real-data demo%s\n", quick ? " (--quick: small path counts)" : "");
        std::printf("par curve %s (%zu quotes, coupon_freq %d); trades %s; 5d trades %s\n", par_path.c_str(), par.tenors.size(), par.coupon_freq, trades_path.c_str(), trades5d_path.c_str());
        std::printf("\n== (0) curve: annual-coupon SOFR par curve, bootstrapped ==\npar rates (annual fixed leg, tau = 1):");
        for (double T : {1.0, 2.0, 5.0, 10.0, 30.0}) std::printf("  %.0fy %.4f%%", T, 100.0 * trade::leg_par_rate(curve, trade::FixedLeg{0.0, T, 1}).forward);
        std::printf("\n");
        {
            ErisNodes eris;
            if (load_eris(eris_path, eris)) {
                Csv f(out_dir + "/real_curve_check.csv", "tenor_years,zero_bootstrapped,zero_eris,diff_bp,pillar");
                double max_pillar = 0.0, max_between = 0.0;
                for (int m = 6; m <= 360; ++m) {
                    const double t = m / 12.0;
                    bool pillar = false;
                    for (double p : par.tenors)
                        if (p >= 0.5 && std::abs(p - t) < 1e-9) pillar = true;
                    const double zb = curve.zero_rate(t), ze = eris_zero(eris, t);
                    const double d = 1e4 * (zb - ze);
                    std::fprintf(f.f, "%.6f,%.8f,%.8f,%.4f,%d\n", t, zb, ze, d, pillar ? 1 : 0);
                    (pillar ? max_pillar : max_between) = std::max(pillar ? max_pillar : max_between, std::abs(d));
                }
                std::printf("curve check vs Eris zero rates (continuous, ACT/365F), monthly 0.5y .. 30y: max |diff| at the par pillars %.3f bp, between pillars %.3f bp (%s)\n", max_pillar,
                            max_between, eris_path.c_str());
            } else {
                std::printf("curve check skipped: %s not found (the raw Eris file is not committed)\n", eris_path.c_str());
            }
        }

        // ---- (1) surface fit ------------------------------------------------------------------------------------------------------------------------------------------
        Window w20;
        w20.name = "20d";
        w20.path = trades_path;
        const auto trades = market::load_swaption_trades_csv(trades_path);
        w20.n_trades_file = trades.size();
        const calib::SurfaceFitOptions fopt;
        w20.fit = calib::fit_sabr_surface(trades, fopt);
        print_fit_report(w20.fit, trades, fopt);
        write_fit_summary_row(fsum, w20.name, w20.fit, fopt, trades);
        write_diagnostics_csv(w20.fit, out_dir + "/real_cell_diagnostics.csv");
        w20.state = build_state(par, w20.fit);
        const risk::MarketState& state = *w20.state;
        write_cube_csv(w20.fit, out_dir + "/real_cube.csv");
        write_fit_trades_csv(w20.fit, trades, out_dir + "/real_fit_trades.csv");
        write_smiles_csv(w20.fit, state.cube(), out_dir + "/real_smiles.csv");
        std::printf("[%7.1f s] fit and cube done\n", elapsed());

        // ---- (2) book -------------------------------------------------------------------------------------------------------------------------------------------------
        const std::vector<Position> book = {
            {"E 1y10y payer ATM", european(curve, 1.0, 10.0, 0.0, true), +1.0},
            {"E 2y10y receiver ATM", european(curve, 2.0, 10.0, 0.0, false), -1.0},
            {"E 1y5y payer ATM", european(curve, 1.0, 5.0, 0.0, true), +1.0},
            {"B 5nc1 payer ATM", bermudan(curve, 5.0, 1.0, 0.0, true), +1.0},
            {"B 10nc2 payer ATM", bermudan(curve, 10.0, 2.0, 0.0, true), +1.0},
            {"B 10nc5 receiver ATM", bermudan(curve, 10.0, 5.0, 0.0, false), -1.0},
            {"B 20nc5 receiver ATM", bermudan(curve, 20.0, 5.0, 0.0, false), -1.0},
            {"B 10nc5 payer ATM+100", bermudan(curve, 10.0, 5.0, 0.01, true), +1.0},
        };

        ModelSetOptions mo;
        if (quick) {
            mo.mc.n_regression = 1u << 12;
            mo.mc.n_pricing = 1u << 12;
            mo.mc.n_rules = 2;
            mo.mc.ab_outer = 60;
            mo.mc.ab_inner = 40;
        }
        const ModelSet models(mo);
        const ReserveOptions ropt; // k_se = 2
        const LimitOptions lopt;   // score threshold 2 bp, budget 1m
        std::printf("\n%zu positions, notional %.0f m each; Cheyette variants: %zu x (%zu rules x (2^%d regression + 2^%d pricing) Sobol paths), %.0f steps / year\n", book.size(), kNotional / 1e6,
                    models.cheyette_variants().size(), mo.mc.n_rules, static_cast<int>(std::lround(std::log2(static_cast<double>(mo.mc.n_regression)))),
                    static_cast<int>(std::lround(std::log2(static_cast<double>(mo.mc.n_pricing)))), mo.mc.steps_per_year);

        // ---- (3) data support -----------------------------------------------------------------------------------------------------------------------------------------
        for (const auto& p : book) w20.support.push_back(support_of(w20.fit, p.trade));
        {
            Csv f(out_dir + "/real_support.csv", "trade_id,kind,data_support");
            std::printf("\n== (2) data support: share of the co-terminal strip's interpolation weight that lands on OBSERVED cells ==\n");
            for (std::size_t i = 0; i < book.size(); ++i) {
                const bool berm = std::holds_alternative<trade::BermudanSwaption>(book[i].trade);
                std::fprintf(f.f, "%s,%s,%.6f\n", book[i].id.c_str(), berm ? "bermudan" : "european", w20.support[i]);
                std::printf("%-26s %-9s %6.1f%%\n", book[i].id.c_str(), berm ? "bermudan" : "european", 100.0 * w20.support[i]);
            }
        }

        // ---- (4) the Phase 6 chain ------------------------------------------------------------------------------------------------------------------------------------
        McCache cache; // the Cheyette prices of the book, shared with the delta sensitivity below
        ValuationOptions book_vo;
        book_vo.cache = &cache;
        w20.vals = value_book(book, state, models, book_vo, progress);
        for (auto& tv : w20.vals) attach_divergence(tv, desk_parallel_vega(state, tv, models));
        std::vector<ReserveInput> in_n, in_r;
        for (const auto& tv : w20.vals) {
            in_n.push_back(make_reserve_input(tv, ReserveBasis::Normalised));
            in_r.push_back(make_reserve_input(tv, ReserveBasis::Raw));
            w20.res_n.push_back(compute_reserve(in_n.back(), ropt));
            w20.res_r.push_back(compute_reserve(in_r.back(), ropt));
        }
        w20.bk = book_reserve(in_n, w20.res_n, ropt);
        w20.bk_raw = book_reserve(in_r, w20.res_r, ropt);
        w20.ok = true;
        const auto& vals = w20.vals;
        const auto& res_n = w20.res_n;
        const auto& res_r = w20.res_r;
        const BookReserve& bk = w20.bk;
        const BookReserve& bk_raw = w20.bk_raw;
        const auto tl = trade_limits(vals, res_n, lopt);
        const BookLimits bl = book_limits(vals, res_n, tl, lopt);
        write_models_csv(vals, out_dir + "/reserve_models.csv");
        write_trades_csv(out_dir + "/reserve_trades.csv", vals, res_n, res_r, tl);
        write_book_csv(out_dir + "/reserve_book.csv", bk, bk_raw, bl);
        write_kappa_csv(vals, out_dir + "/kappa_implied.csv");
        std::printf("[%7.1f s] book valued\n", elapsed());

        // ---- stress ---------------------------------------------------------------------------------------------------------------------------------------------------
        const StressResult sr = run_stress(state, vals, models, default_stress_scenarios(), {}, progress);
        write_stress_csv(sr, out_dir + "/reserve_stress.csv");
        std::printf("[%7.1f s] stress tests done\n", elapsed());

        // ---- delta sensitivity ----------------------------------------------------------------------------------------------------------------------------------------
        const std::vector<double> sens_deltas = {0.5, 2.0, 5.0};
        const DeltaSensitivity ds = delta_sensitivity(book, state, models, sens_deltas, book_vo, ropt, progress);
        write_delta_sensitivity_csv(ds, out_dir + "/reserve_delta_sensitivity.csv");
        std::printf("[%7.1f s] delta sensitivity done\n", elapsed());

        // ---- (5) robustness: the 5-day window --------------------------------------------------------------------------------------------------------------------------
        Window w5;
        w5.name = "5d";
        w5.path = trades5d_path;
        std::vector<market::SwaptionTrade> trades5;
        try {
            trades5 = market::load_swaption_trades_csv(trades5d_path);
            w5.n_trades_file = trades5.size();
            w5.fit = calib::fit_sabr_surface(trades5, fopt);
            print_fit_report(w5.fit, trades5, fopt);
            write_fit_summary_row(fsum, w5.name, w5.fit, fopt, trades5);
            write_diagnostics_csv(w5.fit, out_dir + "/real_cell_diagnostics_5d.csv");
            w5.state = build_state(par, w5.fit);
            for (const auto& p : book) w5.support.push_back(support_of(w5.fit, p.trade));
            progress("5-day window: fit and cube done, valuing the book");
            McCache cache5;
            ValuationOptions vo5;
            vo5.cache = &cache5;
            w5.vals = value_book(book, *w5.state, models, vo5, progress);
            std::vector<ReserveInput> in5;
            for (const auto& tv : w5.vals) {
                in5.push_back(make_reserve_input(tv, ReserveBasis::Normalised));
                w5.res_n.push_back(compute_reserve(in5.back(), ropt));
            }
            w5.bk = book_reserve(in5, w5.res_n, ropt);
            w5.ok = true;
            write_cube_csv(w5.fit, out_dir + "/real_cube_5d.csv");
        } catch (const std::exception& e) {
            w5.ok = false;
            w5.failure = e.what();
            std::printf("\n5-day window FAILED: %s\n", w5.failure.c_str());
        }
        {
            Csv f(out_dir + "/real_robustness.csv",
                  "window,trade_id,quantity,n_trades_file,n_trades_used,n_observed_cells,status,failure,kappa_star,kappa_rmse_star_bp,band_lo,band_hi,kappa_flags,defined,reserve,reserve_bp_of_notional,binding_variant,n_admitted_cheyette,data_support,attr_kappa,attr_factor,attr_calibration,attr_mc,n_cheyette_variants");
            write_robustness_rows(f, w20, book);
            write_robustness_rows(f, w5, book);
        }
        std::printf("[%7.1f s] 5-day window done\n", elapsed());

        // ---- (5b) fill sensitivity (both windows) ----------------------------------------------------------------------------------------------------------------------
        const std::vector<FillRow> fill20 = run_fill_sensitivity(w20, trades, par, fopt, book, models, ropt, progress);
        const std::vector<FillRow> fill5 = w5.ok ? run_fill_sensitivity(w5, trades5, par, fopt, book, models, ropt, progress) : std::vector<FillRow>{};
        {
            Csv f(out_dir + "/real_fill_sensitivity.csv",
                  "window,trade_id,fill,status,failure,data_support,kappa_star,kappa_rmse_star_bp,band_lo,band_hi,inside_spec_band,reserve,reserve_bp_of_notional,binding_variant,kappa_flags,defined");
            write_fill_sensitivity_rows(f, fill20);
            write_fill_sensitivity_rows(f, fill5);
        }
        std::printf("[%7.1f s] fill sensitivity done\n", elapsed());

        // ---- (6) synthetic vs real -------------------------------------------------------------------------------------------------------------------------------------
        const std::vector<std::string> cmp_ids = {"B 10nc2 payer ATM", "B 20nc5 receiver ATM", "B 10nc5 payer ATM+100"};
        const std::string syn_dir = RVX_RESULTS_DIR;
        const auto syn_trades = read_csv_rows(syn_dir + "/reserve_trades.csv");
        const auto syn_models = read_csv_rows(syn_dir + "/reserve_models.csv");
        const auto syn_kappa = read_csv_rows(syn_dir + "/kappa_implied.csv");
        {
            Csv f(out_dir + "/real_vs_synthetic.csv",
                  "trade_id,source,kappa_star,kappa_rmse_star_bp,band_lo,band_hi,reserve,reserve_bp_of_notional,binding_variant,attr_kappa,attr_factor,attr_calibration,attr_mc,n_admitted_cheyette,data_support");
            for (const auto& id : cmp_ids) {
                // synthetic (Phase 6, committed results)
                const CsvRow* st = nullptr;
                for (const auto& r : syn_trades)
                    if (to_str(r, "trade_id") == id) st = &r;
                double k_star = kNaN, k_rmse = kNaN;
                for (const auto& r : syn_kappa)
                    if (to_str(r, "trade_id") == id && to_str(r, "row_type") == "summary") { k_star = to_num(r, "kappa_star"); k_rmse = to_num(r, "rmse_star_bp"); }
                std::size_t n_chey = 0;
                for (const auto& r : syn_models)
                    if (to_str(r, "trade_id") == id && to_str(r, "family") == "cheyette" && to_str(r, "admissible") == "1") ++n_chey;
                if (st)
                    std::fprintf(f.f, "%s,synthetic,%.6f,%.6f,%.6f,%.6f,%.2f,%.4f,%s,%.2f,%.2f,%.2f,%.2f,%zu,nan\n", id.c_str(), k_star, k_rmse, to_num(*st, "band_lo"), to_num(*st, "band_hi"),
                                 to_num(*st, "reserve"), to_num(*st, "reserve_bp_of_notional"), to_str(*st, "binding_variant").c_str(), to_num(*st, "attr_kappa"), to_num(*st, "attr_factor"),
                                 to_num(*st, "attr_calibration"), to_num(*st, "attr_mc"), n_chey);
                else
                    std::fprintf(f.f, "%s,synthetic,nan,nan,nan,nan,nan,nan,,nan,nan,nan,nan,0,nan\n", id.c_str());
                // real (this run)
                for (std::size_t i = 0; i < book.size(); ++i) {
                    if (vals[i].id != id) continue;
                    const auto& tv = vals[i];
                    const auto& rn = res_n[i];
                    std::fprintf(f.f, "%s,real,%.6f,%.6f,%.6f,%.6f,%.2f,%.4f,%s,%.2f,%.2f,%.2f,%.2f,%zu,%.6f\n", id.c_str(), tv.kappa.kappa_star, tv.kappa.rmse_star_bp, tv.band_lo, tv.band_hi,
                                 rn.defined ? rn.reserve : kNaN, rn.defined ? bp_of(rn.reserve / std::abs(tv.quantity), tv.notional) : kNaN, rn.binding_variant.c_str(), rn.attr_kappa, rn.attr_factor,
                                 rn.attr_calibration, rn.attr_mc, n_admitted_cheyette(tv), w20.support[i]);
                }
            }
        }

        // ================================== headline tables ==========================================================================================================
        std::printf("\n== (a) market-implied kappa per Bermudan (LGM Atm-calibrated to the co-terminal strip; RMSE of the 1y / 2y-tenor secondary Europeans vs the REAL cube) ==\n");
        std::printf("%-26s %8s %10s %9s %9s %6s %s\n", "trade", "kappa*", "RMSE* bp", "band lo", "band hi", "#inst", "flags");
        for (const auto& tv : vals) {
            if (!tv.has_kappa_fit) continue;
            const auto& k = tv.kappa;
            std::printf("%-26s %8.4f %10.4f %9.4f %9.4f %6zu %s\n", tv.id.c_str(), k.kappa_star, k.rmse_star_bp, k.band_lo, k.band_hi, k.n_instruments, tv.kappa_flags.empty() ? "" : ("FLAG: " + tv.kappa_flags).c_str());
        }
        std::printf("(band = {kappa : RMSE <= RMSE* + %.1f bp}; RMSE range over the scanned kappa grid -0.05 .. 0.20:", KappaImpliedOptions{}.delta_bp);
        for (const auto& tv : vals)
            if (tv.has_kappa_fit) std::printf(" %.2f", tv.kappa.rmse_range_bp);
        std::printf(" bp)\n");

        std::printf("\n== (b) value of every variant (bp of notional; raw = the model's own price, norm = SABR European floor + switch premium; div = minus the desk) ==\n");
        for (const auto& tv : vals) {
            std::printf("\n%-26s qty %+.0f  desk kappa %.4f  SABR floor %.2f bp  desk vega %.0f per bp  (%s)\n", tv.id.c_str(), tv.quantity, tv.desk_kappa, bp_of(tv.sabr_floor, tv.notional),
                        tv.desk_vega_per_bp, tv.description.c_str());
            if (!tv.kappa_flags.empty()) std::printf("  KAPPA FIT FLAG: %s\n", tv.kappa_flags.c_str());
            std::printf("  secondary-fit rule %s: reference RMSE %.2f bp, delta %.2f bp, %zu secondary instruments\n", tv.secondary_rule ? "applied" : "not applied (single exercise)",
                        tv.secondary_reference_bp, tv.secondary_delta_bp, tv.n_secondary);
            std::printf("  %-22s %-5s %8s %9s %9s %9s %9s %8s %9s %9s %s\n", "variant", "adm", "sec RMSE", "raw", "own Euro", "premium", "norm", "norm s.e.", "raw div", "norm div", "note");
            for (const auto& v : tv.variants) {
                if (v.group == Group::Floor) continue;
                std::printf("  %-22s %-5s %8.2f %9.2f %9.2f %9.2f %9.2f %8.2f %+9.2f %+9.2f %s%s\n", v.name.c_str(), v.admissible ? "yes" : "NO", v.secondary_rmse_bp, bp_of(v.raw, tv.notional),
                            bp_of(v.own_european, tv.notional), bp_of(v.switch_premium, tv.notional), bp_of(v.normalised, tv.notional), bp_of(v.normalised_se, tv.notional),
                            v.raw_div_bp, v.norm_div_bp, v.in_reserve ? "" : "(reference) ", v.reason.c_str());
                if (v.has_ab) std::printf("    AB gap %.2f bp (s.e. %.2f), %.3f%% of the price\n", bp_of(v.ab_gap, tv.notional), bp_of(v.ab_gap_se, tv.notional), 100.0 * v.ab_gap_rel);
            }
        }

        std::printf("\n== (c) spread of the in-reserve variants per trade (bp of notional): raw vs normalised (max - min over admissible variants incl. the desk) ==\n");
        std::printf("%-26s %12s %12s %10s %10s\n", "trade", "raw spread", "norm spread", "raw/vega", "norm/vega");
        for (const auto& tv : vals) {
            double rmin = 1e300, rmax = -1e300, nmin = 1e300, nmax = -1e300;
            for (const auto& v : tv.variants) {
                if (!v.in_reserve || !v.admissible || !v.priced) continue;
                rmin = std::min(rmin, v.raw); rmax = std::max(rmax, v.raw);
                nmin = std::min(nmin, v.normalised); nmax = std::max(nmax, v.normalised);
            }
            const double vg = tv.desk_vega_per_bp;
            std::printf("%-26s %12.2f %12.2f %9.2fbp %9.2fbp\n", tv.id.c_str(), bp_of(rmax - rmin, tv.notional), bp_of(nmax - nmin, tv.notional), (rmax - rmin) / std::abs(vg), (nmax - nmin) / std::abs(vg));
        }

        std::printf("\n== (d) reserve per trade (currency, position level; k_se = %.0f) ==\n", ropt.k_se);
        std::printf("%-26s %4s %12s %12s %12s %10s %8s | %9s %9s %9s %9s | %-18s %5s\n", "trade", "qty", "reserve", "half-range", "raw reserve", "score bp", "flag", "kappa", "factor", "calib.", "MC",
                    "binding variant", "#Chey");
        for (std::size_t i = 0; i < vals.size(); ++i) {
            const auto &n = res_n[i], &r = res_r[i];
            std::printf("%-26s %+4.0f %12.0f %12.0f %12.0f %10.3f %8s | %9.0f %9.0f %9.0f %9.0f | %-18s %5zu\n", vals[i].id.c_str(), vals[i].quantity, n.defined ? n.reserve : NAN,
                        n.defined ? n.half_range : NAN, r.defined ? r.reserve : NAN, tl[i].score_bp, tl[i].above_threshold ? "ABOVE" : (n.defined ? "ok" : "UNDEF"), n.attr_kappa, n.attr_factor,
                        n.attr_calibration, n.attr_mc, n.binding_variant.c_str(), n_admitted_cheyette(vals[i]));
        }
        for (const auto& tv : vals)
            if (!tv.kappa_flags.empty()) std::printf("  FLAG %-26s kappa fit: %s (the reserve of this trade rests on a kappa that is not bounded by the secondary set)\n", tv.id.c_str(), tv.kappa_flags.c_str());
        std::printf("BOOK  reserve (sum, no netting) %.0f  | netted (joint variants, '%s', %zu candidates) %.0f  | diversification %.1f%% | raw reserve sum %.0f (netted %.0f)\n", bk.reserve,
                    bk.netted_variant.c_str(), bk.n_joint_variants, bk.reserve_netted, 100.0 * bk.diversification(), bk_raw.reserve, bk_raw.reserve_netted);
        std::printf("      attribution of the sum: kappa band %.0f, factor / skew %.0f, calibration %.0f, MC buffer %.0f%s\n", bk.attr_kappa, bk.attr_factor, bk.attr_calibration, bk.attr_mc,
                    bk.complete ? "" : "  (INCOMPLETE: some trades have no admissible variant)");
        std::printf("      limits: reserve / |net PV| %.2f%% (gross PV %.2f%%), book vega %.0f per bp -> reserve = %.2f bp of parallel vol, top-%zu trades hold %.1f%% of the reserve, %zu trade(s) above %.1f bp\n",
                    100.0 * bl.reserve_over_pv_net, 100.0 * bl.reserve_over_pv_gross, bl.vega, bl.reserve_over_vega_bp, lopt.top_n, 100.0 * bl.top_share, bl.n_flagged, lopt.score_threshold_bp);

        std::printf("\n== (e) stress tests (reduced model set: LGM band / grid / Atm in full, Cheyette default variant only; reserve = desk reserve of the book) ==\n");
        std::printf("full-set base book reserve %.0f; reduced-set base %.0f\n", sr.base_full_reserve, sr.scenarios.front().book_reserve);
        std::printf("%-16s %-8s %14s %14s %14s %14s %9s\n", "scenario", "set", "book P&L", "book reserve", "d reserve", "netted", "order chg");
        for (const auto* sp : [&] { std::vector<const StressScenarioResult*> v = {&sr.base_full}; for (const auto& x : sr.scenarios) v.push_back(&x); return v; }()) {
            const auto& s = *sp;
            std::printf("%-16s %-8s %14.0f %14.0f %+14.0f %14.0f %9zu\n", s.scenario.name.c_str(), s.model_set.c_str(), s.book_pnl, s.book_reserve, s.delta_reserve, s.book_reserve_netted, s.n_ordering_changes);
        }

        std::printf("\n== (f) sensitivity of the reserve to delta (the shared secondary-fit tolerance: kappa band and admissibility of every variant) ==\n");
        std::printf("%-26s", "trade");
        for (double d : sens_deltas) std::printf(" %12s%-4.1f", "delta ", d);
        std::printf("   admitted variants at delta = %.1f / %.1f / %.1f (alternatives)\n", sens_deltas[0], sens_deltas[1], sens_deltas[2]);
        for (std::size_t i = 0; i < book.size(); ++i) {
            std::printf("%-26s", book[i].id.c_str());
            for (std::size_t k = 0; k < sens_deltas.size(); ++k) std::printf(" %16.0f", ds.rows[k * book.size() + i].reserve);
            std::printf("   ");
            for (std::size_t k = 0; k < sens_deltas.size(); ++k) std::printf("%s%zu", k ? " / " : "", ds.rows[k * book.size() + i].n_alternatives);
            std::printf("\n");
        }
        std::printf("%-26s", "BOOK (sum)");
        for (const auto& b : ds.books) std::printf(" %16.0f", b.reserve);
        std::printf("\n");

        std::printf("\n== (g) robustness: 20-day vs 5-day trade window (same curve, same book) ==\n");
        if (!w5.ok) {
            std::printf("5-day window FAILED: %s\n", w5.failure.c_str());
        } else {
            std::printf("20d: %zu trades used in %zu observed cells; 5d: %zu trades used in %zu observed cells. pooled rho0 / rho1 / nu0 / gamma: 20d %.3f %.3f %.3f %.3f | 5d %.3f %.3f %.3f %.3f\n",
                        w20.fit.n_used, w20.fit.n_observed(), w5.fit.n_used, w5.fit.n_observed(), w20.fit.pooled.rho0, w20.fit.pooled.rho1, w20.fit.pooled.nu0, w20.fit.pooled.gamma,
                        w5.fit.pooled.rho0, w5.fit.pooled.rho1, w5.fit.pooled.nu0, w5.fit.pooled.gamma);
            std::printf("%-26s | %7s %7s %7s %8s %12s %8s %6s | %7s %7s %7s %8s %12s %8s %6s\n", "trade", "k* 20d", "lo", "hi", "RMSE*", "reserve 20d", "support", "#Chey", "k* 5d", "lo", "hi", "RMSE*",
                        "reserve 5d", "support", "#Chey");
            for (std::size_t i = 0; i < book.size(); ++i) {
                auto line = [&](const Window& w) {
                    const auto& tv = w.vals[i];
                    const auto& rn = w.res_n[i];
                    std::printf(" %7.4f %7.4f %7.4f %8.4f %12.0f %7.1f%% %6zu", tv.has_kappa_fit ? tv.kappa.kappa_star : NAN, tv.has_kappa_fit ? tv.band_lo : NAN, tv.has_kappa_fit ? tv.band_hi : NAN,
                                tv.has_kappa_fit ? tv.kappa.rmse_star_bp : NAN, rn.defined ? rn.reserve : NAN, 100.0 * w.support[i], n_admitted_cheyette(tv));
                };
                std::printf("%-26s |", book[i].id.c_str());
                line(w20);
                std::printf(" |");
                line(w5);
                std::printf("\n");
            }
            std::printf("%-26s | book reserve sum %.0f, netted %.0f %*s | book reserve sum %.0f, netted %.0f\n", "BOOK", w20.bk.reserve, w20.bk.reserve_netted, 20, "", w5.bk.reserve, w5.bk.reserve_netted);
        }

        std::printf("\n== (h) synthetic (Phase 6 fixture cube) vs real cube: the three comparison Bermudans ==\n");
        std::printf("%-24s %-9s %8s %9s %8s %8s %12s %-20s %9s %9s %9s %9s %6s\n", "trade", "source", "kappa*", "RMSE* bp", "band lo", "band hi", "reserve", "binding variant", "kappa", "factor", "calib.", "MC",
                    "#Chey");
        for (const auto& r : read_csv_rows(out_dir + "/real_vs_synthetic.csv"))
            std::printf("%-24s %-9s %8.4f %9.4f %8.4f %8.4f %12.0f %-20s %9.0f %9.0f %9.0f %9.0f %6s\n", to_str(r, "trade_id").c_str(), to_str(r, "source").c_str(), to_num(r, "kappa_star"),
                        to_num(r, "kappa_rmse_star_bp"), to_num(r, "band_lo"), to_num(r, "band_hi"), to_num(r, "reserve"), to_str(r, "binding_variant").c_str(), to_num(r, "attr_kappa"),
                        to_num(r, "attr_factor"), to_num(r, "attr_calibration"), to_num(r, "attr_mc"), to_str(r, "n_admitted_cheyette").c_str());

        std::printf("\n== (i) fill sensitivity: kappa*, band, RMSE* and reserve of every Bermudan under three fills of the unobserved cells (same observed cells, same pooled smile) ==");
        print_fill_sensitivity(fill20, "20d");
        if (w5.ok) print_fill_sensitivity(fill5, "5d");

        std::printf("\nwrote %s/{reserve_models,reserve_trades,reserve_book,reserve_stress,reserve_delta_sensitivity,kappa_implied,real_cube,real_fit_trades,real_support,real_robustness,real_vs_synthetic,real_smiles,real_curve_check,real_fit_summary,real_cell_diagnostics,real_fill_sensitivity}.csv; total %.1f s\n",
                    out_dir.c_str(), elapsed());
        return bk.complete ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_real_reserve_demo: %s\n", e.what());
        return 1;
    }
}
