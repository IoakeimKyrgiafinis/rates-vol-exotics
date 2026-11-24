// Phase 4 demo: Longstaff-Schwartz Bermudan swaptions with an Andersen-Broadie upper bound, LGM grid benchmark and 2-factor Cheyette prices.
//
//   rvx_lsm_demo [out_dir]
//
// 1. Bootstraps the discount curve from market/sample_par_curve.csv, calibrates the 24 fixture smiles and builds the SABR cube (as rvx_lgm_demo / rvx_cheyette_demo).
// 2. For the Bermudans 10nc1, 10nc2, 10nc5, 20nc5 (annual, payer and receiver, strikes ATM and ATM +- 100 bp: 24 trades), three models:
//    (a) "lgm": 1-factor LGM (StrikeMatched, kappa = 0.03): the grid price (Phase 2), the LSM low price and the Andersen-Broadie upper bound (500 outer x 200 inner
//        paths). The low price is RULE-REPLICATED (lsm_price_rule_replicated): 8 independent rules, each fitted on its own 2^15 Sobol regression paths (basis
//        {1, S, S^2, S^3}: S is the only state variable of the LGM, so no further regressors) and priced on its own 2^15 Sobol pricing paths (8 replicates); the reported low is the
//        mean over the rules and its s.e. is the spread across rules / sqrt(8), which includes the noise of the exercise rule (a single rule's low_se does not).
//        The upper bound and the exercise diagnostics are those of the first rule;
//    (b) "cheyette": 2-factor Cheyette calibrated with the Phase 3 defaults (kappa = 0.03 / 0.60, rho = -0.6, c = 0.8, fitted lambda(t) and skew b), Euler 24 steps per
//        year, one rule with regression 2^15 and pricing 2^15 Sobol paths in 8 replicates (s.e. of the pricing set only: the rule noise is not in it, the upper bound
//        gap is the check), basis {1, S, S^2, S^3, r, S r} (the state is 2-dimensional: short rate r = -ln P(t, t + 0.25) / 0.25 and the cross term), low and upper;
//    (c) "cheyette_b0": the Gaussian 2-factor model (FixedSkew b = 0), low only (single rule, pricing s.e.; no upper bound, hence no gap).
// 3. Writes, into out_dir (default results/), lsm_bermudans.csv (one row per trade and model: low, s.e., upper, s.e., AB gap, in-sample estimate, max European,
//    switch premium, and for the LGM the grid price, the number of rules, the spread of one rule's low and the low of the rule the upper bound is built on) and
//    lsm_exercise.csv (per exercise date, first rule: probability, ITM fraction, regression R^2, critical swap rate of the 1-factor rule) and prints the headline
//    tables with the AB gap next to every low that has an upper bound.
#include "rvx/calib/cheyette_calibrator.hpp"
#include "rvx/calib/lgm_calibrator.hpp"
#include "rvx/calib/sabr_calibrator.hpp"
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/mc/cheyette_simulator.hpp"
#include "rvx/mc/lgm_simulator.hpp"
#include "rvx/mc/lsm.hpp"
#include "rvx/mc/lsm_upper.hpp"
#include "rvx/mc/path_generator.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rvx;

namespace {

struct Structure {
    const char* name;
    double end, lockout;
};
struct Strike {
    const char* label;
    double offset;
};

constexpr std::size_t kPaths = 1u << 15;
constexpr std::size_t kReplicates = 8;
constexpr std::size_t kLgmRules = 8; // independent rules of the rule-replicated LGM low price
constexpr double kStepsPerYear = 24.0;
constexpr double kLgmKappa = 0.03;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

double bp(double v) { return 1e4 * v; }

struct Row {
    std::string structure, side, strike_label, model;
    double strike{};
    double grid{kNaN};                  // LGM only
    // headline low price and its s.e.: LGM = mean over kLgmRules independent rules with the s.e. across rules (rule noise included); Cheyette = one rule with the
    // pricing-set s.e. (rule noise not included)
    double low{}, low_se{};
    double max_european{}, switch_premium{}, switch_premium_se{}; // consistent with `low` (LGM: low and max European averaged over the rules)
    std::size_t n_rules{1};
    double rule_sd{kNaN};               // LGM: s.d. of one rule's low
    mc::LsmResult first;                // the (first) rule: exercise diagnostics, in-sample value, base of the upper bound
    bool has_upper{false};
    mc::LsmUpperResult upper;           // built on `first`: upper = first.low + gap
    double b{kNaN};                     // Cheyette skew
};

void set_single(Row& r, const mc::LsmResult& res) {
    r.first = res;
    r.low = res.low;
    r.low_se = res.low_se;
    r.max_european = res.max_european;
    r.switch_premium = res.switch_premium;
    r.switch_premium_se = res.switch_premium_se;
}

void set_replicated(Row& r, const mc::LsmReplicatedResult& rep) {
    r.first = rep.rules.front();
    r.n_rules = rep.rules.size();
    r.rule_sd = rep.rule_sd;
    r.low = rep.low;
    r.low_se = rep.low_se;
    std::vector<double> euro, premium;
    for (const auto& x : rep.rules) {
        euro.push_back(x.max_european);
        premium.push_back(x.low - x.max_european);
    }
    r.max_european = mc::mean_and_se(euro, 1).mean;
    const mc::MeanSe p = mc::mean_and_se(premium, 1);
    r.switch_premium = p.mean;
    r.switch_premium_se = p.se;
}

template <class Sim, class SimOptions>
mc::LsmResult lsm_low(const Sim& simulate, const trade::BermudanSwaption& bm, SimOptions regression_options, mc::LsmBasis basis) {
    SimOptions pricing_options = regression_options;
    pricing_options.rqmc_replicates = kReplicates;
    const auto reg = simulate(bm.exercise_times, kPaths, 11u, regression_options);
    const auto prc = simulate(bm.exercise_times, kPaths, 22u, pricing_options);
    mc::LsmOptions o;
    o.basis = basis;
    o.pricing_replicates = kReplicates;
    return mc::lsm_price(bm, reg, prc, o);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string out_dir = argc > 1 ? argv[1] : RVX_RESULTS_DIR;
        std::filesystem::create_directories(out_dir);

        const auto pq = market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv");
        const auto curve = curve::bootstrap_par_curve(pq.tenors, pq.par_yields);
        const auto smiles = market::group_swaption_smiles(market::load_swaption_smiles_csv(RVX_MARKET_DIR "/sample_swaption_smiles.csv"));
        std::vector<vol::SabrCubeCell> cells;
        for (const auto& s : smiles) {
            calib::SmileQuotes q;
            q.expiry = s.expiry;
            q.tenor = s.tenor;
            q.forward = vol::swap_forward_annuity(curve, s.expiry, s.tenor).forward;
            for (std::size_t i = 0; i < s.strike_offset_bp.size(); ++i) {
                q.strikes.push_back(q.forward + 1e-4 * s.strike_offset_bp[i]);
                q.normal_vols.push_back(1e-4 * s.normal_vol_bp[i]);
            }
            const auto r = calib::calibrate_sabr(q, {});
            cells.push_back({s.expiry, s.tenor, r.params, q.forward, r.status});
        }
        const vol::SabrCube cube(curve, cells);

        const Structure structures[] = {{"10nc1", 10.0, 1.0}, {"10nc2", 10.0, 2.0}, {"10nc5", 10.0, 5.0}, {"20nc5", 20.0, 5.0}};
        const Strike strikes[] = {{"atm-100", -0.01}, {"atm", 0.0}, {"atm+100", 0.01}};
        const calib::CheyetteCalibOptions defaults;
        calib::CheyetteCalibOptions gauss;
        gauss.mode = calib::CheyetteCalibMode::FixedSkew;
        gauss.fixed_b = 0.0;

        std::FILE* f_b = std::fopen((out_dir + "/lsm_bermudans.csv").c_str(), "w");
        std::FILE* f_x = std::fopen((out_dir + "/lsm_exercise.csv").c_str(), "w");
        if (!f_b || !f_x) throw std::runtime_error("cannot write into " + out_dir);
        std::fprintf(f_b, "structure,side,strike_label,strike_pct,model,grid_bp,low_bp,low_se_bp,upper_bp,upper_se_bp,gap_bp,gap_se_bp,in_sample_bp,max_european_bp,"
                          "switch_premium_bp,switch_premium_se_bp,exercise_probability,expected_exercise_time,cheyette_b,n_rules,rule_sd_bp,low_first_rule_bp\n");
        std::fprintf(f_x, "structure,side,strike_label,model,exercise_time,exercise_probability,itm_fraction,regression_r2,n_itm_regression,critical_swap_rate_pct\n");

        std::printf("LSM: regression 2^15 + pricing 2^15 Sobol paths (pricing in %zu replicates for Cheyette), AB upper bound %zu outer x %zu inner paths\n", kReplicates,
                    mc::LsmUpperOptions{}.n_outer, mc::LsmUpperOptions{}.n_inner);
        std::printf("LGM low = mean of %zu independent rules (own 2^15 regression and 2^15 pricing paths each), s.e. = spread across rules / sqrt(%zu): includes the rule noise;\n"
                    "Cheyette low = one rule, s.e. of its pricing set only (rule noise not included: read it against the AB gap). Upper bound and gap: built on the first rule.\n",
                    kLgmRules, kLgmRules);
        std::printf("basis: LGM {1, S, S^2, S^3} (one state variable); Cheyette {1, S, S^2, S^3, r, S r} (two-factor: short rate r = -ln P(t, t + 0.25) / 0.25 and S r); "
                    "Cheyette Euler %.0f steps/year\n\n",
                    kStepsPerYear);

        std::vector<Row> rows;
        std::map<std::string, calib::CheyetteCalibrationResult> chey_cal, gauss_cal;
        const auto t_start = std::chrono::steady_clock::now();
        for (const Structure& st : structures) {
            const double atm = trade::leg_par_rate(curve, trade::FixedLeg{st.lockout, st.end, 1}).forward;
            {
                const auto atm_bm = trade::make_bermudan_nc(st.end, st.lockout, 1, atm, true);
                chey_cal.emplace(st.name, calib::calibrate_cheyette(curve, cube, atm_bm, defaults));
                gauss_cal.emplace(st.name, calib::calibrate_cheyette(curve, cube, atm_bm, gauss));
                const auto& cc = chey_cal.at(st.name);
                std::printf("%s Cheyette calibration: b = %+.3f, RMSE %.2f bp, %s%s (Gaussian b = 0: RMSE %.2f bp)\n", st.name, cc.b, cc.rmse_bp,
                            calib::to_string(cc.status), cc.at_bound ? " (AT BOUND)" : "", gauss_cal.at(st.name).rmse_bp);
            }
            for (const bool payer : {true, false}) {
                for (const Strike& sk : strikes) {
                    const auto bm = trade::make_bermudan_nc(st.end, st.lockout, 1, atm + sk.offset, payer);
                    auto base = [&](const char* model) {
                        Row r;
                        r.structure = st.name;
                        r.side = payer ? "payer" : "receiver";
                        r.strike_label = sk.label;
                        r.model = model;
                        r.strike = bm.strike;
                        return r;
                    };

                    // (a) LGM
                    {
                        Row r = base("lgm");
                        const auto cal = calib::calibrate_lgm(curve, cube, bm, kLgmKappa);
                        r.grid = model::lgm_bermudan_price(cal.model, bm).price;
                        mc::LsmReplicatedOptions ro;
                        ro.n_rules = kLgmRules;
                        ro.n_regression = kPaths;
                        ro.n_pricing = kPaths;
                        ro.seed = 11;
                        ro.lsm.basis = mc::LsmBasis::one_factor();
                        ro.lsm.pricing_replicates = kReplicates;
                        mc::LgmSimOptions pricing_sim;
                        pricing_sim.rqmc_replicates = kReplicates;
                        set_replicated(r, mc::lsm_price_rule_replicated(bm, mc::LgmGenerator(cal.model), mc::LgmGenerator(cal.model, pricing_sim), ro));
                        mc::LgmSimOptions po;
                        po.rng = mc::RngKind::Pseudo;
                        r.upper = mc::lsm_upper_bound(r.first, mc::LgmGenerator(cal.model, po), 33);
                        r.has_upper = true;
                        rows.push_back(std::move(r));
                    }
                    // (b) Cheyette, calibrated skew
                    {
                        Row r = base("cheyette");
                        const auto& cal = chey_cal.at(st.name);
                        r.b = cal.b;
                        mc::CheyetteSimOptions so;
                        so.steps_per_year = kStepsPerYear;
                        set_single(r, lsm_low(
                            [&](const std::vector<double>& d, std::size_t n, std::uint64_t seed, const mc::CheyetteSimOptions& o) {
                                return mc::simulate_cheyette(cal.model, d, n, seed, o);
                            },
                            bm, so, mc::LsmBasis::two_factor()));
                        mc::CheyetteSimOptions po = so;
                        po.rng = mc::RngKind::Pseudo;
                        r.upper = mc::lsm_upper_bound(r.first, mc::CheyetteGenerator(cal.model, po), 33);
                        r.has_upper = true;
                        rows.push_back(std::move(r));
                    }
                    // (c) Gaussian 2-factor
                    {
                        Row r = base("cheyette_b0");
                        const auto& cal = gauss_cal.at(st.name);
                        r.b = 0.0;
                        mc::CheyetteSimOptions so;
                        so.steps_per_year = kStepsPerYear;
                        set_single(r, lsm_low(
                            [&](const std::vector<double>& d, std::size_t n, std::uint64_t seed, const mc::CheyetteSimOptions& o) {
                                return mc::simulate_cheyette(cal.model, d, n, seed, o);
                            },
                            bm, so, mc::LsmBasis::two_factor()));
                        rows.push_back(std::move(r));
                    }
                }
            }
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        for (const Row& r : rows) {
            std::fprintf(f_b, "%s,%s,%s,%.6f,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%zu,%.4f,%.4f\n", r.structure.c_str(), r.side.c_str(),
                         r.strike_label.c_str(), 100.0 * r.strike, r.model.c_str(), bp(r.grid), bp(r.low), bp(r.low_se),
                         r.has_upper ? bp(r.upper.upper) : kNaN, r.has_upper ? bp(r.upper.upper_se) : kNaN, r.has_upper ? bp(r.upper.gap) : kNaN,
                         r.has_upper ? bp(r.upper.gap_se) : kNaN, bp(r.first.in_sample), bp(r.max_european), bp(r.switch_premium),
                         bp(r.switch_premium_se), r.first.exercise_probability, r.first.expected_exercise_time, r.b, r.n_rules, bp(r.rule_sd), bp(r.first.low));
            for (const auto& d : r.first.dates)
                std::fprintf(f_x, "%s,%s,%s,%s,%g,%.6f,%.6f,%.6f,%zu,%.6f\n", r.structure.c_str(), r.side.c_str(), r.strike_label.c_str(), r.model.c_str(), d.time,
                             d.exercise_probability, d.itm_fraction, d.regression_r2, d.n_itm_regression, 100.0 * d.critical_swap_rate);
        }
        std::fclose(f_b);
        std::fclose(f_x);

        // ---- headline tables ---------------------------------------------------------------------------------------------------------------------------
        std::printf("\n== (a) LGM (kappa %.2f, StrikeMatched): grid vs LSM low (mean of %zu rules; total s.e. incl. rule noise) vs Andersen-Broadie upper bound (bp of notional; s.e. in brackets) ==\n",
                    kLgmKappa, kLgmRules);
        std::printf("%-6s %-8s %-8s %9s %10s %16s %16s %10s %9s %9s %9s\n", "struct", "side", "strike", "strike_%", "grid", "LSM low (s.e.)", "upper (s.e.)", "low-grid", "gap_bp",
                    "gap_%", "1-rule sd");
        double worst_z = 0.0, worst_gap_pct = 0.0, worst_low_pct = 0.0, mean_rel = 0.0, worst_above_z = -1e300;
        for (const Row& r : rows) {
            if (r.model != "lgm") continue;
            const double z = (r.low - r.grid) / r.low_se;
            worst_z = std::max(worst_z, std::abs(z));
            worst_above_z = std::max(worst_above_z, z);
            mean_rel += (r.low / r.grid - 1.0) / 24.0; // 24 LGM trades
            worst_low_pct = std::max(worst_low_pct, std::abs(r.low / r.grid - 1.0));
            worst_gap_pct = std::max(worst_gap_pct, r.upper.gap / r.grid);
            std::printf("%-6s %-8s %-8s %9.4f %10.2f %8.2f (%5.2f) %8.2f (%5.2f) %+9.2f %9.2f %8.3f%% %9.2f\n", r.structure.c_str(), r.side.c_str(), r.strike_label.c_str(),
                        100.0 * r.strike, bp(r.grid), bp(r.low), bp(r.low_se), bp(r.upper.upper), bp(r.upper.upper_se), bp(r.low - r.grid), bp(r.upper.gap),
                        100.0 * r.upper.gap / r.grid, bp(r.rule_sd));
        }
        std::printf("LSM low vs grid: mean low / grid - 1 = %+.3f%% (the regression bias: a low price sits below the price), worst |low / grid - 1| %.3f%%, largest (low - grid) / s.e. above "
                    "the grid %+.2f, worst |low - grid| / s.e. %.2f; largest gap (upper - low of the first rule) %.3f%% of the grid price\n",
                    100.0 * mean_rel, 100.0 * worst_low_pct, worst_above_z, worst_z, 100.0 * worst_gap_pct);

        std::printf("\n== (b) Bermudan prices by model, bp of notional (LSM low; s.e. in brackets: LGM = grid, Cheyette s.e. = pricing set only), AB gap of the Cheyette rule ==\n");
        std::printf("%-6s %-8s %-8s %10s %16s %16s %12s %12s %9s %9s %9s\n", "struct", "side", "strike", "LGM grid", "Cheyette 2F", "Gaussian 2F", "Chey-LGM", "Chey-Gauss", "b",
                    "Chey gap", "gap_%");
        double max_abs_diff = 0.0, max_abs_pct = 0.0, max_skew_effect = 0.0, max_chey_gap_pct = 0.0;
        for (std::size_t i = 0; i + 2 < rows.size(); i += 3) {
            const Row& l = rows[i];
            const Row& c = rows[i + 1];
            const Row& g = rows[i + 2];
            const double d = c.low - l.grid;
            max_abs_diff = std::max(max_abs_diff, std::abs(bp(d)));
            max_abs_pct = std::max(max_abs_pct, std::abs(d / l.grid));
            max_skew_effect = std::max(max_skew_effect, std::abs(bp(c.low - g.low)));
            max_chey_gap_pct = std::max(max_chey_gap_pct, c.upper.gap / c.low);
            std::printf("%-6s %-8s %-8s %10.2f %8.2f (%5.2f) %8.2f (%5.2f) %+12.2f %+12.2f %9.2f %9.2f %8.3f%%\n", l.structure.c_str(), l.side.c_str(), l.strike_label.c_str(),
                        bp(l.grid), bp(c.low), bp(c.low_se), bp(g.low), bp(g.low_se), bp(d), bp(c.low - g.low), c.b, bp(c.upper.gap), 100.0 * c.upper.gap / c.low);
        }
        std::printf("Cheyette 2F vs LGM grid: largest |difference| %.2f bp (%.2f%% of the price); Cheyette skew vs Gaussian 2F: largest |difference| %.2f bp; largest Cheyette AB gap %.3f%% of the price\n",
                    max_abs_diff, 100.0 * max_abs_pct, max_skew_effect, 100.0 * max_chey_gap_pct);

        std::printf("\n== (c) switch premium and exercise diagnostics (LSM; LGM = mean of the rules, exercise columns = first rule; gap = AB gap, only where an upper bound is computed) ==\n");
        std::printf("%-6s %-8s %-8s %-12s %12s %12s %12s %9s %9s %9s\n", "struct", "side", "strike", "model", "low_bp", "max_euro_bp", "premium_bp", "gap_bp", "P(exerc.)", "E[t_ex]");
        for (const Row& r : rows) {
            if (r.strike_label != "atm") continue;
            if (r.has_upper)
                std::printf("%-6s %-8s %-8s %-12s %12.2f %12.2f %12.2f %9.2f %9.3f %9.2f\n", r.structure.c_str(), r.side.c_str(), r.strike_label.c_str(), r.model.c_str(), bp(r.low),
                            bp(r.max_european), bp(r.switch_premium), bp(r.upper.gap), r.first.exercise_probability, r.first.expected_exercise_time);
            else
                std::printf("%-6s %-8s %-8s %-12s %12.2f %12.2f %12.2f %9s %9.3f %9.2f\n", r.structure.c_str(), r.side.c_str(), r.strike_label.c_str(), r.model.c_str(), bp(r.low),
                            bp(r.max_european), bp(r.switch_premium), "-", r.first.exercise_probability, r.first.expected_exercise_time);
        }
        std::printf("\n10nc2 ATM payer, per exercise date (LGM rule vs Cheyette 2F rule):\n%8s | %9s %9s %8s %12s | %9s %9s %8s\n", "t_k", "P(ex) LGM", "ITM LGM", "R2", "crit S %",
                    "P(ex) Ch", "ITM Ch", "R2");
        const Row* lg = nullptr;
        const Row* ch = nullptr;
        for (const Row& r : rows)
            if (r.structure == "10nc2" && r.side == "payer" && r.strike_label == "atm") {
                if (r.model == "lgm") lg = &r;
                if (r.model == "cheyette") ch = &r;
            }
        if (lg && ch)
            for (std::size_t k = 0; k < lg->first.dates.size(); ++k) {
                const auto& a = lg->first.dates[k];
                const auto& c = ch->first.dates[k];
                std::printf("%8g | %9.3f %9.3f %8.3f %12.4f | %9.3f %9.3f %8.3f\n", a.time, a.exercise_probability, a.itm_fraction, a.regression_r2, 100.0 * a.critical_swap_rate,
                            c.exercise_probability, c.itm_fraction, c.regression_r2);
            }
        std::printf("\n%zu trades x 3 models in %.1f s; wrote %s/{lsm_bermudans,lsm_exercise}.csv\n", rows.size() / 3, elapsed, out_dir.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rvx_lsm_demo: %s\n", e.what());
        return 1;
    }
}
