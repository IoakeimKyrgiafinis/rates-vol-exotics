#pragma once
#include "rvx/mc/path_model.hpp"
#include "rvx/trade/swaption.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace rvx::mc {

class PathGenerator; // path_generator.hpp

// Longstaff-Schwartz engine for physically settled Bermudan swaptions on any RatePaths (model-agnostic: LGM, Cheyette, ...).
//
// Values are tracked in "value at t_k" units: the continuation value at an exercise date is E_k[sum_j N(t_k) / N(t_j) cf_j] over the later cash flows of
// the strategy, so the exercise rule compares the exercise value with the continuation value without reference to any numeraire normalisation (this is
// also what makes the rule usable on branched sub-paths, whose inv_numeraire is relative to the branch point). The regression target is the realised
// deflated future cash flow divided by inv_numeraire(k), i.e. the value at t_k of the cash flows of the current strategy, which is a function of the
// Markov state only (regressing the time-0 deflated cash flow would add the path-dependent noise of N(t_k)).

// Regression basis at one exercise date. With S the co-terminal swap rate, A the annuity and r the short rate proxy, all standardised over the
// in-the-money paths of the regression set ((v - mean) / sd, divisor n):
//   1, u, u^2, ..., u^degree   (u = standardised S),   [a = standardised A],   [rr = standardised r],   [u rr].
struct LsmBasis {
    int degree{3};                // >= 1
    bool annuity{false};          // add the standardised annuity A_k = sum tau_i P(t_k, T_i)
    bool short_rate{false};       // add the standardised short rate r_k = -ln P(t_k, t_k + short_rate_tenor) / short_rate_tenor
    bool cross_term{false};       // add the product u * rr (needs short_rate)
    double short_rate_tenor{0.25};

    [[nodiscard]] static LsmBasis one_factor() { return {}; }                                  // 1-factor paths: polynomial in S only
    [[nodiscard]] static LsmBasis two_factor() { return {3, false, true, true, 0.25}; }       // 2-factor paths: + short rate and S * r
    [[nodiscard]] std::size_t size() const; // number of basis functions including the constant
    [[nodiscard]] bool one_dimensional() const noexcept { return !annuity && !short_rate; }
    // Throws std::invalid_argument naming the input: degree < 1, cross_term without short_rate, short_rate_tenor not finite or <= 0.
    void validate() const;
};

// A fitted continuation value: coefficients on the standardised basis plus the standardisation of S, A and r (mean / sd over the fitted sample,
// divisor n; a zero sd is replaced by 1). `fitted` is false when the sample was too small (no regression; the rule then never exercises at that date).
struct LsmFit {
    LsmBasis basis;
    bool fitted{false};
    std::size_t n{};                    // sample size used
    std::array<double, 3> mean{}, sd{}; // standardisation of (S, A, r)
    std::vector<double> coef;           // order: 1, u, ..., u^degree, [a], [rr], [u rr]
    double r2{};                        // 1 - SSR / SST on the fitted sample (1 when SST == 0)

    // Value of the fitted function at (S, A, r) (A / r are ignored when the basis does not use them). 0 when !fitted.
    [[nodiscard]] double eval(double S, double A = 0.0, double r = 0.0) const;
};

// Least-squares fit of y on the basis (Eigen::ColPivHouseholderQR on the standardised design matrix). S, A, r, y have one entry per sample; A (r) may
// be empty when the basis does not use it. If fewer than `min_samples` samples are given, nothing is fitted (fitted == false, n recorded). Throws
// std::invalid_argument naming the input for an invalid basis or mismatched / empty-but-required spans.
[[nodiscard]] LsmFit fit_continuation(const LsmBasis& basis, std::span<const double> S, std::span<const double> A, std::span<const double> r,
                                      std::span<const double> y, std::size_t min_samples);

// Exercise-date features of every path of a RatePaths set at exercise k: swap rate S, annuity A, short rate r (empty unless the basis needs it) and the
// exercise value h in units of the paths' value at t_k (notional included; negative = out of the money), from the bonds P(t_k, T_i) of the swap entered.
struct LsmFeatures {
    std::vector<double> S, A, r, h;
};

// The frozen exercise rule: per exercise date a fitted continuation (or none). The rule exercises at date k when h > 0 and, except at the last date
// (exercise whenever in the money), the fit exists and h > fitted continuation.
class LsmRule {
public:
    LsmRule() = default;
    LsmRule(trade::BermudanSwaption bermudan, LsmBasis basis, std::vector<LsmFit> fits);

    [[nodiscard]] const trade::BermudanSwaption& bermudan() const noexcept { return bermudan_; }
    [[nodiscard]] const LsmBasis& basis() const noexcept { return basis_; }
    [[nodiscard]] std::size_t n_exercises() const noexcept { return fits_.size(); }
    [[nodiscard]] const LsmFit& fit(std::size_t k) const;

    [[nodiscard]] bool exercise(std::size_t k, double h, double S, double A, double r) const;

    // Index of every exercise time in paths.dates() (within 1e-9). Throws std::invalid_argument if one is missing; only the exercises with index >=
    // `first` are required (earlier ones get index 0 and are never used).
    [[nodiscard]] std::vector<std::size_t> date_indices(const RatePaths& paths, std::size_t first = 0) const;
    // Features at exercise k, whose date index in `paths` is `date_index`.
    [[nodiscard]] LsmFeatures features(const RatePaths& paths, std::size_t k, std::size_t date_index) const;
    // Deflated (by the paths' own inv_numeraire) cash flow of following the rule from exercise `first` on every path: inv_numeraire(j) h_j at the first
    // exercise j >= first where the rule exercises, 0 if never. paths.dates() must contain the exercise times first..K-1.
    [[nodiscard]] std::vector<double> cash_flows(const RatePaths& paths, std::size_t first = 0) const;

private:
    trade::BermudanSwaption bermudan_;
    LsmBasis basis_;
    std::vector<LsmFit> fits_;
};

struct LsmOptions {
    LsmBasis basis{};                    // one_factor() by default; use two_factor() for 2-factor (Cheyette) paths
    std::size_t min_itm_per_basis{4};    // fewer than this x basis.size() in-the-money paths at a date: no regression, no exercise at that date
    std::size_t regression_replicates{1}; // groups of the regression set for the in-sample s.e. (= the simulator's rqmc_replicates; 1: sample s.d.)
    std::size_t pricing_replicates{1};    // groups of the pricing set for the s.e. of the low price and the Europeans (1: sample s.d.)
};

struct LsmDateDiagnostics {
    double time{};
    std::size_t n_itm_regression{};     // in-the-money paths of the regression set at this date
    bool regression_fitted{false};      // false at the last date (no regression needed) and when there were too few ITM paths
    double regression_r2{std::numeric_limits<double>::quiet_NaN()};
    double itm_fraction{};              // pricing set: fraction of paths with exercise value > 0 at this date
    double exercise_probability{};      // pricing set: fraction of paths whose first exercise by the rule is at this date
    // 1-D bases only: the swap rate at which exercise becomes optimal (root in S of fitted exercise value - fitted continuation inside the observed
    // in-the-money range; payer: the lowest S above which exercising pays, receiver: the highest S below which it does); NaN if there is none. At the
    // last date it is the strike (exercise whenever in the money).
    double critical_swap_rate{std::numeric_limits<double>::quiet_NaN()};
};

struct LsmResult {
    // Low-biased price: the frozen rule applied to the independent pricing set (notional included), with its standard error.
    // `low_se` is the Monte Carlo error of the pricing-set mean GIVEN the frozen rule. It does NOT include the noise of the rule itself, i.e. of the
    // regression draw: another regression set gives another rule whose value V(rule) <= V* differs from this one's, and that spread is invisible to
    // `low_se` however many pricing paths are used. It is usually small but has a heavy lower tail: measured on the 20nc5 LGM receiver at ATM - 100 bp
    // (kappa 0.03, 2^15 regression paths, one fixed 2^17 pricing set, 200 regression seeds), the median low is 0.04 % below the grid price, yet 4 % of the
    // Sobol seeds (7 % of the pseudo-random ones) are 0.25 - 1.9 % low, with a reported low_se of 0.07 %. The cause is a single far-tail regression path
    // whose realised later cash flow is 3 - 5 times the fitted continuation (the LGM numeraire ratio is lognormal), which tilts the cubic and shifts the
    // exercise boundary by 8 - 34 bp over the first eleven dates (against a 2^20-path regression); dropping the largest-residual path at each date restores the price. With 2^17 regression paths
    // none of 120 Sobol seeds is worse than -0.29 %. Two honest ways to see the rule noise: the Andersen-Broadie gap (lsm_upper.hpp), which bounds the
    // suboptimality V* - V(rule) of THIS rule (upper - low), and lsm_price_rule_replicated below, which repeats the regression on independent sets and
    // reports a total s.e.
    double low{}, low_se{};
    // The rule on the regression set itself (in-sample, typically high-biased relative to `low`): a diagnostic.
    double in_sample{}, in_sample_se{};
    std::vector<double> european, european_se; // co-terminal European values on the pricing paths (notional included)
    double max_european{}, max_european_se{};
    std::size_t argmax_european{};
    double switch_premium{}, switch_premium_se{}; // low - max_european; s.e. from the paired per-path difference
    double exercise_probability{};                // pricing set: fraction of paths that ever exercise
    double expected_exercise_time{};              // pricing set: mean exercise time of the paths that exercise (NaN if none)
    std::vector<LsmDateDiagnostics> dates;
    LsmRule rule;                                 // the frozen rule (input of the upper bound)
};

// Prices the Bermudan on the two path sets: backward induction on `regression`, frozen rule applied to `pricing`. Both sets must have the same dates
// (within 1e-12) and contain every exercise time; other dates are ignored. Throws std::invalid_argument naming the input: invalid swaption or basis,
// an exercise time missing from the path dates, mismatched path sets, replicates not dividing the number of paths.
[[nodiscard]] LsmResult lsm_price(const trade::BermudanSwaption& bermudan, const RatePaths& regression, const RatePaths& pricing,
                                  const LsmOptions& options = {});

// Rule-replicated low price: the whole LSM (regression + pricing) repeated `n_rules` times on independent path sets, for a standard error that includes the
// noise of the exercise rule. Rule r draws its regression set from generator.simulate(exercise_times, n_regression, seed_{2r}) and prices it on its OWN
// pricing set generator.simulate(exercise_times, n_pricing, seed_{2r+1}) (the seeds are a pure function of (seed, r, role), so nothing depends on the
// thread count). Independent pricing sets, not one shared set, because then the n_rules lows are i.i.d. draws of (rule noise + pricing noise) and the plain
// sample s.d. is a valid, assumption-free measure of both; on a shared pricing set the lows would share the pricing error, so their spread would understate
// it and the two contributions would have to be separated and re-added. The price is n_rules pricing runs instead of one (about as costly as the regressions).
// The simulation dates are the exercise times of the Bermudan. `options.lsm` is passed to every lsm_price call (its pricing_replicates must match the pricing
// generator's rqmc_replicates, or be 1 for i.i.d. paths, for the per-rule `low_se` in `rules` to be a valid pricing-only s.e.; the total s.e. below does
// not use it).
struct LsmReplicatedOptions {
    std::size_t n_rules{8};            // >= 2 (the s.e. is a sample s.d. over rules: with few rules it is itself noisy, and one outlier rule dominates it)
    std::size_t n_regression{1u << 15};
    std::size_t n_pricing{1u << 15};
    std::uint64_t seed{1};
    LsmOptions lsm{};
};

struct LsmReplicatedResult {
    // Mean of the n_rules low prices (an estimate of the expected low price of a rule fitted on n_regression paths; notional included) and its standard
    // error sample s.d. / sqrt(n_rules), which covers the rule noise and the pricing noise together. The estimator is lower-biased like any single low.
    double low{}, low_se{};
    double rule_sd{};                  // sample s.d. of the single-rule lows (= low_se * sqrt(n_rules)): the spread of ONE rule's price
    std::vector<double> lows;          // the low price of every rule
    std::vector<LsmResult> rules;      // the individual results (rules[r].rule is the rule r; the upper bound is built on one of them, e.g. rules[0])
};

// The regression and the pricing sets come from `regression_generator` and `pricing_generator` (one generator for both in the second overload). Two generators
// let the pricing sets be Sobol with `rqmc_replicates` shifted groups (so that each rule's own low_se, and an upper bound built on a rule, have a proper
// s.e.) while the regression sets stay one Sobol stream, as in a single lsm_price call; options.lsm.pricing_replicates must then equal that number.
// Throws std::invalid_argument naming the input: n_rules < 2, n_regression or n_pricing == 0, plus everything lsm_price throws.
[[nodiscard]] LsmReplicatedResult lsm_price_rule_replicated(const trade::BermudanSwaption& bermudan, const PathGenerator& regression_generator,
                                                            const PathGenerator& pricing_generator, const LsmReplicatedOptions& options = {});
[[nodiscard]] LsmReplicatedResult lsm_price_rule_replicated(const trade::BermudanSwaption& bermudan, const PathGenerator& generator,
                                                            const LsmReplicatedOptions& options = {});

// Mean and standard error of v: sample s.d. / sqrt(n) for replicates <= 1, otherwise s.d. of the `replicates` contiguous group means / sqrt(replicates).
struct MeanSe {
    double mean{}, se{};
};
[[nodiscard]] MeanSe mean_and_se(std::span<const double> v, std::size_t replicates);

} // namespace rvx::mc
