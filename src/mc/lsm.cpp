#include "rvx/mc/lsm.hpp"

#include "rvx/math/compensated_sum.hpp"
#include "rvx/mc/path_generator.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace rvx::mc {

namespace {
constexpr double kDateTol = 1e-9; // an exercise time is matched to a path date within this
constexpr double kSameDateTol = 1e-12;
const double kNaN = std::numeric_limits<double>::quiet_NaN();
} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// basis and regression
// ---------------------------------------------------------------------------------------------------------------------------------------------------

std::size_t LsmBasis::size() const {
    return static_cast<std::size_t>(degree > 0 ? degree : 0) + 1u + (annuity ? 1u : 0u) + (short_rate ? 1u : 0u) + (cross_term ? 1u : 0u);
}

void LsmBasis::validate() const {
    if (degree < 1) throw std::invalid_argument("LsmBasis: degree must be >= 1.");
    if (cross_term && !short_rate) throw std::invalid_argument("LsmBasis: cross_term needs short_rate.");
    if (!std::isfinite(short_rate_tenor) || !(short_rate_tenor > 0.0)) throw std::invalid_argument("LsmBasis: short_rate_tenor must be finite and > 0.");
}

double LsmFit::eval(double S, double A, double r) const {
    if (!fitted) return 0.0;
    const double u = (S - mean[0]) / sd[0];
    double v = coef[0];
    double pw = 1.0;
    std::size_t c = 1;
    for (int d = 1; d <= basis.degree; ++d) {
        pw *= u;
        v += coef[c++] * pw;
    }
    if (basis.annuity) v += coef[c++] * (A - mean[1]) / sd[1];
    double rr = 0.0;
    if (basis.short_rate) {
        rr = (r - mean[2]) / sd[2];
        v += coef[c++] * rr;
    }
    if (basis.cross_term) v += coef[c++] * u * rr;
    return v;
}

LsmFit fit_continuation(const LsmBasis& basis, std::span<const double> S, std::span<const double> A, std::span<const double> r,
                        std::span<const double> y, std::size_t min_samples) {
    basis.validate();
    const std::size_t n = S.size();
    if (y.size() != n) throw std::invalid_argument("fit_continuation: y must have one entry per sample of S.");
    if (basis.annuity && A.size() != n) throw std::invalid_argument("fit_continuation: A must have one entry per sample (the basis uses the annuity).");
    if (basis.short_rate && r.size() != n) throw std::invalid_argument("fit_continuation: r must have one entry per sample (the basis uses the short rate).");

    LsmFit fit;
    fit.basis = basis;
    fit.n = n;
    fit.mean = {0.0, 0.0, 0.0};
    fit.sd = {1.0, 1.0, 1.0};
    if (n == 0 || n < min_samples) return fit;

    auto standardise = [n](std::span<const double> v, double& mean, double& sd) {
        math::CompensatedSum s;
        for (double x : v) s.add(x);
        mean = s.value() / static_cast<double>(n);
        math::CompensatedSum q;
        for (double x : v) q.add((x - mean) * (x - mean));
        sd = std::sqrt(q.value() / static_cast<double>(n));
        if (!(sd > 1e-300)) sd = 1.0;
    };
    standardise(S, fit.mean[0], fit.sd[0]);
    if (basis.annuity) standardise(A, fit.mean[1], fit.sd[1]);
    if (basis.short_rate) standardise(r, fit.mean[2], fit.sd[2]);

    const std::size_t m = basis.size();
    Eigen::MatrixXd X(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(m));
    for (std::size_t i = 0; i < n; ++i) {
        const double u = (S[i] - fit.mean[0]) / fit.sd[0];
        std::size_t c = 0;
        double pw = 1.0;
        X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c++)) = 1.0;
        for (int d = 1; d <= basis.degree; ++d) {
            pw *= u;
            X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c++)) = pw;
        }
        if (basis.annuity) X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c++)) = (A[i] - fit.mean[1]) / fit.sd[1];
        double rr = 0.0;
        if (basis.short_rate) {
            rr = (r[i] - fit.mean[2]) / fit.sd[2];
            X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c++)) = rr;
        }
        if (basis.cross_term) X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c++)) = u * rr;
    }
    const Eigen::Map<const Eigen::VectorXd> yv(y.data(), static_cast<Eigen::Index>(n));
    const Eigen::VectorXd beta = X.colPivHouseholderQr().solve(yv);
    fit.coef.assign(beta.data(), beta.data() + m);
    fit.fitted = true;

    const Eigen::VectorXd resid = yv - X * beta;
    math::CompensatedSum ssr, ys;
    for (Eigen::Index i = 0; i < resid.size(); ++i) ssr.add(resid[i] * resid[i]);
    for (double v : y) ys.add(v);
    const double ybar = ys.value() / static_cast<double>(n);
    math::CompensatedSum sst;
    for (double v : y) sst.add((v - ybar) * (v - ybar));
    fit.r2 = sst.value() > 0.0 ? 1.0 - ssr.value() / sst.value() : 1.0;
    return fit;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// rule
// ---------------------------------------------------------------------------------------------------------------------------------------------------

LsmRule::LsmRule(trade::BermudanSwaption bermudan, LsmBasis basis, std::vector<LsmFit> fits)
    : bermudan_(std::move(bermudan)), basis_(basis), fits_(std::move(fits)) {
    bermudan_.validate();
    basis_.validate();
    if (fits_.size() != bermudan_.n_exercises()) throw std::invalid_argument("LsmRule: fits must have one entry per exercise date.");
}

const LsmFit& LsmRule::fit(std::size_t k) const {
    if (k >= fits_.size()) throw std::invalid_argument("LsmRule::fit: exercise index out of range.");
    return fits_[k];
}

bool LsmRule::exercise(std::size_t k, double h, double S, double A, double r) const {
    if (!(h > 0.0)) return false;
    if (k + 1 == fits_.size()) return true;
    const LsmFit& f = fits_[k];
    return f.fitted && h > f.eval(S, A, r);
}

std::vector<std::size_t> LsmRule::date_indices(const RatePaths& paths, std::size_t first) const {
    const auto& dates = paths.dates();
    const std::size_t K = bermudan_.n_exercises();
    std::vector<std::size_t> idx(K, 0);
    for (std::size_t k = first; k < K; ++k) {
        const double t = bermudan_.exercise_times[k];
        const auto it = std::lower_bound(dates.begin(), dates.end(), t - kDateTol);
        if (it == dates.end() || std::abs(*it - t) > kDateTol)
            throw std::invalid_argument("exercise_times[" + std::to_string(k) + "] = " + std::to_string(t) + " is not among the path dates.");
        idx[k] = static_cast<std::size_t>(it - dates.begin());
    }
    return idx;
}

LsmFeatures LsmRule::features(const RatePaths& paths, std::size_t k, std::size_t date_index) const {
    if (k >= bermudan_.n_exercises()) throw std::invalid_argument("LsmRule::features: exercise index out of range.");
    const trade::FixedLeg leg = bermudan_.leg(k);
    const std::vector<double> pay = leg.fixed_leg_dates();
    const std::vector<double> tau = leg.fixed_leg_accruals();
    const std::size_t np = paths.n_paths();
    const std::size_t nm = pay.size();
    const bool need_r = basis_.short_rate;
    std::vector<double> mats = pay;
    if (need_r) mats.push_back(paths.dates()[date_index] + basis_.short_rate_tenor);
    std::vector<double> p(mats.size() * np);
    paths.zcb(date_index, mats, p);

    LsmFeatures f;
    f.S.resize(np);
    f.A.resize(np);
    f.h.resize(np);
    if (need_r) f.r.resize(np);
    const double sign = bermudan_.payer ? 1.0 : -1.0;
    const double K = bermudan_.strike, notional = bermudan_.notional;
    const double* pn = p.data() + (nm - 1) * np;
    for (std::size_t i = 0; i < np; ++i) {
        double a = 0.0;
        for (std::size_t j = 0; j < nm; ++j) a += tau[j] * p[j * np + i];
        f.A[i] = a;
        f.S[i] = (1.0 - pn[i]) / a;
        f.h[i] = notional * sign * (1.0 - pn[i] - K * a); // P(t_k, t_k) = 1
        if (need_r) f.r[i] = -std::log(p[nm * np + i]) / basis_.short_rate_tenor;
    }
    return f;
}

std::vector<double> LsmRule::cash_flows(const RatePaths& paths, std::size_t first) const {
    const std::size_t K = bermudan_.n_exercises();
    if (first >= K) throw std::invalid_argument("LsmRule::cash_flows: first exercise index out of range.");
    const std::vector<std::size_t> idx = date_indices(paths, first);
    const std::size_t np = paths.n_paths();
    std::vector<double> cf(np, 0.0);
    std::vector<char> done(np, 0);
    std::size_t n_done = 0;
    for (std::size_t k = first; k < K && n_done < np; ++k) {
        const LsmFeatures f = features(paths, k, idx[k]);
        const auto inv = paths.inv_numeraire(idx[k]);
        for (std::size_t i = 0; i < np; ++i) {
            if (done[i]) continue;
            if (exercise(k, f.h[i], f.S[i], f.A[i], f.r.empty() ? 0.0 : f.r[i])) {
                cf[i] = inv[i] * f.h[i];
                done[i] = 1;
                ++n_done;
            }
        }
    }
    return cf;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// statistics
// ---------------------------------------------------------------------------------------------------------------------------------------------------

MeanSe mean_and_se(std::span<const double> v, std::size_t replicates) {
    const std::size_t n = v.size();
    if (n == 0) throw std::invalid_argument("mean_and_se: v must not be empty.");
    if (replicates == 0) throw std::invalid_argument("mean_and_se: replicates must be >= 1.");
    if (replicates > 1 && n % replicates != 0) throw std::invalid_argument("mean_and_se: replicates must divide the number of values.");
    math::CompensatedSum s;
    for (double x : v) s.add(x);
    MeanSe out;
    out.mean = s.value() / static_cast<double>(n);
    if (replicates <= 1) {
        if (n < 2) return out;
        math::CompensatedSum q;
        for (double x : v) q.add((x - out.mean) * (x - out.mean));
        out.se = std::sqrt(q.value() / static_cast<double>(n - 1) / static_cast<double>(n));
    } else {
        const std::size_t g = n / replicates;
        std::vector<double> gm(replicates);
        for (std::size_t r = 0; r < replicates; ++r) {
            math::CompensatedSum gs;
            for (std::size_t i = 0; i < g; ++i) gs.add(v[r * g + i]);
            gm[r] = gs.value() / static_cast<double>(g);
        }
        math::CompensatedSum q;
        for (double x : gm) q.add((x - out.mean) * (x - out.mean));
        out.se = std::sqrt(q.value() / static_cast<double>(replicates - 1) / static_cast<double>(replicates));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// engine
// ---------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

// Root in S of ex(S) - cont(S) inside [lo, hi] (200 cells, then bisection): payer = the lowest upcrossing, receiver = the highest downcrossing.
double critical_rate(const LsmFit& cont, const LsmFit& ex, bool payer, double lo, double hi) {
    if (!cont.fitted || !ex.fitted || !(hi > lo)) return kNaN;
    constexpr int kCells = 200;
    auto d = [&](double s) { return ex.eval(s) - cont.eval(s); };
    double best = kNaN;
    double s0 = lo, d0 = d(lo);
    for (int i = 1; i <= kCells; ++i) {
        const double s1 = lo + (hi - lo) * static_cast<double>(i) / kCells;
        const double d1 = d(s1);
        const bool cross = payer ? (d0 < 0.0 && d1 >= 0.0) : (d0 >= 0.0 && d1 < 0.0);
        if (cross) {
            double a = s0, b = s1, da = d0;
            for (int it = 0; it < 80; ++it) {
                const double mid = 0.5 * (a + b);
                const double dm = d(mid);
                if ((dm < 0.0) == (da < 0.0)) {
                    a = mid;
                    da = dm;
                } else {
                    b = mid;
                }
            }
            best = 0.5 * (a + b);
            if (payer) return best;
        }
        s0 = s1;
        d0 = d1;
    }
    return best;
}

} // namespace

LsmResult lsm_price(const trade::BermudanSwaption& bermudan, const RatePaths& regression, const RatePaths& pricing, const LsmOptions& options) {
    bermudan.validate();
    options.basis.validate();
    if (options.min_itm_per_basis == 0) throw std::invalid_argument("LsmOptions: min_itm_per_basis must be >= 1.");
    if (options.regression_replicates == 0 || regression.n_paths() % options.regression_replicates != 0)
        throw std::invalid_argument("LsmOptions: regression_replicates must be >= 1 and divide the number of regression paths.");
    if (options.pricing_replicates == 0 || pricing.n_paths() % options.pricing_replicates != 0)
        throw std::invalid_argument("LsmOptions: pricing_replicates must be >= 1 and divide the number of pricing paths.");
    const auto& dr = regression.dates();
    const auto& dp = pricing.dates();
    bool same = dr.size() == dp.size();
    for (std::size_t i = 0; same && i < dr.size(); ++i) same = std::abs(dr[i] - dp[i]) <= kSameDateTol;
    if (!same) throw std::invalid_argument("pricing paths must have the same dates as the regression paths.");

    const std::size_t K = bermudan.n_exercises();
    const LsmBasis& basis = options.basis;
    const std::size_t min_samples = options.min_itm_per_basis * basis.size();
    const LsmRule probe(bermudan, basis, std::vector<LsmFit>(K));
    const std::vector<std::size_t> idx_r = probe.date_indices(regression);
    const std::vector<std::size_t> idx_p = probe.date_indices(pricing);

    LsmResult res;
    res.dates.resize(K);
    for (std::size_t k = 0; k < K; ++k) res.dates[k].time = bermudan.exercise_times[k];

    // --- backward induction on the regression set ------------------------------------------------------------------------------------------------
    std::vector<LsmFit> fits(K);
    {
        const std::size_t N = regression.n_paths();
        std::vector<double> cf(N, 0.0); // deflated (by regression inv_numeraire) cash flow of the current strategy from the later dates
        std::vector<std::size_t> itm;
        std::vector<double> sS, sA, sR, sY, sH;
        for (std::size_t kk = K; kk-- > 0;) {
            const LsmFeatures f = probe.features(regression, kk, idx_r[kk]);
            const auto inv = regression.inv_numeraire(idx_r[kk]);
            itm.clear();
            for (std::size_t i = 0; i < N; ++i)
                if (f.h[i] > 0.0) itm.push_back(i);
            res.dates[kk].n_itm_regression = itm.size();
            if (kk + 1 == K) {
                for (std::size_t i : itm) cf[i] = inv[i] * f.h[i];
                if (basis.one_dimensional()) res.dates[kk].critical_swap_rate = bermudan.strike; // the last date exercises whenever in the money
                continue;
            }
            sS.clear();
            sA.clear();
            sR.clear();
            sY.clear();
            sH.clear();
            for (std::size_t i : itm) {
                sS.push_back(f.S[i]);
                if (basis.annuity) sA.push_back(f.A[i]);
                if (basis.short_rate) sR.push_back(f.r[i]);
                sY.push_back(cf[i] / inv[i]); // value at t_k of the later cash flows of the current strategy
                sH.push_back(f.h[i]);
            }
            LsmFit fit = fit_continuation(basis, sS, sA, sR, sY, min_samples);
            if (fit.fitted) {
                for (std::size_t j = 0; j < itm.size(); ++j) {
                    const std::size_t i = itm[j];
                    const double cont = fit.eval(sS[j], basis.annuity ? sA[j] : 0.0, basis.short_rate ? sR[j] : 0.0);
                    if (sH[j] > cont) cf[i] = inv[i] * sH[j];
                }
                res.dates[kk].regression_fitted = true;
                res.dates[kk].regression_r2 = fit.r2;
                if (basis.one_dimensional()) {
                    const LsmFit ex = fit_continuation(basis, sS, sA, sR, sH, min_samples);
                    const auto [lo, hi] = std::minmax_element(sS.begin(), sS.end());
                    res.dates[kk].critical_swap_rate = critical_rate(fit, ex, bermudan.payer, *lo, *hi);
                }
            }
            fits[kk] = std::move(fit);
        }
        const MeanSe in = mean_and_se(cf, options.regression_replicates);
        res.in_sample = in.mean;
        res.in_sample_se = in.se;
    }
    res.rule = LsmRule(bermudan, basis, std::move(fits));

    // --- frozen rule on the pricing set ------------------------------------------------------------------------------------------------------------
    {
        const std::size_t N = pricing.n_paths();
        std::vector<double> cf(N, 0.0);
        std::vector<char> done(N, 0);
        std::vector<std::vector<double>> euro(K, std::vector<double>(N, 0.0));
        std::vector<std::size_t> n_itm(K, 0), n_ex(K, 0);
        for (std::size_t k = 0; k < K; ++k) {
            const LsmFeatures f = res.rule.features(pricing, k, idx_p[k]);
            const auto inv = pricing.inv_numeraire(idx_p[k]);
            for (std::size_t i = 0; i < N; ++i) {
                const double h = f.h[i];
                if (h > 0.0) {
                    ++n_itm[k];
                    euro[k][i] = inv[i] * h;
                }
                if (!done[i] && res.rule.exercise(k, h, f.S[i], f.A[i], f.r.empty() ? 0.0 : f.r[i])) {
                    done[i] = 1;
                    cf[i] = inv[i] * h;
                    ++n_ex[k];
                }
            }
        }
        const MeanSe low = mean_and_se(cf, options.pricing_replicates);
        res.low = low.mean;
        res.low_se = low.se;
        res.european.resize(K);
        res.european_se.resize(K);
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < K; ++k) {
            const MeanSe e = mean_and_se(euro[k], options.pricing_replicates);
            res.european[k] = e.mean;
            res.european_se[k] = e.se;
            if (e.mean > best) {
                best = e.mean;
                res.argmax_european = k;
            }
            res.dates[k].itm_fraction = static_cast<double>(n_itm[k]) / static_cast<double>(N);
            res.dates[k].exercise_probability = static_cast<double>(n_ex[k]) / static_cast<double>(N);
        }
        res.max_european = res.european[res.argmax_european];
        res.max_european_se = res.european_se[res.argmax_european];
        std::vector<double> diff(N);
        for (std::size_t i = 0; i < N; ++i) diff[i] = cf[i] - euro[res.argmax_european][i];
        const MeanSe sp = mean_and_se(diff, options.pricing_replicates);
        res.switch_premium = res.low - res.max_european;
        res.switch_premium_se = sp.se;
        std::size_t total = 0;
        double tsum = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            total += n_ex[k];
            tsum += bermudan.exercise_times[k] * static_cast<double>(n_ex[k]);
        }
        res.exercise_probability = static_cast<double>(total) / static_cast<double>(N);
        res.expected_exercise_time = total > 0 ? tsum / static_cast<double>(total) : kNaN;
    }
    return res;
}

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Seed of the path set `role` (0 regression, 1 pricing) of rule r: a pure function of (seed, r, role).
std::uint64_t rule_seed(std::uint64_t seed, std::size_t r, int role) {
    std::uint64_t s = splitmix64(seed ^ 0x52554C4552455050ull); // "RULEREPP"
    return splitmix64(s ^ (2u * static_cast<std::uint64_t>(r) + static_cast<std::uint64_t>(role) + 1u));
}

} // namespace

LsmReplicatedResult lsm_price_rule_replicated(const trade::BermudanSwaption& bermudan, const PathGenerator& generator, const LsmReplicatedOptions& options) {
    return lsm_price_rule_replicated(bermudan, generator, generator, options);
}

LsmReplicatedResult lsm_price_rule_replicated(const trade::BermudanSwaption& bermudan, const PathGenerator& regression_generator,
                                              const PathGenerator& pricing_generator, const LsmReplicatedOptions& options) {
    bermudan.validate();
    if (options.n_rules < 2) throw std::invalid_argument("LsmReplicatedOptions: n_rules must be >= 2 (the s.e. is a spread over rules).");
    if (options.n_regression == 0) throw std::invalid_argument("LsmReplicatedOptions: n_regression must be >= 1.");
    if (options.n_pricing == 0) throw std::invalid_argument("LsmReplicatedOptions: n_pricing must be >= 1.");

    LsmReplicatedResult out;
    out.lows.reserve(options.n_rules);
    out.rules.reserve(options.n_rules);
    for (std::size_t r = 0; r < options.n_rules; ++r) {
        const std::unique_ptr<RatePaths> reg = regression_generator.simulate(bermudan.exercise_times, options.n_regression, rule_seed(options.seed, r, 0));
        const std::unique_ptr<RatePaths> prc = pricing_generator.simulate(bermudan.exercise_times, options.n_pricing, rule_seed(options.seed, r, 1));
        out.rules.push_back(lsm_price(bermudan, *reg, *prc, options.lsm));
        out.lows.push_back(out.rules.back().low);
    }
    const MeanSe m = mean_and_se(out.lows, 1); // sample s.d. of the rule lows / sqrt(n_rules)
    out.low = m.mean;
    out.low_se = m.se;
    out.rule_sd = m.se * std::sqrt(static_cast<double>(options.n_rules));
    return out;
}

} // namespace rvx::mc
