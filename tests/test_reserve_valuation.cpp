// Phase 6: valuation under the model set, normalisation (acceptance 1 and 4), the vega-normalised score (acceptance 5), determinism across thread counts (acceptance 8) and the
// undefined-reserve rule (acceptance 9). The Monte Carlo variants use tiny path counts here (a few ms each): the study-size runs belong in the demo.
#include "rvx/model/bachelier.hpp"
#include "rvx/model/lgm_bermudan.hpp"
#include "rvx/model/lgm_swaption.hpp"
#include "rvx/reserve/divergence.hpp"
#include "rvx/reserve/limits.hpp"
#include "rvx/reserve/model_set.hpp"
#include "rvx/reserve/reserve.hpp"
#include "rvx/reserve/sensitivity.hpp"

#include "risk_test_support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

using namespace rvx;
using namespace rvx::reserve;
using namespace rvx::test;

namespace {

constexpr double kN = 1e8;

// Small model set: LGM band (5 points) + Atm + the reference grid, Cheyette default (rho -0.6, kappa2 0.6) and a second one, FixedSkew; tiny Monte Carlo.
ModelSetOptions small_options() {
    ModelSetOptions o;
    o.cheyette_rho = {-0.6, -0.3};
    o.cheyette_kappa2 = {0.6};
    o.mc.n_rules = 2;
    o.mc.n_regression = 1u << 10; // test-size Monte Carlo: ~35 ms per variant single-thread (the Euler step costs ~125 ns / path)
    o.mc.n_pricing = 1u << 10;
    o.mc.steps_per_year = 8.0;
    o.mc.ab_outer = 40;
    o.mc.ab_inner = 30;
    o.mc.max_ab_gap = 0.5; // 2^10-path rules are noisy (the Andersen-Broadie gap is ~2% here): keep the default variant admissible, the gap rule has its own test
    return o;
}

const risk::MarketState& state() { return fixture_state(); }

// The secondary-fit rule (default delta 0.5 bp) rejects the Cheyette variants that do not fit the cube's secondary set; the tests of the Monte Carlo variants themselves (priced,
// AB bound, normalisation, determinism) use a tolerance that admits every clean variant (the rule has its own tests below).
ValuationOptions admit_all() {
    ValuationOptions vo;
    vo.kappa.delta_bp = 100.0;
    return vo;
}

// 8nc3 payer struck at ATM + 100 bp (5 exercises), valued once and shared by several tests.
trade::BermudanSwaption shared_bermudan() { return bermudan_nc(state().curve(), 8.0, 3.0, 0.01, true, kN); }

const TradeValuation& shared_valuation() {
    static const TradeValuation tv = [] {
        const ModelSet models(small_options());
        TradeValuation v = value_trade({"8nc3", risk::Trade(shared_bermudan()), 1.0}, state(), models, admit_all());
        attach_divergence(v, desk_parallel_vega(state(), v, models));
        return v;
    }();
    return tv;
}

double independent_floor(const trade::BermudanSwaption& b) {
    double floor = -1e300;
    for (std::size_t k = 0; k < b.n_exercises(); ++k) {
        const auto e = b.coterminal(k);
        const auto lp = trade::leg_par_rate(state().curve(), e.leg);
        const double vol = state().cube().normal_vol(e.expiry, e.leg.end - e.expiry, e.strike);
        floor = std::max(floor, e.notional * model::bachelier_price(lp.forward, e.strike, e.expiry, vol, lp.annuity, e.payer));
    }
    return floor;
}

} // namespace

TEST(ReserveValuation, SingleExerciseNormalisedValueIsTheSabrEuropeanForEveryVariant) {
    // acceptance 1: no switch option, nothing for the models to disagree about once each one's European error is swapped for the cube's. Struck at ATM + 100 bp so that the
    // Atm-calibrated LGM and the Cheyette price the European differently from the cube (raw divergence != 0).
    const ModelSet models(small_options());
    auto b = bermudan_nc(state().curve(), 15.0, 14.0, 0.01, true, kN);
    ASSERT_EQ(b.n_exercises(), 1u);
    trade::EuropeanSwaption e = b.coterminal(0);
    for (const risk::Trade& t : {risk::Trade(b), risk::Trade(e)}) {
        const TradeValuation tv = value_trade({"single", t, 1.0}, state(), models);
        EXPECT_FALSE(tv.has_kappa_fit);
        EXPECT_NEAR(tv.sabr_floor, independent_floor(b), 1e-9 * tv.sabr_floor);
        bool saw_raw_difference = false;
        for (const auto& v : tv.variants) {
            ASSERT_TRUE(v.admissible) << v.name << ": " << v.reason;
            ASSERT_TRUE(v.priced) << v.name;
            // LGM grid: the closed-form European and the grid price agree to the grid accuracy, 1e-9 .. 6e-7 relative by the Phase 2 review (1.3e-8 measured here at
            // kappa 0.1, 14y); the Monte Carlo premium is paired per path, so 0 to rounding
            EXPECT_NEAR(v.normalised, tv.sabr_floor, 1e-6 * tv.sabr_floor) << v.name;
            EXPECT_NEAR(v.switch_premium, 0.0, 1e-6 * tv.sabr_floor) << v.name;
            EXPECT_NEAR(v.normalised_se, 0.0, 1e-6 * tv.sabr_floor) << v.name;
            if (std::abs(v.raw - tv.sabr_floor) > 1e-4 * tv.sabr_floor) saw_raw_difference = true;
        }
        EXPECT_TRUE(saw_raw_difference) << "at ATM + 100 bp the raw Atm-LGM / Cheyette European must differ from the cube";
        // normalised reserve 0 (LGM exactly up to the quadrature error; Cheyette within k_se s.e. = 0)
        for (const double q : {+1.0, -1.0}) {
            ReserveInput in = make_reserve_input(tv, ReserveBasis::Normalised);
            in.quantity = q;
            const TradeReserve r = compute_reserve(in);
            ASSERT_TRUE(r.defined);
            EXPECT_LE(r.reserve, 1e-6 * tv.sabr_floor); // the same grid accuracy
        }
        // the raw reserve is not 0 for at least one side: that is what normalisation removes
        double raw_max = 0.0;
        for (const double q : {+1.0, -1.0}) {
            ReserveInput in = make_reserve_input(tv, ReserveBasis::Raw);
            in.quantity = q;
            raw_max = std::max(raw_max, compute_reserve(in).reserve);
        }
        EXPECT_GT(raw_max, 1e-4 * tv.sabr_floor);
    }
}

TEST(ReserveValuation, NormalisationIdentityAndIndependentRecomputation) {
    // acceptance 4: V_norm - V_desk,norm equals the difference of the switch premia (the floor is common), and the variants reproduce an independent recomputation
    const TradeValuation& tv = shared_valuation();
    const auto b = shared_bermudan();
    const double floor = independent_floor(b);
    EXPECT_NEAR(tv.sabr_floor, floor, 1e-12 * floor);
    const VariantValue& desk = tv.desk();
    std::size_t n_lgm = 0, n_cheyette = 0;
    for (const auto& v : tv.variants) {
        if (!v.priced) continue;
        EXPECT_NEAR((v.normalised - desk.normalised) - (v.switch_premium - desk.switch_premium), 0.0, 1e-14 * floor) << v.name;
        EXPECT_NEAR(v.normalised, floor + v.switch_premium, 1e-14 * floor) << v.name;
        EXPECT_NEAR(v.switch_premium, v.raw - v.own_european, 1e-14 * floor) << v.name;
        if (v.family == Family::Lgm) {
            ++n_lgm;
            // independent: calibrate, price the co-terminal Europeans in closed form and the Bermudan on the grid
            const auto cal = calib::calibrate_lgm(state().curve(), state().cube(), b, v.kappa, v.group == Group::Calibration ? calib::LgmCalibMode::Atm : calib::LgmCalibMode::StrikeMatched);
            double max_euro = -1e300;
            for (std::size_t k = 0; k < b.n_exercises(); ++k) max_euro = std::max(max_euro, model::lgm_european_price(cal.model, b.coterminal(k)));
            const double price = model::lgm_bermudan_price(cal.model, b).price;
            EXPECT_NEAR(v.raw, price, 1e-12 * price) << v.name;
            EXPECT_NEAR(v.own_european, max_euro, 1e-9 * max_euro) << v.name;
            EXPECT_NEAR(v.normalised, floor + (price - max_euro), 1e-9 * floor) << v.name;
            if (v.group == Group::Calibration) {
                // the Atm calibration does not reprice the cube at the Bermudan's strike (ATM + 100 bp): raw != normalised
                EXPECT_GT(std::abs(v.own_european - floor), 1e-4 * floor);
                EXPECT_GT(std::abs(v.normalised - v.raw), 1e-4 * floor);
            } else {
                EXPECT_NEAR(v.own_european, floor, 1e-9 * floor) << v.name; // StrikeMatched reprices its own strike
            }
        } else if (v.family == Family::Cheyette) {
            ++n_cheyette;
            EXPECT_TRUE(v.admissible) << v.reason;
            EXPECT_GE(v.normalised_se, 0.0);
        }
    }
    EXPECT_EQ(n_lgm, 1u + 5u + 6u + 1u);
    EXPECT_EQ(n_cheyette, 3u);
    // the desk is the strike-matched LGM at kappa*
    EXPECT_EQ(desk.name, "desk");
    EXPECT_DOUBLE_EQ(desk.kappa, tv.kappa.kappa_star);
    // Cheyette default variant carries the AB bound: gap >= 0 and a relative gap
    const VariantValue* def = tv.find(ModelSet(small_options()).default_cheyette_name());
    ASSERT_NE(def, nullptr);
    EXPECT_TRUE(def->has_ab);
    EXPECT_GE(def->ab_gap, 0.0);
}

TEST(ReserveValuation, VegaNormalisedScoreEqualsReserveOverVega) {
    // acceptance 5: score = reserve / |vega| / 1 bp with the vega recomputed independently (bump of every cell's ATM vol by +-1 bp, desk LGM recalibrated at kappa*)
    const TradeValuation& tv = shared_valuation();
    const auto b = shared_bermudan();
    auto price_in = [&](const risk::MarketState& s) {
        const auto cal = calib::calibrate_lgm(s.curve(), s.cube(), b, tv.desk_kappa);
        return model::lgm_bermudan_price(cal.model, b).price;
    };
    const double vega = (price_in(state().bumped_all_atm_vol(1e-4)) - price_in(state().bumped_all_atm_vol(-1e-4))) / 2.0;
    EXPECT_GT(vega, 0.0); // a payer is long vol
    EXPECT_NEAR(tv.desk_vega_per_bp, vega, 1e-9 * vega);
    // vega-normalised divergence = divergence / vega
    for (const auto& v : tv.variants) {
        if (!v.priced) continue;
        EXPECT_NEAR(v.norm_div_vega_bp, (v.normalised - tv.desk().normalised) / vega, 1e-9 * std::abs(v.norm_div / vega) + 1e-12);
        EXPECT_NEAR(v.raw_div_vega_bp, (v.raw - tv.desk().raw) / vega, 1e-9 * std::abs(v.raw_div / vega) + 1e-12);
    }
    for (const double q : {+1.0, -1.0, 3.0}) {
        TradeValuation scaled = tv;
        scaled.quantity = q;
        ReserveInput in = make_reserve_input(scaled, ReserveBasis::Normalised);
        const TradeReserve r = compute_reserve(in);
        ASSERT_TRUE(r.defined);
        const auto tl = trade_limits({scaled}, {r});
        ASSERT_EQ(tl.size(), 1u);
        const double expected = r.reserve / (std::abs(q) * vega); // reserve / |position vega| in units of 1 bp
        EXPECT_NEAR(tl[0].score_bp, expected, 1e-9 * expected + 1e-15);
        EXPECT_NEAR(tl[0].score_bp, r.reserve / std::abs(q) / vega, 1e-9 * expected + 1e-15); // per unit: independent of the quantity
        EXPECT_EQ(tl[0].above_threshold, tl[0].score_bp > 2.0);
    }
}

namespace {

bool same(const VariantValue& a, const VariantValue& b) {
    return a.name == b.name && a.admissible == b.admissible && a.priced == b.priced && same_bits(a.raw, b.raw) && same_bits(a.raw_se, b.raw_se) &&
           same_bits(a.own_european, b.own_european) && same_bits(a.switch_premium, b.switch_premium) && same_bits(a.switch_premium_se, b.switch_premium_se) &&
           same_bits(a.normalised, b.normalised) && same_bits(a.normalised_se, b.normalised_se) && same_bits(a.ab_gap, b.ab_gap) && same_bits(a.ab_gap_se, b.ab_gap_se) &&
           same_bits(a.ab_gap_rel, b.ab_gap_rel) && same_bits(a.cheyette_b, b.cheyette_b) && same_bits(a.calib_rmse_bp, b.calib_rmse_bp) &&
           same_bits(a.raw_div, b.raw_div) && same_bits(a.norm_div, b.norm_div);
}

} // namespace

TEST(ReserveValuation, ReportsAreBitIdenticalForOneThreadAndAllThreads) {
    // acceptance 8: seeds are per path block (simulator) and per node (Andersen-Broadie), so nothing depends on the thread count
    ModelSetOptions o1 = small_options(), oall = small_options();
    o1.mc.n_threads = 1;
    oall.mc.n_threads = 0;
    const ModelSet m1(o1), mall(oall);
    const auto b = bermudan_nc(state().curve(), 6.0, 3.0, 0.0, false, kN);
    const Position pos{"6nc3 receiver", risk::Trade(b), -1.0};
    TradeValuation v1 = value_trade(pos, state(), m1, admit_all()), va = value_trade(pos, state(), mall, admit_all());
    attach_divergence(v1, desk_parallel_vega(state(), v1, m1));
    attach_divergence(va, desk_parallel_vega(state(), va, mall));
    ASSERT_EQ(v1.variants.size(), va.variants.size());
    for (std::size_t i = 0; i < v1.variants.size(); ++i) EXPECT_TRUE(same(v1.variants[i], va.variants[i])) << v1.variants[i].name;
    EXPECT_TRUE(same_bits(v1.desk_vega_per_bp, va.desk_vega_per_bp));
    EXPECT_TRUE(same_bits(v1.kappa.kappa_star, va.kappa.kappa_star));
    EXPECT_TRUE(same_bits(v1.band_lo, va.band_lo));
    EXPECT_TRUE(same_bits(v1.band_hi, va.band_hi));
    const TradeReserve r1 = compute_reserve(make_reserve_input(v1, ReserveBasis::Normalised)), ra = compute_reserve(make_reserve_input(va, ReserveBasis::Normalised));
    EXPECT_TRUE(same_bits(r1.reserve, ra.reserve));
    EXPECT_TRUE(same_bits(r1.buffer, ra.buffer));
    EXPECT_TRUE(same_bits(r1.half_range, ra.half_range));
    EXPECT_EQ(r1.binding_variant, ra.binding_variant);
    // a second call is also identical (no hidden state)
    const TradeValuation again = value_trade(pos, state(), m1, admit_all());
    for (std::size_t i = 0; i < v1.variants.size(); ++i) EXPECT_TRUE(same_bits(v1.variants[i].raw, again.variants[i].raw)) << v1.variants[i].name;
}

TEST(ReserveValuation, NoAdmissibleVariantGivesAnUndefinedReserveNotZero) {
    // acceptance 9: the only alternative (the default Cheyette) fails the Andersen-Broadie gap rule (the limit is set absurdly low), the LGM grid rows are reference-only:
    // the trade has no admissible alternative, so its reserve is flagged undefined
    ModelSetOptions o = small_options();
    o.n_band_points = 0;
    o.lgm_atm = false;
    o.cheyette_rho = {-0.6};
    o.cheyette_kappa2 = {0.6};
    o.cheyette_fixed_skew = false;
    o.mc.max_ab_gap = 1e-12;
    const ModelSet models(o);
    const TradeValuation tv = value_trade({"B", risk::Trade(bermudan_nc(state().curve(), 8.0, 3.0, 0.0, true, kN)), 1.0}, state(), models, admit_all());
    const VariantValue* def = tv.find(models.default_cheyette_name());
    ASSERT_NE(def, nullptr);
    ASSERT_TRUE(def->has_ab);
    EXPECT_FALSE(def->admissible);
    EXPECT_NE(def->reason.find("Andersen-Broadie"), std::string::npos) << def->reason;
    EXPECT_TRUE(def->priced); // priced but excluded
    const TradeReserve r = compute_reserve(make_reserve_input(tv, ReserveBasis::Normalised));
    EXPECT_FALSE(r.defined);
    EXPECT_TRUE(std::isnan(r.reserve));
    EXPECT_FALSE(r.flag.empty());
    // a book with such a trade is flagged incomplete
    const std::vector<ReserveInput> in = {make_reserve_input(tv, ReserveBasis::Normalised)};
    const BookReserve bk = book_reserve(in, {r});
    EXPECT_FALSE(bk.complete);
    EXPECT_EQ(bk.n_undefined, 1u);
}

TEST(ReserveValuation, Validation) {
    const ModelSet models(small_options());
    const auto b = bermudan_nc(state().curve(), 8.0, 3.0, 0.0, true, kN);
    EXPECT_THROW((void)(value_trade({"x", risk::Trade(b), std::nan("")}, state(), models)), std::invalid_argument);
    auto bad = b;
    bad.notional = 0.0;
    EXPECT_THROW((void)(value_trade({"x", risk::Trade(bad), 1.0}, state(), models)), std::invalid_argument);
    trade::EuropeanSwaption e = b.coterminal(0);
    e.strike = std::nan("");
    EXPECT_THROW((void)(value_trade({"x", risk::Trade(e), 1.0}, state(), models)), std::invalid_argument);
}

namespace {

// RMSE of a Cheyette variant on the trade's secondary set recomputed from scratch (own calibration, approximate swaption formula, forward strikes).
double independent_cheyette_rmse(const trade::BermudanSwaption& b, const Variant& v) {
    const auto cal = calib::calibrate_cheyette(state().curve(), state().cube(), b, v.cheyette);
    const auto sec = make_secondary_set(state().curve(), state().cube(), b, KappaImpliedOptions{});
    double ss = 0.0;
    for (const auto& s : sec) {
        const model::CheyetteSwaptionApprox approx(cal.model, s.swaption.leg);
        const double e = 1e4 * (approx.price(s.swaption.strike, s.swaption.payer).implied_vol - s.target_vol);
        ss += e * e;
    }
    return std::sqrt(ss / static_cast<double>(sec.size()));
}

} // namespace

TEST(ReserveValuation, SecondaryFitRuleExcludesVariantsThatDoNotFitAndSkipsTheirMonteCarlo) {
    // M1: a variant whose secondary RMSE exceeds reference + delta is inadmissible with the reason "secondary fit"; a Cheyette variant is not priced then (no Monte Carlo);
    // delta -> large admits every clean variant
    const ModelSet models(small_options());
    const auto b = shared_bermudan();
    McCache cache;
    ValuationOptions vo;
    vo.cache = &cache;
    const TradeValuation tv = value_trade({"8nc3", risk::Trade(b), 1.0}, state(), models, vo);
    ASSERT_TRUE(tv.secondary_rule);
    EXPECT_DOUBLE_EQ(tv.secondary_delta_bp, 0.5);
    EXPECT_GT(tv.n_secondary, 0u);

    // independent reference: LGM variants scored with the Atm fit metric, Cheyette with their own calibration; every calibration of the fixture is clean
    double ref = 1e300;
    const auto sec = make_secondary_set(state().curve(), state().cube(), b, KappaImpliedOptions{});
    for (const auto& v : tv.variants) {
        if (v.family == Family::Lgm) ref = std::min(ref, kappa_rmse_bp(state().curve(), state().cube(), b, sec, v.kappa, calib::LgmCalibMode::Atm));
    }
    for (const auto& cv : models.cheyette_variants()) {
        const VariantValue* v = tv.find(cv.name);
        ASSERT_NE(v, nullptr);
        EXPECT_NEAR(v->secondary_rmse_bp, independent_cheyette_rmse(b, cv), 1e-9) << cv.name;
        ref = std::min(ref, v->secondary_rmse_bp);
    }
    EXPECT_NEAR(tv.secondary_reference_bp, ref, 1e-9);

    std::size_t n_cheyette_excluded = 0, n_cheyette_priced = 0;
    for (const auto& v : tv.variants) {
        if (v.group == Group::Floor) {
            EXPECT_TRUE(std::isnan(v.secondary_rmse_bp)) << "the SABR floor row is not a model variant: no secondary RMSE";
            continue;
        }
        ASSERT_TRUE(std::isfinite(v.secondary_rmse_bp)) << v.name;
        const bool expect_excluded = v.group != Group::Desk && v.secondary_rmse_bp > tv.secondary_reference_bp + 0.5;
        EXPECT_EQ(v.secondary_excluded, expect_excluded) << v.name << " rmse " << v.secondary_rmse_bp << " ref " << tv.secondary_reference_bp;
        if (expect_excluded) {
            EXPECT_FALSE(v.admissible) << v.name;
            EXPECT_EQ(v.reason.rfind("secondary fit", 0), 0u) << v.reason;
            if (v.family == Family::Cheyette) {
                EXPECT_FALSE(v.priced) << v.name << ": the Monte Carlo of a rejected variant is skipped";
                EXPECT_TRUE(std::isnan(v.raw));
                ++n_cheyette_excluded;
            } else {
                EXPECT_TRUE(v.priced) << v.name << ": LGM grid pricing is cheap and stays visible";
            }
        } else if (v.family == Family::Cheyette) {
            EXPECT_TRUE(v.admissible) << v.name << " " << v.reason;
            EXPECT_TRUE(v.priced);
            ++n_cheyette_priced;
        }
    }
    EXPECT_GE(n_cheyette_excluded, 1u) << "the fixture's Cheyette variants miss the secondary set by several bp";
    EXPECT_EQ(cache.size(), n_cheyette_priced);
    EXPECT_TRUE(tv.desk().admissible); // the desk is the reference model: never excluded

    // delta -> large: every clean variant is admitted and priced; the variants priced before come out of the cache bit for bit
    ValuationOptions big = vo;
    big.kappa.delta_bp = 1e3;
    const TradeValuation all = value_trade({"8nc3", risk::Trade(b), 1.0}, state(), models, big);
    std::size_t n_cheyette = 0;
    for (const auto& v : all.variants) {
        EXPECT_FALSE(v.secondary_excluded) << v.name;
        if (v.family != Family::Cheyette) continue;
        ++n_cheyette;
        EXPECT_TRUE(v.admissible && v.priced) << v.name << " " << v.reason;
        const VariantValue* before = tv.find(v.name);
        ASSERT_NE(before, nullptr);
        if (before->priced) {
            EXPECT_TRUE(same_bits(before->raw, v.raw)) << v.name;
            EXPECT_TRUE(same_bits(before->normalised_se, v.normalised_se)) << v.name;
        }
    }
    EXPECT_EQ(n_cheyette, 3u);
    EXPECT_EQ(cache.size(), 3u);
}

TEST(ReserveValuation, SecondaryFitRuleAlsoUsesTheFullGridWhenOnlyTheDefaultIsPriced) {
    // the stress runs price only the default Cheyette variant but score the whole grid: the reference and the default variant's verdict are those of the full set
    const ModelSet full(small_options());
    const ModelSet red = full.mc_default_only();
    const auto b = shared_bermudan();
    const TradeValuation a = value_trade({"8nc3", risk::Trade(b), 1.0}, state(), full, admit_all());
    const TradeValuation r = value_trade({"8nc3", risk::Trade(b), 1.0}, state(), red, admit_all());
    ASSERT_EQ(a.variants.size(), r.variants.size());
    EXPECT_TRUE(same_bits(a.secondary_reference_bp, r.secondary_reference_bp));
    for (std::size_t i = 0; i < a.variants.size(); ++i) {
        const VariantValue &x = a.variants[i], &y = r.variants[i];
        EXPECT_EQ(x.name, y.name);
        EXPECT_TRUE(same_bits(x.secondary_rmse_bp, y.secondary_rmse_bp)) << x.name;
        if (x.family != Family::Cheyette) continue;
        if (x.name == full.default_cheyette_name()) {
            EXPECT_TRUE(y.priced && y.in_reserve && y.admissible);
            EXPECT_TRUE(same_bits(x.raw, y.raw));
        } else {
            EXPECT_FALSE(y.priced) << y.name;
            EXPECT_FALSE(y.in_reserve) << y.name;
            EXPECT_NE(y.reason.find("not priced"), std::string::npos) << y.reason;
        }
    }
}

TEST(ReserveValuation, SingleExerciseTradesReportTheSecondaryRmseButAreExemptFromTheRule) {
    const ModelSet models(small_options());
    const auto e = european(state().curve(), 5.0, 10.0, 0.0, true, kN);
    const TradeValuation tv = value_trade({"E 5y10y", risk::Trade(e), 1.0}, state(), models);
    EXPECT_FALSE(tv.secondary_rule);
    EXPECT_EQ(tv.n_secondary, 2u); // (5y, 1y) and (5y, 2y)
    EXPECT_TRUE(std::isfinite(tv.secondary_reference_bp));
    for (const auto& v : tv.variants) {
        if (v.group == Group::Floor) continue;
        EXPECT_TRUE(std::isfinite(v.secondary_rmse_bp)) << v.name;
        EXPECT_FALSE(v.secondary_excluded) << v.name;
        EXPECT_TRUE(v.admissible) << v.name << " " << v.reason;
    }
}

TEST(ReserveSensitivity, ReserveAgainstDeltaOnASmallBook) {
    // delta moves the kappa band (wider: lower / higher kappa variants) and re-admits Cheyette variants; with k_se = 0 the long reserve (a max over a growing set of adverse
    // variants) cannot fall as delta grows. The base-delta row reproduces the main valuation bit for bit (the Monte Carlo is cached).
    const ModelSet models(small_options());
    const auto b = bermudan_nc(state().curve(), 6.0, 3.0, 0.0, true, kN);
    const auto e = european(state().curve(), 5.0, 5.0, 0.0, false, kN);
    const std::vector<Position> book = {{"B 6nc3 payer", risk::Trade(b), +1.0}, {"E 5y5y receiver", risk::Trade(e), -1.0}};
    McCache cache;
    ValuationOptions vo;
    vo.cache = &cache;
    ReserveOptions ro;
    ro.k_se = 0.0;
    const std::vector<double> deltas = {0.5, 2.0, 1e3};
    const DeltaSensitivity ds = delta_sensitivity(book, state(), models, deltas, vo, ro);
    ASSERT_EQ(ds.rows.size(), 6u);
    ASSERT_EQ(ds.books.size(), 3u);
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_DOUBLE_EQ(ds.books[k].delta_bp, deltas[k]);
        EXPECT_EQ(ds.rows[2 * k].trade_id, "B 6nc3 payer");
        EXPECT_DOUBLE_EQ(ds.rows[2 * k].delta_bp, deltas[k]);
        EXPECT_NEAR(ds.books[k].reserve, ds.rows[2 * k].reserve + ds.rows[2 * k + 1].reserve, 1e-9);
        EXPECT_LE(ds.rows[2 * k + 1].reserve, 1e-6 * kN); // the European: normalised reserve 0 at every delta (up to the grid accuracy of the LGM European)
    }
    for (std::size_t k = 1; k < 3; ++k) {
        EXPECT_GE(ds.rows[2 * k].reserve, ds.rows[2 * (k - 1)].reserve - 1e-9) << "delta " << deltas[k];
        EXPECT_LE(ds.rows[2 * k].n_secondary_excluded, ds.rows[2 * (k - 1)].n_secondary_excluded);
        EXPECT_GE(ds.rows[2 * k].band_hi - ds.rows[2 * k].band_lo, ds.rows[2 * (k - 1)].band_hi - ds.rows[2 * (k - 1)].band_lo);
    }
    EXPECT_GE(ds.rows[2].n_secondary_excluded, 1u); // at 2 bp the fixture's Cheyette variants are still rejected
    EXPECT_EQ(ds.rows[4].n_secondary_excluded, 0u); // delta = 1000 bp: nothing is rejected by the rule
    EXPECT_EQ(ds.rows[4].admitted.size(), ds.rows[4].n_alternatives);
    // the base-delta row equals a direct valuation with the same cache
    const auto vals = value_book(book, state(), models, vo);
    const TradeReserve direct = compute_reserve(make_reserve_input(vals[0], ReserveBasis::Normalised), ro);
    EXPECT_TRUE(same_bits(direct.reserve, ds.rows[0].reserve));
    EXPECT_EQ(direct.binding_variant, ds.rows[0].binding_variant);

    // CSV: header + one row per trade and delta + one BOOK row per delta
    const std::string path = (std::filesystem::temp_directory_path() / "rvx_reserve_delta.csv").string();
    write_delta_sensitivity_csv(ds, path);
    std::ifstream in(path);
    std::size_t n_lines = 0, n_book = 0;
    std::string line, header;
    while (std::getline(in, line)) {
        if (n_lines++ == 0) header = line;
        else if (line.find(",BOOK,") != std::string::npos) ++n_book;
    }
    EXPECT_EQ(n_lines, 1u + 6u + 3u);
    EXPECT_EQ(n_book, 3u);
    EXPECT_NE(header.find("admitted_variants"), std::string::npos);
    EXPECT_NE(header.find("n_secondary_excluded"), std::string::npos);
    in.close();
    std::filesystem::remove(path);

    EXPECT_THROW((void)(delta_sensitivity(book, state(), models, {})), std::invalid_argument);
    EXPECT_THROW((void)(delta_sensitivity(book, state(), models, {0.5, -1.0})), std::invalid_argument);
}
