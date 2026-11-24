// Phase 6: reserve arithmetic on synthetic variant values (long / short sides, zero quantity, inadmissible variants, MC buffer, half-range, attribution, book sum vs netted
// alternative), model-set validation and limit arithmetic. Everything here is closed-form bookkeeping: no models are run.
#include "rvx/reserve/limits.hpp"
#include "rvx/reserve/model_set.hpp"
#include "rvx/reserve/reserve.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace rvx;
using namespace rvx::reserve;

namespace {

VariantInput var(const char* name, Group g, double value, double se = 0.0, bool admissible = true, bool in_reserve = true) {
    VariantInput v;
    v.name = name;
    v.group = g;
    v.value = value;
    v.se = se;
    v.admissible = admissible;
    v.in_reserve = in_reserve;
    return v;
}

ReserveInput input(const char* id, double q, double desk, std::vector<VariantInput> vs) {
    ReserveInput in;
    in.id = id;
    in.quantity = q;
    in.desk_value = desk;
    in.variants = std::move(vs);
    return in;
}

} // namespace

TEST(ReserveArith, LongSideBufferHalfRangeAndAttribution) {
    // desk 100; kappa band variant 95, factor variant 90 (s.e. 0.5): the long position loses most under the factor variant
    const auto in = input("L", +2.0, 100.0, {var("desk", Group::Desk, 100.0), var("lgm_band_0", Group::KappaBand, 95.0), var("cheyette_x", Group::Factor, 90.0, 0.5),
                                              var("lgm_band_4", Group::KappaBand, 108.0)});
    const TradeReserve r = compute_reserve(in, {2.0});
    ASSERT_TRUE(r.defined);
    EXPECT_EQ(r.binding_variant, "cheyette_x");
    EXPECT_DOUBLE_EQ(r.shortfall, 10.0);
    EXPECT_DOUBLE_EQ(r.buffer, 2.0 * (2.0 * 0.5));             // |q| k_se s.e. of the extreme variant
    EXPECT_DOUBLE_EQ(r.reserve, 2.0 * (10.0 + 2.0 * 0.5));      // |q| (shortfall + k_se s.e.)
    EXPECT_DOUBLE_EQ(r.half_range, 2.0 * (108.0 - 90.0) / 2.0); // |q| (max - min) / 2 over the admissible in-reserve variants
    EXPECT_EQ(r.min_variant, "cheyette_x");
    EXPECT_EQ(r.max_variant, "lgm_band_4");
    // attribution: kappa band alone costs 5 per unit, the factor variant adds 5 more, the calibration group nothing, the buffer 1 per unit
    EXPECT_DOUBLE_EQ(r.attr_kappa, 2.0 * 5.0);
    EXPECT_DOUBLE_EQ(r.attr_factor, 2.0 * 5.0);
    EXPECT_DOUBLE_EQ(r.attr_calibration, 0.0);
    EXPECT_DOUBLE_EQ(r.attr_mc, 2.0);
    EXPECT_DOUBLE_EQ(r.attr_kappa + r.attr_factor + r.attr_calibration + r.attr_mc, r.reserve);
    EXPECT_DOUBLE_EQ(r.standalone_kappa, 10.0);
    EXPECT_DOUBLE_EQ(r.standalone_factor, 20.0);
    EXPECT_DOUBLE_EQ(r.standalone_calibration, 0.0);
}

TEST(ReserveArith, ShortSideUsesTheHighestVariantAndTheCalibrationShare) {
    const auto in = input("S", -3.0, 100.0, {var("desk", Group::Desk, 100.0), var("lgm_band_4", Group::KappaBand, 104.0), var("lgm_atm", Group::Calibration, 108.0, 0.25),
                                              var("cheyette_x", Group::Factor, 97.0)});
    const TradeReserve r = compute_reserve(in, {2.0});
    ASSERT_TRUE(r.defined);
    EXPECT_EQ(r.binding_variant, "lgm_atm");
    EXPECT_DOUBLE_EQ(r.shortfall, 8.0);
    EXPECT_DOUBLE_EQ(r.reserve, 3.0 * (8.0 + 2.0 * 0.25));
    EXPECT_DOUBLE_EQ(r.attr_kappa, 3.0 * 4.0);
    EXPECT_DOUBLE_EQ(r.attr_factor, 0.0); // the factor variant is on the favourable side
    EXPECT_DOUBLE_EQ(r.attr_calibration, 3.0 * 4.0);
    EXPECT_DOUBLE_EQ(r.attr_mc, 3.0 * 0.5);
    EXPECT_DOUBLE_EQ(r.attr_kappa + r.attr_factor + r.attr_calibration + r.attr_mc, r.reserve);
    EXPECT_DOUBLE_EQ(r.half_range, 3.0 * (108.0 - 97.0) / 2.0);
}

TEST(ReserveArith, NoAdverseVariantMeansNoReserveAndNoBuffer) {
    // a long position whose desk value is below every variant: shortfall < 0, the reserve is 0 (the MC buffer protects a shortfall, it does not create one)
    const auto in = input("N", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("v1", Group::KappaBand, 101.0, 5.0), var("v2", Group::Factor, 103.0, 5.0)});
    const TradeReserve r = compute_reserve(in, {2.0});
    ASSERT_TRUE(r.defined);
    EXPECT_DOUBLE_EQ(r.shortfall, 0.0); // the desk variant itself is the extreme (adverse 0)
    EXPECT_DOUBLE_EQ(r.reserve, 0.0);
    EXPECT_DOUBLE_EQ(r.buffer, 0.0);
    EXPECT_DOUBLE_EQ(r.half_range, 0.5 * (103.0 - 100.0));
    // without the desk among the variants the shortfall is negative: still 0
    const auto in2 = input("N2", +1.0, 100.0, {var("v1", Group::KappaBand, 101.0), var("v2", Group::Factor, 103.0)});
    const TradeReserve r2 = compute_reserve(in2, {2.0});
    ASSERT_TRUE(r2.defined);
    EXPECT_DOUBLE_EQ(r2.shortfall, -1.0);
    EXPECT_DOUBLE_EQ(r2.reserve, 0.0);
}

TEST(ReserveArith, ZeroQuantityHasADefinedZeroReserve) {
    const auto in = input("Z", 0.0, 100.0, {var("desk", Group::Desk, 100.0), var("v1", Group::Factor, 50.0)});
    const TradeReserve r = compute_reserve(in);
    EXPECT_TRUE(r.defined);
    EXPECT_DOUBLE_EQ(r.reserve, 0.0);
    EXPECT_DOUBLE_EQ(r.half_range, 0.0);
    EXPECT_EQ(r.flag, "zero quantity");
}

TEST(ReserveArith, InadmissibleAndReferenceVariantsAreExcluded) {
    // the inadmissible variant (value 50) and the reference-only grid row (value 60) must not set the extreme
    const auto in = input("X", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("bad", Group::Factor, 50.0, 0.0, false), var("grid", Group::KappaGrid, 60.0, 0.0, true, false),
                                              var("good", Group::KappaBand, 97.0)});
    const TradeReserve r = compute_reserve(in);
    ASSERT_TRUE(r.defined);
    EXPECT_EQ(r.binding_variant, "good");
    EXPECT_DOUBLE_EQ(r.reserve, 3.0);
    EXPECT_EQ(r.n_excluded, 1u);      // only the in-reserve inadmissible one is counted
    EXPECT_EQ(r.n_alternatives, 1u);  // "good"; the desk is not an alternative
    EXPECT_DOUBLE_EQ(r.min_value, 97.0);
}

TEST(ReserveArith, NoAdmissibleVariantIsUndefinedNeverZero) {
    // every alternative inadmissible: the reserve is flagged undefined (NaN), not 0
    const auto in = input("U", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("a", Group::Factor, 90.0, 0.0, false), var("b", Group::KappaBand, 95.0, 0.0, false)});
    const TradeReserve r = compute_reserve(in);
    EXPECT_FALSE(r.defined);
    EXPECT_TRUE(std::isnan(r.reserve));
    EXPECT_FALSE(r.flag.empty());
    EXPECT_EQ(r.n_alternatives, 0u);
    EXPECT_EQ(r.n_excluded, 2u);
    // the desk alone is not an alternative either
    const TradeReserve r2 = compute_reserve(input("U2", +1.0, 100.0, {var("desk", Group::Desk, 100.0)}));
    EXPECT_FALSE(r2.defined);
    EXPECT_TRUE(std::isnan(r2.reserve));
    // an inadmissible desk model makes the reserve undefined whatever the alternatives say
    ReserveInput in3 = input("U3", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("a", Group::Factor, 90.0)});
    in3.desk_admissible = false;
    const TradeReserve r3 = compute_reserve(in3);
    EXPECT_FALSE(r3.defined);
    EXPECT_TRUE(std::isnan(r3.reserve));
}

TEST(ReserveArith, BookSumAndNettedAlternative) {
    // A long 1 (desk 100), B short 1 (desk 200); variants "v1" and "v2" applied jointly.
    // Aligned: v1 hurts both (A: 90, B: 210) -> netted = sum
    std::vector<ReserveInput> in = {input("A", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("v1", Group::KappaBand, 90.0), var("v2", Group::Factor, 110.0)}),
                                    input("B", -1.0, 200.0, {var("desk", Group::Desk, 200.0), var("v1", Group::KappaBand, 210.0), var("v2", Group::Factor, 190.0)})};
    auto run = [&](const std::vector<ReserveInput>& inputs, double k) {
        std::vector<TradeReserve> rs;
        for (const auto& i : inputs) rs.push_back(compute_reserve(i, {k}));
        return book_reserve(inputs, rs, {k});
    };
    BookReserve b = run(in, 0.0);
    EXPECT_DOUBLE_EQ(b.reserve, 10.0 + 10.0);
    EXPECT_DOUBLE_EQ(b.reserve_netted, 20.0);
    EXPECT_EQ(b.netted_variant, "v1");
    EXPECT_EQ(b.n_joint_variants, 3u); // desk, v1, v2
    EXPECT_DOUBLE_EQ(b.diversification(), 0.0);
    EXPECT_TRUE(b.complete);
    // Offsetting: v1 now helps B (190), v2 helps A... each trade is hurt by a different variant: the sum is 20 but the joint book is not hurt by any single variant
    in[1] = input("B", -1.0, 200.0, {var("desk", Group::Desk, 200.0), var("v1", Group::KappaBand, 190.0), var("v2", Group::Factor, 210.0)});
    b = run(in, 0.0);
    EXPECT_DOUBLE_EQ(b.reserve, 10.0 + 10.0);     // A: v1 (10); B (short): v2 (10)
    EXPECT_DOUBLE_EQ(b.reserve_netted, 0.0);      // v1: +10 - 10, v2: -10 + 10
    EXPECT_DOUBLE_EQ(b.diversification(), 1.0);
    EXPECT_LE(b.reserve_netted, b.reserve);
    // a variant inadmissible for one trade is not a joint candidate: dropping v1 leaves only v2 (book shortfall -10 + 10 = 0)
    in[0].variants[1].admissible = false;
    b = run(in, 0.0);
    EXPECT_EQ(b.n_joint_variants, 2u); // desk, v2
    EXPECT_DOUBLE_EQ(b.reserve_netted, 0.0);
    // a trade without a variant of that name is variant-independent there: C has no v2
    in[0].variants[1].admissible = true;
    in.push_back(input("C", +1.0, 50.0, {var("desk", Group::Desk, 50.0), var("v1", Group::KappaBand, 40.0)}));
    b = run(in, 0.0);
    EXPECT_DOUBLE_EQ(b.reserve, 10.0 + 10.0 + 10.0);
    EXPECT_DOUBLE_EQ(b.reserve_netted, 10.0 - 10.0 + 10.0); // v1: A 10, B -10, C 10; v2: A -10, B 10, C 0 (not applicable) -> max(10, 0)
    EXPECT_EQ(b.netted_variant, "v1");
}

TEST(ReserveArith, NettedBufferIsKSeTimesTheSumOfAbsQuantityTimesSe) {
    std::vector<ReserveInput> in = {input("A", +2.0, 100.0, {var("desk", Group::Desk, 100.0), var("v1", Group::Factor, 90.0, 0.5)}),
                                    input("B", -3.0, 10.0, {var("desk", Group::Desk, 10.0), var("v1", Group::Factor, 11.0, 0.25)})};
    std::vector<TradeReserve> rs;
    for (const auto& i : in) rs.push_back(compute_reserve(i, {2.0}));
    const BookReserve b = book_reserve(in, rs, {2.0});
    // trades: A 2 (10 + 2 x 0.5) = 22; B 3 (1 + 2 x 0.25) = 4.5
    EXPECT_DOUBLE_EQ(rs[0].reserve, 22.0);
    EXPECT_DOUBLE_EQ(rs[1].reserve, 4.5);
    EXPECT_DOUBLE_EQ(b.reserve, 26.5);
    // joint v1: shortfall 2 x 10 + (-3)(10 - 11) = 23; buffer 2 x (2 x 0.5 + 3 x 0.25) = 3.5
    EXPECT_DOUBLE_EQ(b.reserve_netted, 23.0 + 3.5);
}

TEST(ReserveArith, UndefinedTradesAreLeftOutAndFlagged) {
    std::vector<ReserveInput> in = {input("A", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("v1", Group::Factor, 90.0)}),
                                    input("B", +1.0, 100.0, {var("desk", Group::Desk, 100.0), var("v1", Group::Factor, 90.0, 0.0, false)})};
    std::vector<TradeReserve> rs = {compute_reserve(in[0]), compute_reserve(in[1])};
    const BookReserve b = book_reserve(in, rs);
    EXPECT_FALSE(b.complete);
    EXPECT_EQ(b.n_undefined, 1u);
    ASSERT_EQ(b.undefined_ids.size(), 1u);
    EXPECT_EQ(b.undefined_ids[0], "B");
    EXPECT_DOUBLE_EQ(b.reserve, 10.0);
}

TEST(ReserveArith, Validation) {
    EXPECT_THROW((void)(compute_reserve(input("A", +1.0, 100.0, {var("v", Group::Factor, 90.0)}), {-1.0})), std::invalid_argument);
    EXPECT_THROW((void)(compute_reserve(input("A", +1.0, 100.0, {var("v", Group::Factor, 90.0)}), {std::nan("")})), std::invalid_argument);
    EXPECT_THROW((void)(compute_reserve(input("A", std::nan(""), 100.0, {var("v", Group::Factor, 90.0)}))), std::invalid_argument);
    EXPECT_THROW((void)(compute_reserve(input("A", +1.0, 100.0, {var("v", Group::Factor, std::nan(""))}))), std::invalid_argument);
    EXPECT_THROW((void)(compute_reserve(input("A", +1.0, 100.0, {var("v", Group::Factor, 90.0, -1.0)}))), std::invalid_argument);
    EXPECT_THROW((void)(compute_reserve(input("A", +1.0, std::nan(""), {var("v", Group::Factor, 90.0)}))), std::invalid_argument);
    const std::vector<ReserveInput> in = {input("A", +1.0, 100.0, {var("v", Group::Factor, 90.0)})};
    EXPECT_THROW((void)(book_reserve(in, {})), std::invalid_argument);
}

TEST(ReserveModelSet, ValidationAndVariantList) {
    // empty model set: nothing to compare the desk with
    ModelSetOptions empty;
    empty.n_band_points = 0;
    empty.lgm_atm = false;
    empty.cheyette_rho.clear();
    empty.cheyette_kappa2.clear();
    empty.cheyette_fixed_skew = false;
    EXPECT_THROW((void)(ModelSet{empty}), std::invalid_argument);
    ModelSetOptions bad = ModelSetOptions{};
    bad.n_band_points = 1;
    EXPECT_THROW((void)(ModelSet{bad}), std::invalid_argument);
    bad = ModelSetOptions{};
    bad.default_rho = -0.5; // not in the grid
    EXPECT_THROW((void)(ModelSet{bad}), std::invalid_argument);
    bad = ModelSetOptions{};
    bad.cheyette_kappa2.clear(); // rho grid without kappa2 grid
    EXPECT_THROW((void)(ModelSet{bad}), std::invalid_argument);
    bad = ModelSetOptions{};
    bad.cheyette_rho = {-1.0, -0.6};
    EXPECT_THROW((void)(ModelSet{bad}), std::invalid_argument);
    bad = ModelSetOptions{};
    bad.mc.n_rules = 1;
    EXPECT_THROW((void)(ModelSet{bad}), std::invalid_argument);
    bad = ModelSetOptions{};
    bad.mc.pricing_replicates = 7; // does not divide 2^15
    EXPECT_THROW((void)(ModelSet{bad}), std::invalid_argument);

    const ModelSet ms; // defaults
    const auto vs = ms.variants(0.04, std::make_pair(0.03, 0.05));
    // desk, 5 band, 6 grid, atm, 9 Cheyette grid, FixedSkew
    ASSERT_EQ(vs.size(), 1u + 5u + 6u + 1u + 9u + 1u);
    EXPECT_EQ(vs.front().name, "desk");
    EXPECT_EQ(vs.front().group, Group::Desk);
    EXPECT_DOUBLE_EQ(vs.front().kappa, 0.04);
    EXPECT_DOUBLE_EQ(vs[1].kappa, 0.03);  // band ends included
    EXPECT_DOUBLE_EQ(vs[5].kappa, 0.05);
    EXPECT_DOUBLE_EQ(vs[3].kappa, 0.04);
    std::size_t n_ab = 0, n_ref = 0;
    for (const auto& v : vs) {
        if (v.ab_bound) {
            ++n_ab;
            EXPECT_EQ(v.name, ms.default_cheyette_name());
            EXPECT_EQ(v.name, ModelSet::cheyette_name(-0.6, 0.6));
        }
        if (!v.in_reserve) {
            ++n_ref;
            EXPECT_EQ(v.group, Group::KappaGrid);
        }
        if (v.name == "lgm_atm") {
            EXPECT_EQ(v.lgm_mode, calib::LgmCalibMode::Atm);
            EXPECT_DOUBLE_EQ(v.kappa, 0.04); // the Atm variant sits at the desk kappa
        }
        if (v.name == ModelSet::fixed_skew_name()) {
            EXPECT_EQ(v.cheyette.mode, calib::CheyetteCalibMode::FixedSkew);
            EXPECT_DOUBLE_EQ(v.cheyette.fixed_b, 0.0);
            EXPECT_DOUBLE_EQ(v.cheyette.rho, -0.6);
            EXPECT_DOUBLE_EQ(v.cheyette.kappa2, 0.6);
        }
    }
    EXPECT_EQ(n_ab, 1u);
    EXPECT_EQ(n_ref, 6u);
    // without a band (single-exercise trade) there are no band variants
    EXPECT_EQ(ms.variants(0.03, std::nullopt).size(), vs.size() - 5u);
    // the reduced sets
    EXPECT_EQ(ms.cheyette_default_only().cheyette_variants().size(), 1u);
    EXPECT_EQ(ms.cheyette_default_only().cheyette_variants().front().name, ms.default_cheyette_name());
    EXPECT_TRUE(ms.without_cheyette().cheyette_variants().empty());
    EXPECT_THROW((void)(ms.variants(std::nan(""), std::nullopt)), std::invalid_argument);
}

TEST(ReserveModelSet, ExtraCheyetteVariants) {
    ModelSetOptions o;
    o.cheyette_rho = {-0.6};
    o.cheyette_kappa2 = {0.6};
    o.cheyette_extra = {{-0.9, 0.3}};
    const ModelSet ms(o);
    const auto cv = ms.cheyette_variants();
    ASSERT_EQ(cv.size(), 3u); // default, extra, FixedSkew
    EXPECT_EQ(cv[0].name, ms.default_cheyette_name());
    EXPECT_TRUE(cv[0].ab_bound);
    EXPECT_EQ(cv[1].name, ModelSet::cheyette_name(-0.9, 0.3));
    EXPECT_FALSE(cv[1].ab_bound); // extras carry no AB bound
    EXPECT_EQ(cv[1].cheyette.mode, calib::CheyetteCalibMode::Full);
    EXPECT_DOUBLE_EQ(cv[1].cheyette.rho, -0.9);
    EXPECT_DOUBLE_EQ(cv[1].cheyette.kappa2, 0.3);
    EXPECT_EQ(cv[2].name, ModelSet::fixed_skew_name());
    EXPECT_EQ(ms.cheyette_default_only().cheyette_variants().size(), 1u); // the reduced stress set drops the extras
    EXPECT_TRUE(ms.without_cheyette().cheyette_variants().empty());
    // extras alone make a non-empty model set; duplicates and bad values are rejected
    ModelSetOptions only;
    only.n_band_points = 0;
    only.lgm_atm = false;
    only.cheyette_rho.clear();
    only.cheyette_kappa2.clear();
    only.cheyette_fixed_skew = false;
    only.cheyette_extra = {{-0.9, 0.3}};
    EXPECT_NO_THROW(ModelSet{only});
    only.cheyette_extra = {{-0.9, 0.3}, {-0.9, 0.3}};
    EXPECT_THROW((void)(ModelSet{only}), std::invalid_argument);
    o.cheyette_extra = {{-0.6, 0.6}}; // duplicates the grid
    EXPECT_THROW((void)(ModelSet{o}), std::invalid_argument);
    o.cheyette_extra = {{1.0, 0.3}};
    EXPECT_THROW((void)(ModelSet{o}), std::invalid_argument);
    o.cheyette_extra = {{-0.9, -0.3}};
    EXPECT_THROW((void)(ModelSet{o}), std::invalid_argument);
}

TEST(ReserveModelSet, McDefaultOnlyKeepsEveryVariantButPricesTheDefault) {
    // the stress runs score the whole Cheyette grid on the secondary set (cheap) and price only the default variant
    const ModelSet ms{ModelSetOptions{}};
    const ModelSet red = ms.mc_default_only();
    const auto full = ms.cheyette_variants(), cv = red.cheyette_variants();
    ASSERT_EQ(cv.size(), full.size());
    ASSERT_EQ(cv.size(), 10u);
    std::size_t n_priced = 0;
    for (std::size_t i = 0; i < cv.size(); ++i) {
        EXPECT_EQ(cv[i].name, full[i].name);
        EXPECT_TRUE(full[i].run_mc);
        EXPECT_TRUE(full[i].in_reserve);
        if (cv[i].name == ms.default_cheyette_name()) {
            EXPECT_TRUE(cv[i].run_mc);
            EXPECT_TRUE(cv[i].in_reserve);
            ++n_priced;
        } else {
            EXPECT_FALSE(cv[i].run_mc) << cv[i].name;
            EXPECT_FALSE(cv[i].in_reserve) << cv[i].name;
        }
    }
    EXPECT_EQ(n_priced, 1u);
    EXPECT_EQ(red.variants(0.03, std::nullopt).size(), ms.variants(0.03, std::nullopt).size());
}

TEST(ReserveSecondaryRule, SyntheticNumbers) {
    // reference = min over the CLEAN variants (the unclean 0.8 does not count); delta 0.5; the desk (exempt) is never excluded; NaN on a clean variant is excluded
    const std::vector<SecondaryCheck> c = {{1.0, true, false}, {1.4, true, false}, {1.6, true, false}, {0.8, false, false}, {3.0, true, true}, {std::nan(""), true, false}, {5.0, false, false},
                                           {1.5, true, false}};
    const SecondaryVerdict v = secondary_fit_rule(c, 0.5);
    ASSERT_TRUE(v.applied);
    EXPECT_DOUBLE_EQ(v.reference_bp, 1.0);
    ASSERT_EQ(v.excluded.size(), c.size());
    const std::vector<bool> expect = {false, false, true, false, false, true, false, false}; // 1.5 = reference + delta is admitted (<=), 1.6 is not
    for (std::size_t i = 0; i < c.size(); ++i) EXPECT_EQ(v.excluded[i], expect[i]) << "variant " << i;
    // delta -> large admits every clean variant with a finite RMSE
    const SecondaryVerdict big = secondary_fit_rule(c, 1e9);
    EXPECT_DOUBLE_EQ(big.reference_bp, 1.0);
    for (std::size_t i = 0; i < c.size(); ++i) EXPECT_EQ(big.excluded[i], i == 5) << "variant " << i; // only the non-computable one
    // delta = 0: only the minimum survives (and the exempt desk)
    const SecondaryVerdict zero = secondary_fit_rule(c, 0.0);
    for (std::size_t i = 0; i < c.size(); ++i) EXPECT_EQ(zero.excluded[i], i == 1 || i == 2 || i == 5 || i == 7) << "variant " << i;
    // no clean variant with a finite RMSE: no reference, nothing excluded
    const SecondaryVerdict none = secondary_fit_rule({{2.0, false, false}, {std::nan(""), true, false}}, 0.5);
    EXPECT_FALSE(none.applied);
    EXPECT_TRUE(std::isnan(none.reference_bp));
    for (const bool e : none.excluded) EXPECT_FALSE(e);
    EXPECT_TRUE(secondary_fit_rule({}, 0.5).excluded.empty());
    EXPECT_THROW((void)(secondary_fit_rule(c, -0.1)), std::invalid_argument);
    EXPECT_THROW((void)(secondary_fit_rule(c, std::nan(""))), std::invalid_argument);
}

TEST(ReserveLimits, ScoreAndBookLimitArithmetic) {
    EXPECT_DOUBLE_EQ(model_risk_score_bp(10.0, 2.0, 5.0), 1.0);   // reserve / (|q| |vega|)
    EXPECT_DOUBLE_EQ(model_risk_score_bp(10.0, -2.0, -5.0), 1.0); // signs do not matter
    EXPECT_DOUBLE_EQ(model_risk_score_bp(0.0, 1.0, 0.0), 0.0);
    EXPECT_TRUE(std::isinf(model_risk_score_bp(1.0, 1.0, 0.0)));
    EXPECT_TRUE(std::isnan(model_risk_score_bp(std::nan(""), 1.0, 1.0)));
    EXPECT_THROW((void)(LimitOptions{-1.0}.validate()), std::invalid_argument);
    LimitOptions bad_budget;
    bad_budget.reserve_budget = 0.0;
    EXPECT_THROW((void)(bad_budget.validate()), std::invalid_argument);
    LimitOptions bad_top;
    bad_top.top_n = 0;
    EXPECT_THROW((void)(bad_top.validate()), std::invalid_argument);
    StructureGridOptions g;
    g.maturities.clear();
    EXPECT_THROW((void)(g.validate()), std::invalid_argument);

    // three positions: desk raw values 100 / 200 / 300, quantities +1 / -1 / +2, per-unit vega 10 / 20 / 5
    std::vector<TradeValuation> vals(3);
    const double desk[3] = {100.0, 200.0, 300.0}, q[3] = {+1.0, -1.0, +2.0}, vega[3] = {10.0, 20.0, 5.0};
    std::vector<TradeReserve> res(3);
    const double reserve[3] = {30.0, 10.0, 60.0};
    for (int i = 0; i < 3; ++i) {
        vals[static_cast<std::size_t>(i)].id = "t" + std::to_string(i);
        vals[static_cast<std::size_t>(i)].quantity = q[i];
        vals[static_cast<std::size_t>(i)].notional = 1.0;
        VariantValue d;
        d.name = "desk";
        d.raw = desk[i];
        vals[static_cast<std::size_t>(i)].variants.push_back(d);
        vals[static_cast<std::size_t>(i)].desk_vega_per_bp = vega[i];
        res[static_cast<std::size_t>(i)].id = vals[static_cast<std::size_t>(i)].id;
        res[static_cast<std::size_t>(i)].defined = true;
        res[static_cast<std::size_t>(i)].reserve = reserve[i];
    }
    LimitOptions lo;
    lo.score_threshold_bp = 2.0;
    lo.top_n = 2;
    const auto tl = trade_limits(vals, res, lo);
    EXPECT_DOUBLE_EQ(tl[0].score_bp, 30.0 / 10.0);  // 3 bp: above
    EXPECT_DOUBLE_EQ(tl[1].score_bp, 10.0 / 20.0);  // 0.5 bp
    EXPECT_DOUBLE_EQ(tl[2].score_bp, 60.0 / (2.0 * 5.0)); // 6 bp: |q| vega = 10
    EXPECT_TRUE(tl[0].above_threshold);
    EXPECT_FALSE(tl[1].above_threshold);
    EXPECT_TRUE(tl[2].above_threshold);
    const BookLimits bl = book_limits(vals, res, tl, lo);
    EXPECT_DOUBLE_EQ(bl.reserve, 100.0);
    EXPECT_DOUBLE_EQ(bl.pv_net, 100.0 - 200.0 + 600.0);
    EXPECT_DOUBLE_EQ(bl.pv_gross, 100.0 + 200.0 + 600.0);
    EXPECT_DOUBLE_EQ(bl.vega, 10.0 - 20.0 + 10.0);
    EXPECT_DOUBLE_EQ(bl.reserve_over_pv_net, 100.0 / 500.0);
    EXPECT_DOUBLE_EQ(bl.reserve_over_pv_gross, 100.0 / 900.0);
    EXPECT_TRUE(std::isinf(bl.reserve_over_vega_bp)); // the book is vega-flat: sum of q x vega = 0
    EXPECT_DOUBLE_EQ(bl.top_share, (60.0 + 30.0) / 100.0);
    ASSERT_EQ(bl.top_ids.size(), 2u);
    EXPECT_EQ(bl.top_ids[0], "t2");
    EXPECT_EQ(bl.top_ids[1], "t0");
    EXPECT_EQ(bl.n_flagged, 2u);
    // an undefined trade is counted and left out
    res[1].defined = false;
    const auto tl2 = trade_limits(vals, res, lo);
    EXPECT_FALSE(tl2[1].defined);
    EXPECT_EQ(book_limits(vals, res, tl2, lo).n_undefined, 1u);
    EXPECT_DOUBLE_EQ(book_limits(vals, res, tl2, lo).reserve, 90.0);
}
