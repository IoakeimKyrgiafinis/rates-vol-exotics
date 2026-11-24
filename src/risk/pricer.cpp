#include "rvx/risk/pricer.hpp"

#include "rvx/mc/path_generator.hpp"
#include "rvx/model/bachelier.hpp"
#include "rvx/model/cheyette.hpp"
#include "rvx/model/lgm_swaption.hpp"

#include <cmath>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <utility>

namespace rvx::risk {

namespace {

template <class... Ts>
struct Overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
Overloaded(Ts...) -> Overloaded<Ts...>;

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

// Identity of a Bermudan for the frozen-rule cache: every field that changes the exercise rule.
std::string bermudan_key(const trade::BermudanSwaption& b) {
    std::string k;
    for (double t : b.exercise_times) k += fmt("%.17g,", t);
    k += fmt("|%.17g", b.end) + "|" + std::to_string(b.freq) + fmt("|%.17g", b.strike) + (b.payer ? "|P" : "|R") + fmt("|%.17g", b.notional);
    return k;
}

} // namespace

double trade_notional(const Trade& t) {
    return std::visit([](const auto& x) { return x.notional; }, t);
}

std::string describe(const Trade& t) {
    return std::visit(
        Overloaded{[](const trade::EuropeanSwaption& e) {
                       return fmt("%g", e.expiry) + "y" + fmt("%g", e.leg.end - e.leg.start) + "y " + (e.payer ? "payer" : "receiver") +
                              " swaption, K " + fmt("%.3f", 100.0 * e.strike) + "%";
                   },
                   [](const trade::BermudanSwaption& b) {
                       return fmt("%g", b.end) + "nc" + fmt("%g", b.exercise_times.front()) + " " + (b.payer ? "payer" : "receiver") +
                              " Bermudan, K " + fmt("%.3f", 100.0 * b.strike) + "%";
                   }},
        t);
}

// --- SABR European ---------------------------------------------------------------------------------------------------------------------------------------

double SabrEuropeanPricer::price(const Trade& trade, const MarketState& state) const {
    const auto* e = std::get_if<trade::EuropeanSwaption>(&trade);
    if (!e) bad("SabrEuropeanPricer: only European swaptions can be priced from the cube.");
    e->validate();
    const trade::LegParRate lp = trade::leg_par_rate(state.curve(), e->leg);
    const double sigma = state.cube().normal_vol(e->expiry, e->leg.end - e->leg.start, e->strike);
    return e->notional * model::bachelier_price(lp.forward, e->strike, e->expiry, sigma, lp.annuity, e->payer);
}

// --- LGM -------------------------------------------------------------------------------------------------------------------------------------------------

LgmBermudanPricer::LgmBermudanPricer(LgmPricerOptions options, Recalibrate recalibrate, std::shared_ptr<const MarketState> base)
    : options_(std::move(options)), recalibrate_(recalibrate), base_(std::move(base)) {
    if (recalibrate_ == Recalibrate::No && !base_) bad("LgmBermudanPricer: Recalibrate::No needs a base market state.");
}

calib::LgmCalibrationResult LgmBermudanPricer::calibration(const Trade& trade, const MarketState& state) const {
    const MarketState& cs = recalibrate_ == Recalibrate::Yes ? state : *base_;
    calib::LgmCalibrationResult r = std::visit(
        Overloaded{[&](const trade::EuropeanSwaption& e) {
                       return calib::calibrate_lgm_strip(cs.curve(), cs.cube(), std::span<const trade::EuropeanSwaption>(&e, 1), options_.kappa, options_.mode);
                   },
                   [&](const trade::BermudanSwaption& b) { return calib::calibrate_lgm(cs.curve(), cs.cube(), b, options_.kappa, options_.mode); }},
        trade);
    if (recalibrate_ == Recalibrate::No) // the base zeta on the scenario's curve
        r.model = model::LgmModel(state.curve(), options_.kappa, r.model.knots(), r.model.zeta_values());
    return r;
}

model::LgmModel LgmBermudanPricer::model_for(const Trade& trade, const MarketState& state) const { return calibration(trade, state).model; }

double LgmBermudanPricer::price(const Trade& trade, const MarketState& state) const {
    const model::LgmModel m = model_for(trade, state);
    return std::visit(Overloaded{[&](const trade::EuropeanSwaption& e) { return model::lgm_european_price(m, e); },
                                 [&](const trade::BermudanSwaption& b) { return model::lgm_bermudan_price(m, b, options_.grid).price; }},
                      trade);
}

std::shared_ptr<const BookPricer> LgmBermudanPricer::held_variant(const MarketState& base) const {
    return std::make_shared<LgmBermudanPricer>(options_, Recalibrate::No, std::make_shared<const MarketState>(base));
}

// --- Cheyette --------------------------------------------------------------------------------------------------------------------------------------------

CheyetteBermudanPricer::CheyetteBermudanPricer(const MarketState& base, CheyettePricerOptions options)
    : base_(std::make_shared<const MarketState>(base)), options_(std::move(options)) {
    if (options_.n_regression == 0 || options_.n_pricing == 0 || options_.n_rule_pricing == 0)
        bad("CheyetteBermudanPricer: path counts must be > 0.");
    if (options_.pricing_replicates == 0 || options_.n_pricing % options_.pricing_replicates != 0)
        bad("CheyetteBermudanPricer: pricing_replicates must divide n_pricing.");
    if (!(options_.steps_per_year > 0.0)) bad("CheyetteBermudanPricer: steps_per_year must be > 0.");
    options_.basis.validate();
}

std::shared_ptr<const CheyetteBermudanPricer::Frozen> CheyetteBermudanPricer::frozen(const trade::BermudanSwaption& b) const {
    b.validate();
    const std::string key = bermudan_key(b);
    const std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = cache_.find(key); it != cache_.end()) return it->second;

    model::CheyetteParams params;
    if (options_.fixed_params) {
        params = *options_.fixed_params;
    } else {
        params = calib::calibrate_cheyette(base_->curve(), base_->cube(), b, options_.calib).model.params();
    }
    const model::CheyetteModel base_model(base_->curve(), params);

    mc::CheyetteSimOptions so;
    so.rng = mc::RngKind::Sobol;
    so.steps_per_year = options_.steps_per_year;
    so.n_threads = options_.n_threads;
    const mc::CheyetteGenerator gen(base_model, so);
    const auto regression = gen.simulate(b.exercise_times, options_.n_regression, options_.regression_seed);
    const auto pricing = gen.simulate(b.exercise_times, options_.n_rule_pricing, options_.pricing_seed);
    mc::LsmOptions lo;
    lo.basis = options_.basis;
    const mc::LsmResult res = mc::lsm_price(b, *regression, *pricing, lo);

    auto fz = std::make_shared<Frozen>(Frozen{params, res.rule, params.b});
    cache_.emplace(key, fz);
    return fz;
}

model::CheyetteModel CheyetteBermudanPricer::model_for(const trade::BermudanSwaption& b, const Frozen& fz, const MarketState& state) const {
    if (options_.fixed_params) return model::CheyetteModel(state.curve(), *options_.fixed_params);
    if (options_.recalibrate == Recalibrate::No) return model::CheyetteModel(state.curve(), fz.params);
    calib::CheyetteCalibOptions co = options_.calib;
    if (!options_.refit_skew) {
        co.mode = calib::CheyetteCalibMode::FixedSkew;
        co.fixed_b = fz.base_b;
    }
    return calib::calibrate_cheyette(state.curve(), state.cube(), b, co).model;
}

PriceEstimate CheyetteBermudanPricer::estimate(const Trade& trade, const MarketState& state) const {
    const auto* b = std::get_if<trade::BermudanSwaption>(&trade);
    if (!b) bad("CheyetteBermudanPricer: only Bermudan swaptions are priced by Longstaff-Schwartz.");
    const std::shared_ptr<const Frozen> fz = frozen(*b);
    const model::CheyetteModel model = model_for(*b, *fz, state);

    mc::CheyetteSimOptions so;
    so.rng = mc::RngKind::Sobol;
    so.steps_per_year = options_.steps_per_year;
    so.n_threads = options_.n_threads;
    so.rqmc_replicates = options_.pricing_replicates;
    const mc::CheyetteGenerator gen(model, so);
    const auto paths = gen.simulate(b->exercise_times, options_.n_pricing, options_.pricing_seed);
    const std::vector<double> cf = fz->rule.cash_flows(*paths);

    PriceEstimate out;
    const std::size_t g = cf.size() / options_.pricing_replicates;
    for (std::size_t r = 0; r < options_.pricing_replicates; ++r) {
        double s = 0.0;
        for (std::size_t p = r * g; p < (r + 1) * g; ++p) s += cf[p];
        out.replicates.push_back(s / static_cast<double>(g));
    }
    const mc::MeanSe ms = mc::mean_and_se(cf, options_.pricing_replicates);
    out.price = ms.mean;
    // one replicate = one scrambled Sobol set: its path-level s.e. is not a valid error, there is no spread between replicates to measure
    out.se = options_.pricing_replicates < 2 ? std::nan("") : ms.se;
    return out;
}

} // namespace rvx::risk
