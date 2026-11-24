#pragma once
// Shared by the Phase 5 risk tests: the fixture market state (sample par curve + the 24 calibrated fixture smiles), a small noise-free SABR cube with
// beta = 0.5 (the fixture cube has beta = 0, where the SABR backbone does not move the ATM vol), and trade builders.
#include "rvx/curve/discount_curve.hpp"
#include "rvx/market/market_data.hpp"
#include "rvx/risk/market_state.hpp"
#include "rvx/risk/pricer.hpp"
#include "rvx/risk/risk_engine.hpp"
#include "rvx/trade/swaption.hpp"
#include "rvx/vol/sabr.hpp"
#include "rvx/vol/sabr_cube.hpp"

#include "sabr_test_support.hpp"
#include "test_helpers.hpp"

#include <bit>
#include <cstdint>
#include <vector>

namespace rvx::test {

inline market::ParCurveQuotes sample_par() { return market::load_par_curve_csv(RVX_MARKET_DIR "/sample_par_curve.csv"); }

// The fixture state, StickyAtm dynamics (built once; MarketState is a value type, tests copy / bump it).
inline const risk::MarketState& fixture_state() {
    static const risk::MarketState s(sample_par(), calibrate_fixture(sample_curve()));
    return s;
}

// Noise-free normal-SABR-like cube with beta = 0.5 on the sample curve: expiries {1, 5, 10} x tenors {2, 5, 10}; ATM normal vol 100 bp down to ~85 bp, rho from
// -0.35 to -0.15, nu from 0.30 to 0.50 (alpha ATM-exact for the cell's curve forward). Every cell is an exact SABR smile, so a StickyStrike refit can match it.
inline std::vector<vol::SabrCubeCell> beta_half_cells(const curve::DiscountCurve& curve) {
    const std::vector<double> es{1.0, 5.0, 10.0}, ts{2.0, 5.0, 10.0};
    std::vector<vol::SabrCubeCell> cells;
    for (std::size_t i = 0; i < es.size(); ++i)
        for (std::size_t j = 0; j < ts.size(); ++j) {
            const double F = vol::swap_forward_annuity(curve, es[i], ts[j]).forward;
            const double atm = 0.0100 - 0.0003 * static_cast<double>(i) - 0.0004 * static_cast<double>(j) + 0.00005 * static_cast<double>(i * j);
            const double rho = -0.35 + 0.05 * static_cast<double>(i) + 0.02 * static_cast<double>(j);
            const double nu = 0.30 + 0.06 * static_cast<double>(i) + 0.04 * static_cast<double>(j);
            vol::SabrParams p{0.0, 0.5, rho, nu, 0.0};
            p.alpha = vol::sabr_atm_alpha(F, es[i], atm, p.beta, p.rho, p.nu, p.shift);
            cells.push_back({es[i], ts[j], p, F, calib::CalibrationStatus::Converged});
        }
    return cells;
}

inline risk::MarketState beta_half_state(risk::SmileDynamics d = risk::SmileDynamics::StickyAtm) {
    return risk::MarketState(sample_par(), beta_half_cells(sample_curve()), d);
}

// European swaption struck at (the leg's curve forward + offset).
inline trade::EuropeanSwaption european(const curve::DiscountCurve& c, double expiry, double tenor, double offset, bool payer, double notional = 1e8) {
    trade::EuropeanSwaption e;
    e.expiry = expiry;
    e.leg = trade::FixedLeg{expiry, expiry + tenor, 1};
    e.strike = trade::leg_par_rate(c, e.leg).forward + offset;
    e.payer = payer;
    e.notional = notional;
    return e;
}

inline trade::BermudanSwaption bermudan_nc(const curve::DiscountCurve& c, double end, double lockout, double offset, bool payer, double notional = 1e8) {
    const double atm = trade::leg_par_rate(c, trade::FixedLeg{lockout, end, 1}).forward;
    return trade::make_bermudan_nc(end, lockout, 1, atm + offset, payer, notional);
}

inline bool same_bits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

inline bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!same_bits(a[i], b[i])) return false;
    return true;
}

// Every numeric field of two TradeRisk records is bit-identical.
inline bool same_bits(const risk::TradeRisk& a, const risk::TradeRisk& b) {
    bool ok = a.id == b.id && same_bits(a.price, b.price) && same_bits(a.price_se, b.price_se) && same_bits(a.dv01, b.dv01) &&
              same_bits(a.dv01_parallel, b.dv01_parallel) && same_bits(a.dv01_parallel_se, b.dv01_parallel_se) && same_bits(a.dv01_bucket_sum, b.dv01_bucket_sum) &&
              same_bits(a.dv01_sum_minus_parallel, b.dv01_sum_minus_parallel) && same_bits(a.gamma, b.gamma) && same_bits(a.gamma_se, b.gamma_se) &&
              same_bits(a.vega, b.vega) && same_bits(a.rho_risk, b.rho_risk) && same_bits(a.nu_risk, b.nu_risk) && same_bits(a.vega_parallel, b.vega_parallel) &&
              same_bits(a.vega_parallel_se, b.vega_parallel_se) && same_bits(a.vega_bucket_sum, b.vega_bucket_sum) &&
              same_bits(a.vega_sum_minus_parallel, b.vega_sum_minus_parallel) && same_bits(a.rho_sum, b.rho_sum) && same_bits(a.nu_sum, b.nu_sum) &&
              a.has_held == b.has_held && same_bits(a.dv01_held, b.dv01_held) && same_bits(a.dv01_parallel_held, b.dv01_parallel_held) &&
              same_bits(a.dv01_bucket_sum_held, b.dv01_bucket_sum_held) && same_bits(a.gamma_held, b.gamma_held) &&
              a.dynamics_delta.size() == b.dynamics_delta.size();
    for (std::size_t k = 0; ok && k < a.dynamics_delta.size(); ++k) ok = same_bits(a.dynamics_delta[k].delta, b.dynamics_delta[k].delta);
    return ok;
}

} // namespace rvx::test
