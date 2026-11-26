"""DTCC swaption pipeline (rvx copy) on the synthetic fixture fixtures/dtcc_sample.csv.

The fixture has the real file's 110 column names, synthetic numbers and deliberately bad rows. No
network: the curve is a flat continuously compounded 4% curve defined here. The companion project skipped the
tests that needed the compiled _ccr module; the stdlib STDLIB helpers (act365f, Bachelier price and
implied vol) replace it, so every test runs.
"""
import argparse
import csv
import datetime as dt
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rvx_download as dl  # noqa: E402
import rvx_dtcc_swaptions as ds  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "dtcc_sample.csv"
TRADE_DATE = dt.date(2026, 3, 2)
RATE = 0.04

MKT = ds.STDLIB


class FlatCurve:
    def df(self, t):
        return math.exp(-RATE * t)


def flat_provider(d):
    return ds.CurveInfo(FlatCurve(), d, 60.0)


def run_fixture(**kw):
    rows = ds.read_rows(FIXTURE)
    return ds.process(MKT, rows, flat_provider, min_exec=dt.date(2026, 2, 27), max_exec=TRADE_DATE,
                      log=lambda *_: None, **kw)


def bachelier_call(F, K, sigma, T, A):
    s = sigma * math.sqrt(T)
    d = (F - K) / s
    Phi = 0.5 * (1.0 + math.erf(d / math.sqrt(2.0)))
    phi = math.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
    return A * ((F - K) * Phi + s * phi)


def bisect_vol(price, F, K, T, A, payer):
    """Independent implied normal vol: bisection on the closed form (put via parity)."""
    def f(sig):
        c = bachelier_call(F, K, sig, T, A)
        return (c if payer else c - A * (F - K)) - price
    lo, hi = 1e-8, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


class Parsing(unittest.TestCase):
    def test_amounts(self):
        self.assertEqual(ds.parse_amount("1,025,000"), (1025000.0, False))
        self.assertEqual(ds.parse_amount("250,000,000+"), (250e6, True))
        with self.assertRaises(ValueError):
            ds.parse_amount("")
        with self.assertRaises(ValueError):
            ds.parse_amount("abc")

    def test_strike_notations(self):
        self.assertAlmostEqual(ds.strike_to_decimal("0.0451", "3"), 0.0451)
        self.assertAlmostEqual(ds.strike_to_decimal("0.0451", ""), 0.0451)
        self.assertAlmostEqual(ds.strike_to_decimal("4.51", "2"), 0.0451)
        self.assertAlmostEqual(ds.strike_to_decimal("451", "4"), 0.0451)
        with self.assertRaises(ds.Drop):
            ds.strike_to_decimal("45", "1")
        with self.assertRaises(ValueError):
            ds.strike_to_decimal("", "3")

    def test_option_type(self):
        base = {ds.C_OPT_TYPE: "", ds.C_FISN: "NA/O Opt Epn OIS USD"}
        self.assertIsNone(ds.option_type_of(base))
        self.assertEqual(ds.option_type_of({**base, ds.C_OPT_TYPE: "CALL"}), "payer")
        self.assertEqual(ds.option_type_of({**base, ds.C_OPT_TYPE: "PUTO"}), "receiver")
        self.assertEqual(ds.option_type_of({**base, ds.C_OPT_TYPE: "PUT"}), "receiver")
        self.assertIsNone(ds.option_type_of({**base, ds.C_OPT_TYPE: "STRADDLE"}))
        self.assertEqual(ds.option_type_of({**base, ds.C_FISN: "NA/O Call Epn OIS USD"}), "payer")
        self.assertEqual(ds.option_type_of({**base, ds.C_FISN: "NA/O P Epn OIS USD"}), "receiver")

    def test_tenor_rounding(self):
        self.assertEqual(ds.tenor_years(9.97), (10.0, 10))
        self.assertEqual(ds.tenor_years(5.04), (5.0, 5))
        self.assertEqual(ds.tenor_years(5.3), (5.3, 5))

    def test_premium_normalisation(self):
        row = {ds.C_PREMIUM: "1,500,000", ds.C_PREMIUM_CCY: "USD", ds.C_PRICE: "", ds.C_PRICE_NOTATION: ""}
        v, fwd, kind = ds.premium_per_notional(row, 100e6, TRADE_DATE, None)
        self.assertEqual((v, fwd, kind), (0.015, False, "cash_amount"))
        for notation, text, kind, expect in (("4", "150", "quote_bp", 0.015), ("2", "1.5", "quote_percent", 0.015),
                                             ("3", "0.015", "quote_decimal", 0.015)):
            r = {**row, ds.C_PREMIUM: "", ds.C_PRICE: text, ds.C_PRICE_NOTATION: notation}
            v, fwd, k = ds.premium_per_notional(r, 100e6, TRADE_DATE, None)
            self.assertAlmostEqual(v, expect)
            self.assertEqual(k, kind)
        with self.assertRaises(ds.Drop):  # not USD
            ds.premium_per_notional({**row, ds.C_PREMIUM_CCY: "EUR"}, 100e6, TRADE_DATE, None)
        with self.assertRaises(ds.Drop):  # 30% of notional
            ds.premium_per_notional({**row, ds.C_PREMIUM: "30,000,000"}, 100e6, TRADE_DATE, None)
        with self.assertRaises(ds.Drop):  # zero
            ds.premium_per_notional({**row, ds.C_PREMIUM: "0"}, 100e6, TRADE_DATE, None)

    def test_forward_premium_is_discounted(self):
        col = ds.PREMIUM_DATE_COLUMNS[0]
        row = {ds.C_PREMIUM: "1,500,000", ds.C_PREMIUM_CCY: "USD", ds.C_PRICE: "", ds.C_PRICE_NOTATION: ""}
        pay = TRADE_DATE + dt.timedelta(days=30)
        v, fwd, _ = ds.premium_per_notional({**row, col: pay.isoformat()}, 100e6, TRADE_DATE, lambda d: 0.99)
        self.assertTrue(fwd)
        self.assertAlmostEqual(v, 0.015 * 0.99)
        near = (TRADE_DATE + dt.timedelta(days=7)).isoformat()  # within the 7-day spot window
        v, fwd, _ = ds.premium_per_notional({**row, col: near}, 100e6, TRADE_DATE, lambda d: 0.99)
        self.assertFalse(fwd)
        self.assertAlmostEqual(v, 0.015)


class Bucketing(unittest.TestCase):
    def test_weighted_median_hand_examples(self):
        # total weight 4, half = 2: cumulative 1, 2 -> the 2nd value (smallest with cum >= 50%)
        self.assertEqual(ds.weighted_median([30, 10, 20, 40], [1, 1, 1, 1]), 20)
        # ties: two trades at 20 carry 2 of 3 -> 20
        self.assertEqual(ds.weighted_median([20, 20, 50], [1, 1, 1]), 20)
        # exactly 50% on the lower value -> the lower value is taken
        self.assertEqual(ds.weighted_median([10, 20], [1, 1]), 10)
        # notional weights: 30 carries 3 of 5
        self.assertEqual(ds.weighted_median([10, 20, 30], [1, 1, 3]), 30)
        # single trade
        self.assertEqual(ds.weighted_median([77.5], [123.0]), 77.5)
        # unsorted input, heavy weight on the lowest value
        self.assertEqual(ds.weighted_median([90, 60, 70], [1, 10, 1]), 60)
        with self.assertRaises(ValueError):
            ds.weighted_median([], [])

    def test_bucket_assignment(self):
        eb = ds.assign_expiry_bucket
        self.assertEqual(eb(1.1), 1)
        self.assertEqual(eb(1.25), 1)       # |0.25| <= max(min(0.25, 1/3), 0.15)
        self.assertIsNone(eb(1.4))          # between 1 and 2 but not within tolerance of either
        self.assertEqual(eb(2.5 - 0.3), 2)  # 0.3 <= 0.3 (0.15 * 2)
        self.assertEqual(eb(10.9), 10)      # 1.5 = 0.15 * 10
        self.assertIsNone(eb(12.0))
        # short expiries: 3m bucket +-1m, 6m bucket +-2m, nothing between 8m and 9m
        self.assertEqual(eb(0.24), 0.25)    # a 3m swaption traded a few days ago
        self.assertEqual(eb(0.17), 0.25)    # |0.08| <= 1/12
        self.assertIsNone(eb(0.15))         # 0.1 > 1/12 (and further from 0.5)
        self.assertEqual(eb(0.36), 0.5)     # inside the 6m window (0.14 <= 1/6), outside 3m (0.11 > 1/12)
        self.assertEqual(eb(0.5), 0.5)
        self.assertEqual(eb(0.66), 0.5)     # 0.16 <= 1/6
        self.assertIsNone(eb(0.70))         # 0.20 > 1/6 from 6m, 0.30 > 0.25 from 1y
        self.assertEqual(eb(0.76), 1)       # 0.24 <= 0.25
        # the tolerance windows of adjacent buckets never overlap
        bs = ds.EXPIRY_BUCKETS
        for lo, hi in zip(bs, bs[1:]):
            self.assertLessEqual(lo + ds.expiry_tolerance(lo), hi - ds.expiry_tolerance(hi) + 1e-12)
        tb = lambda x: ds.assign_bucket(x, ds.TENOR_BUCKETS, 0.5, 0.0)  # noqa: E731
        self.assertEqual(tb(4.6), 5)
        self.assertIsNone(tb(3.5 + 0.2))  # 3.7: 1.3 from 5, 1.7 from 2 -> dropped
        self.assertEqual(tb(10.4), 10)

    def test_grid_and_empty_bucket(self):
        def tr(e, n, vol, notional):
            return {"expiry_bucket": e, "tenor_bucket": n, "normal_vol_bp": vol, "notional": notional}
        trades = [tr(1, 10, 100.0, 1.0), tr(1, 10, 120.0, 1.0), tr(1, 10, 140.0, 3.0), tr(5, 2, 90.0, 5.0),
                  {"expiry_bucket": None, "tenor_bucket": 5, "normal_vol_bp": 1.0, "notional": 1.0}]
        grid = ds.bucket_grid(trades)
        self.assertEqual(len(grid), 32)
        cell = {(e, n): (m, c, nt) for e, n, m, c, nt in grid}
        self.assertEqual(cell[(1, 10)], (140.0, 3, 5.0))
        self.assertEqual(cell[(5, 2)], (90.0, 1, 5.0))
        self.assertEqual(cell[(2, 2)], (None, 0, 0))
        self.assertEqual(sum(1 for m, _, _ in cell.values() if m is not None), 2)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "grid.csv"
            ds.write_grid(p, grid)
            lines = p.read_text().splitlines()
        self.assertEqual(lines[0], "expiry_years,tenor_years,normal_vol_bp,count")
        self.assertEqual(len(lines), 33)  # header + 32 cells
        self.assertIn("1,10,140.0000,3", lines)
        self.assertIn("2,2,,0", lines)

    def test_svg_written(self):
        grid = ds.bucket_grid([{"expiry_bucket": 2, "tenor_bucket": 5, "normal_vol_bp": 100.0, "notional": 1.0}])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.svg"
            ds.write_svg(p, grid, "t")
            text = p.read_text()
        self.assertTrue(text.startswith("<svg") and text.rstrip().endswith("</svg>"))
        self.assertEqual(text.count("<circle"), 1 + 4)  # one data dot + four legend dots


class FixturePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = run_fixture()
        cls.by_id = {t["dissem_id"]: t for t in cls.res["priced"]}

    def test_only_valid_rows_survive(self):
        self.assertEqual(set(self.by_id), {"1001", "1002", "1003", "1004", "3002"})

    def test_step_counts(self):
        steps = {s[0].split()[0]: s for s in self.res["report"].steps}
        self.assertEqual((steps["0"][1], steps["0"][2]), (16, 16))
        self.assertEqual(steps["a"][2], 13)   # EUR, CME Term and Bermudan rows leave
        self.assertEqual(steps["b"][2], 9)    # EROR + its original (2), CORR's original, TERM row leave
        self.assertEqual(steps["c"][2], 8)    # package leg
        self.assertEqual(steps["d"][2], 7)    # missing premium
        self.assertEqual(steps["e"][2], 6)    # premium 30% of notional
        self.assertEqual(steps["f"][2], 5)    # unknown option type
        self.assertEqual(steps["g"][2], 5)
        for s in self.res["report"].steps:
            self.assertGreaterEqual(s[1], s[2])

    def test_eror_and_original_removed_corr_replaces_original(self):
        self.assertNotIn("2001", self.by_id)
        self.assertNotIn("2002", self.by_id)
        self.assertNotIn("3001", self.by_id)
        t = self.by_id["3002"]
        self.assertEqual(t["action"], "CORR")
        self.assertAlmostEqual(t["price"], 0.025)

    def test_termination_row_does_not_drop_original_trade(self):
        self.assertIn("1001", self.by_id)
        self.assertNotIn("4007", self.by_id)

    def test_normalised_fields(self):
        b = self.by_id
        self.assertAlmostEqual(b["1001"]["price"], 0.03)
        self.assertEqual(b["1001"]["option_type"], "payer")
        self.assertEqual(b["1002"]["option_type"], "receiver")
        self.assertAlmostEqual(b["1002"]["strike"], 0.0425)       # percent notation
        self.assertAlmostEqual(b["1003"]["strike"], 0.04)         # bp notation
        self.assertAlmostEqual(b["1003"]["price"], 0.012)         # premium quoted in bp
        self.assertEqual(b["1003"]["premium_kind"], "quote_bp")
        self.assertTrue(b["1004"]["capped"])
        self.assertEqual(b["1004"]["notional"], 250e6)
        self.assertFalse(b["1001"]["capped"])
        self.assertAlmostEqual(b["1001"]["tenor"], 10.0)
        self.assertAlmostEqual(b["1003"]["tenor"], 5.0)
        self.assertEqual(b["1001"]["settlement"], "unknown")  # Delivery Type empty in the fixture

    def test_implied_vol_matches_hand_computation(self):
        t = self.by_id["1001"]
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        self.assertAlmostEqual(t["T_e"], T, places=14)
        A = sum(math.exp(-RATE * (T + i)) for i in range(1, 11))
        F = (math.exp(-RATE * T) - math.exp(-RATE * (T + 10))) / A
        self.assertAlmostEqual(t["annuity"], A, places=12)
        self.assertAlmostEqual(t["forward"], F, places=14)
        vol = bisect_vol(0.03, F, 0.04, T, A, payer=True)
        self.assertAlmostEqual(t["normal_vol_bp"], vol * 1e4, delta=1e-6)
        self.assertTrue(50.0 < t["normal_vol_bp"] < 200.0)

    def test_receiver_implied_vol_matches_hand_computation(self):
        t = self.by_id["1002"]
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        A = sum(math.exp(-RATE * (T + i)) for i in range(1, 11))
        F = (math.exp(-RATE * T) - math.exp(-RATE * (T + 10))) / A
        vol = bisect_vol(0.02, F, 0.0425, T, A, payer=False)
        self.assertAlmostEqual(t["normal_vol_bp"], vol * 1e4, delta=1e-6)

    def test_buckets_and_weighted_median(self):
        cells = {(e, n): (m, c) for e, n, m, c, _ in self.res["grid"]}
        # 1001, 1002, 3002 are 1y10y; 1003 is 1y5y; 1004 is 2y5y (all within 25 bp of F = 4.08%)
        self.assertEqual(cells[(1, 10)][1], 3)
        self.assertEqual(cells[(1, 5)][1], 1)
        self.assertEqual(cells[(2, 5)][1], 1)
        vols = sorted(self.by_id[i]["normal_vol_bp"] for i in ("1001", "1002", "3002"))
        # equal 100m notionals: weighted median = 2nd of 3 sorted vols
        self.assertAlmostEqual(cells[(1, 10)][0], vols[1])
        self.assertIsNone(cells[(3, 2)][0])
        self.assertEqual(cells[(3, 2)][1], 0)

    def test_atm_filter(self):
        narrow = run_fixture(atm_bp=1.0)
        self.assertLess(len(narrow["kept"]), len(self.res["kept"]))

    def test_intrinsic_check_reports_both_mappings(self):
        out = self.res["intrinsic"]
        self.assertEqual(set(out), {"CALL=payer (decided)", "CALL=receiver (swapped)"})
        for n_itm, n_below in out.values():
            self.assertLessEqual(n_below, n_itm)


def make_row(ident, *, orig="", action="NEWT", event="TRAD", call=True, premium="3,000,000", strike="0.04",
             notional="100,000,000"):
    """A fixture-style row (copy of fixture row 1001) with the fields the lifecycle / slice / straddle tests vary."""
    r = dict(ds.read_rows(FIXTURE)[0])
    r.update({ds.C_ID: str(ident), ds.C_ORIG: str(orig), ds.C_ACTION: action, ds.C_EVENT: event,
              ds.C_FISN: "NA/O Call Epn OIS USD" if call else "NA/O P Epn OIS USD", ds.C_PREMIUM: premium,
              ds.C_STRIKE: strike, ds.C_NOTIONAL: notional})
    return r


def run_rows(rows, **kw):
    return ds.process(MKT, rows, flat_provider, min_exec=dt.date(2026, 2, 27), max_exec=TRADE_DATE,
                      log=lambda *_: None, **kw)


def step_of(res, key):
    return next(s for s in res["report"].steps if s[0].split()[0] == key)


def flat_curve_FAT(T=1.0, n=10):
    A = sum(math.exp(-RATE * (T + i)) for i in range(1, n + 1))
    F = (math.exp(-RATE * T) - math.exp(-RATE * (T + n))) / A
    return F, A


class LifecycleChains(unittest.TestCase):
    def test_corrections_of_a_novation_are_dropped(self):
        # CORR rows have an EMPTY event type: the NOVA sits on the root only
        rows = [make_row(5001, event="NOVA"), make_row(5002, orig=5001, action="CORR", event=""),
                make_row(5003, orig=5001, action="CORR", event=""), make_row(5004)]
        res = run_rows(rows)
        self.assertEqual({t["dissem_id"] for t in res["priced"]}, {"5004"})
        _, before, after, reasons = step_of(res, "b")
        self.assertEqual((before, after), (4, 1))
        lifecycle = {k: v for k, v in reasons.items() if k.startswith("lifecycle chain")}
        self.assertEqual(sum(lifecycle.values()), 3)
        self.assertIn("NOVA", next(iter(lifecycle)))

    def test_ordinary_correction_chain_is_kept(self):
        rows = [make_row(5101), make_row(5102, orig=5101, action="CORR", event="", premium="2,500,000")]
        res = run_rows(rows)
        self.assertEqual({t["dissem_id"] for t in res["priced"]}, {"5102"})


class SliceCollapse(unittest.TestCase):
    def test_identical_slices_become_one_trade(self):
        rows = [make_row(6001, notional="50,000,000", premium="1,500,000"),
                make_row(6002, notional="30,000,000", premium="900,000"),
                make_row(6003, notional="20,000,000", premium="600,000"),
                make_row(6004, premium="2,000,000")]   # different premium per notional: stays separate
        res = run_rows(rows)
        self.assertEqual(len(res["priced"]), 2)
        merged = next(t for t in res["priced"] if t["dissem_id"] == "6001")
        self.assertEqual(merged["notional"], 100e6)
        self.assertEqual(merged["n_rows"], 3)
        _, before, after, reasons = step_of(res, "g2")
        self.assertEqual((before, after), (4, 2))
        self.assertEqual(sum(reasons.values()), 2)
        self.assertEqual(res["slices_collapsed"], 2)
        cell = {(e, n): (m, c, nt) for e, n, m, c, nt in res["grid"]}[(1, 10)]
        self.assertEqual(cell[1], 2)          # two trades, not four rows
        self.assertEqual(cell[2], 200e6)      # weighted by the summed notionals

    def test_slices_are_weighted_by_summed_notional(self):
        slices = [make_row(6101 + i, notional="50,000,000", premium="1,500,000") for i in range(3)]
        other = make_row(6110, notional="100,000,000", premium="2,000,000")
        res = run_rows(slices + [other])
        vols = sorted(t["normal_vol_bp"] for t in res["priced"])
        cell = {(e, n): m for e, n, m, c, nt in res["grid"]}[(1, 10)]
        self.assertAlmostEqual(cell, vols[1])  # the 150m slice-trade (3% premium = higher vol) holds 60% of the weight


class Straddles(unittest.TestCase):
    K = 0.043
    SIGMA_BP = 90.0

    def leg_premium(self, notional=100e6):
        """Cash premium of ONE leg of a straddle priced at SIGMA_BP (half of payer + receiver)."""
        F, A = flat_curve_FAT()
        call = bachelier_call(F, self.K, self.SIGMA_BP * 1e-4, 1.0, A)
        total = 2.0 * call - A * (F - self.K)
        return f"{0.5 * total * notional:.2f}"

    def test_pair_is_one_straddle_with_recovered_vol(self):
        prem = self.leg_premium()
        rows = [make_row(7001, call=True, premium=prem, strike="0.043"),
                make_row(7002, call=False, premium=prem, strike="0.043")]
        res = run_rows(rows)
        self.assertEqual(len(res["priced"]), 1)
        t = res["priced"][0]
        self.assertEqual(t["option_type"], "STRADDLE")
        self.assertEqual(t["notional"], 100e6)
        self.assertAlmostEqual(t["normal_vol_bp"], self.SIGMA_BP, delta=1e-6)
        self.assertEqual(res["straddle_pairs"], 1)
        _, before, after, reasons = step_of(res, "g3")
        self.assertEqual((before, after), (2, 1))
        cell = {(e, n): (m, c) for e, n, m, c, _ in res["grid"]}[(1, 10)]
        self.assertEqual(cell[1], 1)
        self.assertAlmostEqual(cell[0], self.SIGMA_BP, delta=1e-6)

    def test_pairing_runs_after_slice_collapse(self):
        prem = self.leg_premium(50e6)
        rows = [make_row(7101, call=True, premium=prem, strike="0.043", notional="50,000,000"),
                make_row(7102, call=True, premium=prem, strike="0.043", notional="50,000,000"),
                make_row(7103, call=False, premium=prem, strike="0.043", notional="50,000,000"),
                make_row(7104, call=False, premium=prem, strike="0.043", notional="50,000,000")]
        res = run_rows(rows)
        self.assertEqual(len(res["priced"]), 1)
        t = res["priced"][0]
        self.assertEqual((t["option_type"], t["notional"], t["n_rows"]), ("STRADDLE", 100e6, 4))
        self.assertAlmostEqual(t["normal_vol_bp"], self.SIGMA_BP, delta=1e-6)

    def test_pair_with_itm_leg_below_intrinsic_is_still_paired(self):
        # 100 bp in-the-money for the payer: half the straddle premium is BELOW the payer's intrinsic
        # A (F - K), so a per-leg vol inversion fails. Pairing must happen before that failure drops
        # the leg; otherwise the receiver leg would survive alone priced at half a straddle.
        F, A = flat_curve_FAT()
        K = F - 0.01
        call = bachelier_call(F, K, self.SIGMA_BP * 1e-4, 1.0, A)
        leg = 0.5 * (2.0 * call - A * (F - K))
        self.assertLess(leg, A * (F - K))  # the premise: the ITM leg alone is below intrinsic
        prem = f"{leg * 100e6:.2f}"
        k = f"{K:.8f}"
        rows = [make_row(7401, call=True, premium=prem, strike=k), make_row(7402, call=False, premium=prem, strike=k)]
        res = run_rows(rows)
        self.assertEqual(res["straddle_pairs"], 1)
        self.assertEqual([t["option_type"] for t in res["priced"]], ["STRADDLE"])
        self.assertAlmostEqual(res["priced"][0]["normal_vol_bp"], self.SIGMA_BP, delta=1e-4)  # strike rounded to 1e-8
        # the option-type check counts vanilla trades only, so the straddle leg is no violation
        self.assertEqual(res["intrinsic"]["CALL=payer (decided)"], (0, 0))

    def test_unpaired_vanilla_below_intrinsic_is_dropped_at_g4(self):
        F, A = flat_curve_FAT()
        K = F - 0.01
        prem = f"{0.5 * A * (F - K) * 100e6:.2f}"  # half of intrinsic: no vol exists
        res = run_rows([make_row(7501, call=True, premium=prem, strike=f"{K:.8f}")])
        self.assertEqual(res["priced"], [])
        _, before, after, reasons = step_of(res, "g4")
        self.assertEqual((before, after), (1, 0))
        self.assertEqual(res["intrinsic"]["CALL=payer (decided)"], (1, 1))

    def test_unequal_premium_legs_are_not_paired(self):
        rows = [make_row(7201, call=True, premium="3,000,000", strike="0.043"),
                make_row(7202, call=False, premium="2,000,000", strike="0.043")]
        res = run_rows(rows)
        self.assertEqual(res["straddle_pairs"], 0)
        self.assertEqual(sorted(t["option_type"] for t in res["priced"]), ["payer", "receiver"])

    def test_straddle_vs_vanilla_diagnostic(self):
        prem = self.leg_premium()
        rows = [make_row(7301, call=True, premium=prem, strike="0.043"),
                make_row(7302, call=False, premium=prem, strike="0.043"),
                make_row(7303, call=True, premium="2,000,000", strike="0.043")]
        res = run_rows(rows)
        diag = ds.straddle_vs_vanilla(res["kept"])
        self.assertEqual(len(diag), 1)
        e, n, sv, ns, vv, nv = diag[0]
        self.assertEqual((e, n, ns, nv), (1, 10, 1, 1))
        self.assertAlmostEqual(sv, self.SIGMA_BP, delta=1e-6)


class DoubledStraddles(unittest.TestCase):
    """Step g3b: a straddle at 1.6 .. 2.5 x the notional-weighted median vanilla vol of its cell is a doubled premium
    (a reporter that gives the FULL straddle premium on each leg) and is dropped."""
    K = 0.043

    def vanilla(self, ident, sigma_bp, notional=100e6, call=True, strike=None):
        """A vanilla row (1y x 10y cell) priced at sigma_bp."""
        F, A = flat_curve_FAT()
        K = strike if strike is not None else self.K
        c = bachelier_call(F, K, sigma_bp * 1e-4, 1.0, A)
        price = c if call else c - A * (F - K)
        return make_row(ident, call=call, premium=f"{price * notional:.2f}", strike=f"{K:.8f}",
                        notional=f"{int(notional):,}")

    def straddle_legs(self, ident, leg_sigma_bp, notional=100e6, strike=0.0431):
        """Two legs, each reporting HALF of the straddle premium at leg_sigma_bp (the normal convention); the pair
        prices at the straddle vol leg_sigma_bp. Doubling the leg premium prices the pair at about twice that vol."""
        F, A = flat_curve_FAT()
        call = bachelier_call(F, strike, leg_sigma_bp * 1e-4, 1.0, A)
        total = 2.0 * call - A * (F - strike)
        return total, [(ident, True), (ident + 1, False)], F, A, strike

    def rows_for(self, ident, premium_total, notional, strike):
        return [make_row(ident + k, call=bool(k == 0), premium=f"{0.5 * premium_total * notional:.2f}",
                         strike=f"{strike:.8f}", notional=f"{int(notional):,}") for k in (0, 1)]

    def test_doubled_straddle_is_dropped_normal_and_borderline_ones_are_kept(self):
        # reference: four vanillas at 80, 90, 100, 110 bp with equal notional (a notional-weighted median of 90 bp:
        # cumulative weight 2/4 reaches 50% at the second value)
        rows = [self.vanilla(8001 + k, s_, strike=0.0425 + 0.0001 * k) for k, s_ in enumerate((80.0, 90.0, 100.0, 110.0))]
        ref = 90.0
        # straddles at distinct strikes (pairs only match on strike): normal 95 bp (ratio 1.06), the same legs doubled
        # (the 'full premium on each leg' case, ratio about 2), and ratios 1.5 / 2.6 around the 1.6 .. 2.5 range
        total95, *_ = self.straddle_legs(8100, 95.0, strike=0.0431)
        total_dbl, *_ = self.straddle_legs(8200, 95.0, strike=0.0432)
        rows += self.rows_for(8100, total95, 100e6, 0.0431)
        rows += self.rows_for(8200, 2.0 * total_dbl, 100e6, 0.0432)          # full premium on each leg
        t150, *_ = self.straddle_legs(8300, 1.5 * ref, strike=0.0433)
        t260, *_ = self.straddle_legs(8400, 2.6 * ref, strike=0.0434)
        rows += self.rows_for(8300, t150, 100e6, 0.0433) + self.rows_for(8400, t260, 100e6, 0.0434)
        res = run_rows(rows)
        _, before, after, reasons = step_of(res, "g3b")
        self.assertEqual((before, after), (8, 7))                             # 4 vanillas + 4 straddles -> one dropped
        self.assertEqual(reasons, {"straddle_doubled": 1})
        self.assertEqual(len(res["doubled_straddles"]), 1)
        d = res["doubled_straddles"][0]
        self.assertTrue(d["straddle_doubled"])
        self.assertEqual(d["option_type"], "STRADDLE")
        self.assertAlmostEqual(d["strike"], 0.0432, delta=1e-9)
        ratio = d["normal_vol_bp"] / ref
        self.assertTrue(1.6 <= ratio <= 2.5, ratio)
        # the survivors: the 95 bp straddle (1.06), the 1.5x and the 2.6x ones
        kept_strikes = sorted(round(t["strike"], 4) for t in res["priced"] if t["option_type"] == "STRADDLE")
        self.assertEqual(kept_strikes, [0.0431, 0.0433, 0.0434])
        # switched off: nothing is dropped, no g3b step
        off = run_rows(rows, drop_doubled=False)
        self.assertEqual(len([t for t in off["priced"] if t["option_type"] == "STRADDLE"]), 4)
        self.assertFalse(any(s_[0].startswith("g3b") for s_ in off["report"].steps))
        self.assertEqual(off["doubled_straddles"], [])

    def test_cell_needs_three_vanillas_else_expiry_bucket_else_skipped(self):
        total, *_ = self.straddle_legs(8500, 190.0, strike=0.0431)           # 190 bp straddle, vanillas near 95 bp
        two = [self.vanilla(8510, 94.0, strike=0.0429), self.vanilla(8511, 96.0, strike=0.0428)]
        # two vanillas only: the 1y bucket has < 3 vanillas as well -> no reference, the straddle is kept
        res = run_rows(two + self.rows_for(8500, total, 100e6, 0.0431))
        self.assertEqual(step_of(res, "g3b")[1:3], (3, 3))
        self.assertEqual(res["doubled_straddles"], [])
        # three vanillas in the cell: reference 95 bp, ratio 2.0 -> dropped
        three = two + [self.vanilla(8512, 95.0, strike=0.0427)]
        res = run_rows(three + self.rows_for(8500, total, 100e6, 0.0431))
        self.assertEqual(step_of(res, "g3b")[1:3], (4, 3))
        self.assertEqual(len(res["doubled_straddles"]), 1)

    def test_reference_is_notional_weighted_and_uses_vanillas_only(self):
        # one large vanilla at 60 bp outweighs three small ones at 120 bp: the weighted median is 60 bp, so a 130 bp
        # straddle (ratio 2.2) is doubled; an unweighted median would be 120 bp (ratio 1.08, kept)
        rows = [self.vanilla(8601, 60.0, notional=300e6)] + [
            self.vanilla(8602 + k, 120.0, notional=50e6, strike=0.0425 + 0.0001 * k) for k in range(3)]
        total, *_ = self.straddle_legs(8700, 130.0, strike=0.0431)
        rows += self.rows_for(8700, total, 100e6, 0.0431)
        res = run_rows(rows)
        self.assertEqual(len(res["doubled_straddles"]), 1)
        ref = 60.0
        self.assertAlmostEqual(res["doubled_straddles"][0]["normal_vol_bp"] / ref, 130.0 / 60.0, delta=1e-3)


class VolBand(unittest.TestCase):
    def test_implausible_premium_is_dropped_only_with_the_band(self):
        F, A = flat_curve_FAT()
        good = [make_row(7600 + i, call=True, strike="0.043",
                         premium=f"{bachelier_call(F, 0.043, v * 1e-4, 1.0, A) * 100e6:.2f}")
                for i, v in enumerate((90.0, 100.0, 110.0))]
        # premium 15x too small for an ATM option: a ~7 bp "vol"
        bad = make_row(7699, call=True, strike="0.043",
                       premium=f"{bachelier_call(F, 0.043, 7e-4, 1.0, A) * 100e6:.2f}")
        off = run_rows(good + [bad])
        self.assertEqual(len(off["kept"]), 4)
        on = run_rows(good + [bad], vol_band=2.0)
        self.assertEqual(sorted(round(t["normal_vol_bp"]) for t in on["kept"]), [90, 100, 110])
        _, before, after, _ = step_of(on, "i2")
        self.assertEqual((before, after), (4, 3))
        cell = {(e, n): (m, c) for e, n, m, c, _ in on["grid"]}[(1, 10)]
        self.assertEqual(cell[1], 3)
        self.assertAlmostEqual(cell[0], 100.0, delta=1e-6)  # equal notionals: plain median
        with self.assertRaises(ValueError):
            run_rows(good, vol_band=0.5)


class MappingGuard(unittest.TestCase):
    def v(self, decided, swapped):
        return ds.mapping_verdict({"CALL=payer (decided)": decided, "CALL=receiver (swapped)": swapped})

    def test_clearly_better_mapping_passes_with_warning_when_noisy(self):
        stop, msg = self.v((312, 90), (446, 216))  # 20-day Nov 2026: 29% vs 48%
        self.assertFalse(stop)
        self.assertTrue(msg.startswith("WARNING"))
        self.assertEqual(self.v((147, 20), (219, 49)), (False, ""))  # 5-day: 14% vs 22%, quiet

    def test_mapping_not_clearly_better_stops(self):
        stop, msg = self.v((100, 40), (100, 50))  # 40% >= 0.75 * 50%
        self.assertTrue(stop)
        self.assertTrue(msg.startswith("STOP"))
        self.assertTrue(self.v((100, 30), (100, 10))[0])  # swapped mapping fits better: stop

    def test_no_itm_trades_is_quiet(self):
        self.assertEqual(self.v((0, 0), (0, 0)), (False, ""))


class MinCount(unittest.TestCase):
    def test_cells_below_min_count_have_no_vol_but_keep_count(self):
        def tr(e, n, vol):
            return {"expiry_bucket": e, "tenor_bucket": n, "normal_vol_bp": vol, "notional": 1.0}
        trades = [tr(1, 10, 100.0), tr(1, 10, 120.0), tr(1, 10, 140.0), tr(5, 2, 90.0)]
        cell = {(e, n): (m, c) for e, n, m, c, _ in ds.bucket_grid(trades, min_count=2)}
        self.assertEqual(cell[(1, 10)], (120.0, 3))
        self.assertEqual(cell[(5, 2)], (None, 1))
        self.assertEqual(cell[(2, 2)], (None, 0))
        default = {(e, n): m for e, n, m, _, _ in ds.bucket_grid(trades)}
        self.assertEqual(default[(5, 2)], 90.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.csv"
            ds.write_grid(p, ds.bucket_grid(trades, min_count=2))
            self.assertIn("5,2,,1", p.read_text().splitlines())


class Download(unittest.TestCase):
    def test_names_and_weekdays(self):
        self.assertEqual(ds.file_name(dt.date(2026, 11, 20)), "CFTC_CUMULATIVE_RATES_2026_11_20")
        got = list(ds.previous_weekdays(dt.date(2026, 11, 20), 5))
        self.assertEqual(got, [dt.date(2026, 11, 20), dt.date(2026, 11, 19), dt.date(2026, 11, 18),
                               dt.date(2026, 11, 17), dt.date(2026, 11, 16)])
        got = list(ds.previous_weekdays(dt.date(2026, 11, 16), 3))  # Monday: skips the weekend
        self.assertEqual(got, [dt.date(2026, 11, 16), dt.date(2026, 11, 13), dt.date(2026, 11, 12)])

    def test_url_is_allowed(self):
        self.assertTrue(ds.BASE_URL.startswith("https://pddata.dtcc.com/"))
        dl.check_url(ds.BASE_URL + ds.file_name(dt.date(2026, 11, 20)) + ".zip")


class StdlibBachelier(unittest.TestCase):
    """The stdlib replacement of ccr.bachelier_price / bachelier_implied_vol, against independent references."""

    def test_price_matches_the_reference_and_put_call_parity(self):
        F, K, T, A, sig = 0.04, 0.043, 2.0, 7.5, 0.0090
        call = ds.bachelier_price(F=F, K=K, T=T, sigma=sig, annuity=A, is_call=True)
        put = ds.bachelier_price(F=F, K=K, T=T, sigma=sig, annuity=A, is_call=False)
        self.assertAlmostEqual(call, bachelier_call(F, K, sig, T, A), places=14)
        self.assertAlmostEqual(call - put, A * (F - K), places=14)  # parity
        self.assertAlmostEqual(ds.bachelier_price(F=F, K=F, T=T, sigma=sig, annuity=A, is_call=True),
                               A * sig * math.sqrt(T) / math.sqrt(2.0 * math.pi), places=15)  # ATM closed form
        self.assertAlmostEqual(ds.bachelier_price(F=F, K=0.03, T=T, sigma=0.0, annuity=A, is_call=True), A * 0.01, places=14)

    def test_round_trip_calls_and_puts(self):
        # tolerance 1e-6 bp: the bisection stops at 1e-10 bp, but an in-the-money price carries the intrinsic
        # value, so the time value (and the vol) lose about log10(intrinsic / time value) digits of the 1e-16 price
        for T in (0.1, 1.0, 10.0):
            for sig_bp in (20.0, 90.0, 140.0):
                for off_bp in (-150.0, -40.0, 0.0, 25.0, 120.0):
                    sig, A, F = sig_bp * 1e-4, 6.0, 0.04
                    K = F + off_bp * 1e-4
                    if abs(off_bp) * 1e-4 / (sig * math.sqrt(T)) > 6.0:
                        continue  # beyond 6 standard deviations the price carries too few digits to invert
                    for payer in (True, False):
                        price = ds.bachelier_price(F=F, K=K, T=T, sigma=sig, annuity=A, is_call=payer)
                        got = ds.bachelier_implied_vol(price, F, K, T, A, payer)
                        self.assertAlmostEqual(got * 1e4, sig_bp, delta=1e-6, msg=(T, sig_bp, off_bp, payer))

    def test_agrees_with_the_independent_bisection(self):
        F, K, T, A = 0.0408, 0.0508, 1.0, 7.9
        price = bachelier_call(F, K, 0.0100, T, A)
        self.assertAlmostEqual(ds.bachelier_implied_vol(price, F, K, T, A, True), bisect_vol(price, F, K, T, A, True), delta=1e-12)

    def test_below_intrinsic_atm_and_invalid_inputs(self):
        F, K, T, A = 0.0408, 0.0308, 1.0, 7.9
        intrinsic = A * (F - K)
        self.assertTrue(math.isnan(ds.bachelier_implied_vol(0.5 * intrinsic, F, K, T, A, True)))
        self.assertEqual(ds.bachelier_implied_vol(intrinsic, F, K, T, A, True), 0.0)
        self.assertTrue(math.isnan(ds.bachelier_implied_vol(0.01, F, K, 0.0, A, True)))
        self.assertTrue(math.isnan(ds.bachelier_implied_vol(0.01, F, K, T, -1.0, True)))
        self.assertTrue(math.isnan(ds.bachelier_implied_vol(float("nan"), F, K, T, A, True)))
        # at the money: sigma = price sqrt(2 pi) / (A sqrt(T))
        self.assertAlmostEqual(ds.bachelier_implied_vol(0.02, F, F, 4.0, A, True),
                               0.02 / A * math.sqrt(2.0 * math.pi) / 2.0, places=15)


class AllMoneynessStage(unittest.TestCase):
    """Steps h2 / i3 / i2 of --max-moneyness-bp on hand-built rows (flat 4% curve, 1y10y forward ~ 4.08%)."""

    def payer_row(self, ident, off_bp, vol_bp, expiry=None, notional="100,000,000"):
        """Payer at strike = forward + off_bp, priced at vol_bp on the row's own expiry / tenor (the pipeline's)."""
        expiry_date = dt.date.fromisoformat(expiry) if expiry else dt.date(2027, 3, 2)
        T = (expiry_date - TRADE_DATE).days / 365.0
        n = ds.tenor_years((dt.date(2037, 3, 2) - expiry_date).days / 365.0)[1]
        A, F = ds.annuity_forward(FlatCurve(), T, n)
        K = F + off_bp * 1e-4
        prem = bachelier_call(F, K, vol_bp * 1e-4, T, A) * float(notional.rstrip("+").replace(",", ""))
        r = make_row(ident, call=True, strike=f"{K:.8f}", premium=f"{prem:.2f}", notional=notional)
        r[ds.C_EXPIRY] = expiry_date.isoformat()
        return r

    def test_all_moneyness_is_kept_up_to_the_limit_and_offgrid_trades_are_tagged_not_dropped(self):
        rows = [self.payer_row(8001, 22.0, 100.0),
                self.payer_row(8002, 100.0, 100.0),
                self.payer_row(8003, -88.0, 100.0),    # in the money
                self.payer_row(8004, 292.0, 100.0),    # beyond the 200 bp window
                self.payer_row(8005, 10.0, 100.0, expiry="2026-03-30")]  # 28 days: in no expiry window
        res = run_rows(rows, max_moneyness_bp=200.0, vol_band=2.0)
        _, before, after, reasons = step_of(res, "h2")
        self.assertEqual((before, after), (5, 4))
        self.assertEqual(reasons, {"too far from the forward": 1})
        self.assertEqual({t["dissem_id"] for t in res["kept"]}, {"8001", "8002", "8003", "8005"})
        by_id = {t["dissem_id"]: t for t in res["kept"]}
        self.assertEqual((by_id["8001"]["expiry_bucket"], by_id["8001"]["tenor_bucket"]), (1, 10))
        self.assertIsNone(by_id["8005"]["expiry_bucket"])  # unassigned, still in the file
        self.assertAlmostEqual(by_id["8005"]["T_e"], 28.0 / 365.0, places=12)
        self.assertEqual(res["grid"], [])
        # the original steps h / i are not run in this mode
        self.assertFalse(any(s[0].split()[0] in ("h", "i") for s in res["report"].steps))
        self.assertAlmostEqual(res["pooled_median_vol_bp"], 100.0, delta=1e-3)  # strikes are written to 1e-8

    def test_vol_band_median_comes_from_in_grid_trades_and_applies_to_all(self):
        good = [self.payer_row(8100 + i, 10.0 * i, v) for i, v in enumerate((90.0, 100.0, 110.0))]
        bad_in_grid = self.payer_row(8110, 10.0, 7.0)                          # 7 bp "vol": outside the band
        bad_off_grid = self.payer_row(8111, 10.0, 400.0, expiry="2026-03-30")  # 400 bp, in no grid cell
        res = run_rows(good + [bad_in_grid, bad_off_grid], max_moneyness_bp=200.0, vol_band=2.0)
        self.assertEqual({t["dissem_id"] for t in res["kept"]}, {"8100", "8101", "8102"})
        _, before, after, _ = step_of(res, "i2")
        self.assertEqual((before, after), (5, 3))
        # the median is taken over the in-grid trades 7, 90, 100, 110 (equal notionals): the 2nd of 4 = 90 bp, band [45, 180]
        self.assertAlmostEqual(res["pooled_median_vol_bp"], 90.0, delta=1e-3)
        off = run_rows(good + [bad_in_grid], max_moneyness_bp=200.0, vol_band=0.0)
        self.assertEqual(len(off["kept"]), 4)
        self.assertIsNone(off["pooled_median_vol_bp"])
        with self.assertRaises(ValueError):
            run_rows(good, max_moneyness_bp=200.0, vol_band=0.5)
        with self.assertRaises(ValueError):
            run_rows(good, max_moneyness_bp=0.0)

    def test_pooled_tenor_grid_reaches_30y(self):
        self.assertEqual(ds.POOLED_TENOR_BUCKETS, (1, 2, 5, 10, 20, 30))
        self.assertEqual(ds.assign_bucket(30.03, ds.POOLED_TENOR_BUCKETS, 0.5, 0.0), 30)
        self.assertEqual(ds.assign_bucket(19.6, ds.POOLED_TENOR_BUCKETS, 0.5, 0.0), 20)
        self.assertIsNone(ds.assign_bucket(15.0, ds.POOLED_TENOR_BUCKETS, 0.5, 0.0))
        self.assertEqual(ds.TENOR_BUCKETS, (1, 2, 5, 10))  # the ATM pipeline's grid is untouched

    def test_output_file_has_comment_header_and_the_columns(self):
        rows = [self.payer_row(8201, 10.0, 100.0), self.payer_row(8202, -50.0, 95.0, notional="250,000,000+")]
        res = run_rows(rows, max_moneyness_bp=200.0, vol_band=2.0)
        args = argparse.Namespace(days=1, max_moneyness_bp=200.0, vol_band=2.0, fixed_daycount="act360", no_collapse_blocks=False, no_drop_doubled_straddles=False)
        header = ds.pooled_header(res, args, [TRADE_DATE], TRADE_DATE)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.csv"
            ds.write_pooled_trades(p, res["kept"], header)
            lines = p.read_text().splitlines()
        comments = [ln for ln in lines if ln.startswith("#")]
        self.assertEqual(lines[:len(comments)], comments)  # comments first
        text = "\n".join(comments)
        for needle in ("DTCC", "Eris", "2026-03-02", "h2 moneyness", "2 -> 2", "Final: 2 trades"):
            self.assertIn(needle, text)
        body = [ln for ln in lines if not ln.startswith("#")]
        self.assertEqual(body[0].split(","), list(ds.POOLED_TRADE_COLUMNS))
        recs = list(csv.DictReader(body))
        self.assertEqual(len(recs), 2)
        by_n = {r["notional"]: r for r in recs}
        self.assertEqual(by_n["250000000"]["capped"], "1")
        self.assertEqual(by_n["100000000"]["capped"], "0")
        r = by_n["100000000"]
        self.assertEqual((r["execution_date"], r["option_type"]), ("2026-03-02", "payer"))
        self.assertAlmostEqual(float(r["moneyness_bp"]), 10.0, delta=1e-3)
        self.assertAlmostEqual(float(r["normal_vol_bp"]), 100.0, delta=1e-3)
        self.assertAlmostEqual(float(r["expiry_years"]), 1.0, places=6)
        self.assertAlmostEqual(float(r["tenor_years"]), 10.0, places=6)
        self.assertAlmostEqual(float(r["strike"]) - float(r["forward"]), 10e-4, delta=1e-7)  # strike written to 1e-8


class FixedDaycount(unittest.TestCase):
    """ACT/360 -> model convention (tau = 1, ACT/365F): A360 Bach(F360, K, s360) = A365 Bach(F365, K c, s360 c), c = 365/360."""
    C = 365.0 / 360.0

    def test_price_identity_holds_to_1e14_relative(self):
        cases = [  # F365, A365, K, sigma360 (decimal), T, payer
            (0.0410, 8.2, 0.0450, 0.0105, 1.0, True),
            (0.0410, 8.2, 0.0360, 0.0105, 1.0, False),
            (0.0475, 15.7, 0.0540, 0.0120, 0.25, True),
            (0.0441, 3.6, 0.0400, 0.0090, 5.0, False),
            (0.0395, 0.9, 0.0495, 0.0140, 2.0, True),
        ]
        for F365, A365, K, sig, T, payer in cases:
            F360, A360 = ds.to_act360(F365, A365)
            self.assertAlmostEqual(F360, F365 * 360.0 / 365.0, delta=1e-17)
            self.assertAlmostEqual(A360, A365 * 365.0 / 360.0, delta=1e-14)
            Kp, sigp = ds.to_model_convention(K, sig)
            lhs = ds.bachelier_price(F=F360, K=K, T=T, sigma=sig, annuity=A360, is_call=payer)
            rhs = ds.bachelier_price(F=F365, K=Kp, T=T, sigma=sigp, annuity=A365, is_call=payer)
            self.assertLessEqual(abs(lhs - rhs), 1e-14 * lhs, (F365, K, T, payer, lhs, rhs))
            # the straddle (both legs) scales the same way
            lhs_s = lhs + ds.bachelier_price(F=F360, K=K, T=T, sigma=sig, annuity=A360, is_call=not payer)
            rhs_s = rhs + ds.bachelier_price(F=F365, K=Kp, T=T, sigma=sigp, annuity=A365, is_call=not payer)
            self.assertLessEqual(abs(lhs_s - rhs_s), 1e-14 * lhs_s)

    def test_pipeline_writes_the_model_convention_trade(self):
        # 1y10y payer, strike 4.5%, premium 3.0m on 100m: the market vol is the implied vol on (F360, A360)
        row = make_row(9001, call=True, premium="3,000,000", strike="0.045")
        res = run_rows([row], fixed_daycount="act360")
        t = res["priced"][0]
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        A, F = ds.annuity_forward(FlatCurve(), T, 10)
        self.assertAlmostEqual(t["forward"], F, delta=1e-15)
        self.assertAlmostEqual(t["annuity"], A, delta=1e-13)
        self.assertAlmostEqual(t["strike_quoted"], 0.045, delta=1e-17)
        self.assertAlmostEqual(t["strike"], 0.045 * self.C, delta=1e-16)
        vol360 = bisect_vol(0.03, F / self.C, 0.045, T, A * self.C, True)
        self.assertAlmostEqual(t["normal_vol_bp"], vol360 * self.C * 1e4, delta=1e-6)
        # same premium in the written convention
        price = bachelier_call(t["forward"], t["strike"], t["normal_vol_bp"] * 1e-4, T, t["annuity"])
        self.assertAlmostEqual(price, 0.03, delta=1e-10)
        # act365 is the unconverted companion-project behaviour
        r365 = run_rows([row], fixed_daycount="act365")["priced"][0]
        self.assertEqual(r365["strike"], 0.045)
        self.assertNotAlmostEqual(r365["normal_vol_bp"], t["normal_vol_bp"], delta=0.5)
        with self.assertRaises(ValueError):
            run_rows([row], fixed_daycount="act366")

    def test_straddle_vol_is_the_scaled_act360_vol(self):
        K, sig360, notional = 0.043, 0.0090, 100e6
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        A, F = ds.annuity_forward(FlatCurve(), T, 10)
        F360, A360 = ds.to_act360(F, A)
        total = (ds.bachelier_price(F=F360, K=K, T=T, sigma=sig360, annuity=A360, is_call=True)
                 + ds.bachelier_price(F=F360, K=K, T=T, sigma=sig360, annuity=A360, is_call=False))
        prem = f"{0.5 * total * notional:.2f}"
        rows = [make_row(9101, call=True, premium=prem, strike="0.043"), make_row(9102, call=False, premium=prem, strike="0.043")]
        res = run_rows(rows, fixed_daycount="act360")
        t = res["priced"][0]
        self.assertEqual(t["option_type"], "STRADDLE")
        self.assertAlmostEqual(t["normal_vol_bp"], sig360 * self.C * 1e4, delta=1e-5)

    def test_atm_in_the_quoted_convention_has_zero_moneyness(self):
        # a trade struck at the ACT/360 forward F360 is at the money: written moneyness K' - F365 = 0, not -5.6 bp
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        A, F = ds.annuity_forward(FlatCurve(), T, 10)
        K = F / self.C
        prem = bachelier_call(F / self.C, K, 0.0100, T, A * self.C) * 100e6
        row = make_row(9201, call=True, premium=f"{prem:.2f}", strike=f"{K:.12f}")
        res = run_rows([row], fixed_daycount="act360", max_moneyness_bp=200.0)
        t = res["kept"][0]
        self.assertAlmostEqual((t["strike"] - t["forward"]) * 1e4, 0.0, delta=1e-4)
        res365 = run_rows([row], fixed_daycount="act365", max_moneyness_bp=200.0)
        t365 = res365["kept"][0]
        self.assertAlmostEqual((t365["strike"] - t365["forward"]) * 1e4, (F / self.C - F) * 1e4, delta=1e-4)
        self.assertLess((t365["strike"] - t365["forward"]) * 1e4, -5.0)

    def test_committed_20d_file_is_centred_after_the_conversion(self):
        path = dl.REPO_ROOT / "market" / "real" / "swaption_trades_2026-11-20_20d.csv"
        if not path.exists():
            self.skipTest("market/real/swaption_trades_2026-11-20_20d.csv not present")
        lines = path.read_text().splitlines()
        self.assertTrue(any("--fixed-daycount act360" in ln for ln in lines if ln.startswith("#")))
        recs = list(csv.DictReader(ln for ln in lines if not ln.startswith("#")))
        mny = sorted(float(r["moneyness_bp"]) for r in recs)
        median = 0.5 * (mny[(len(mny) - 1) // 2] + mny[len(mny) // 2])
        # the ACT/365-convention file had median -6.0 bp (a 4.2% forward x 5/365): the conversion centres it at 0
        self.assertLess(abs(median), 1.5)


def block_row(ident, ts, *, premium="3,000,000", notional="100,000,000", strike="0.04", call=True):
    r = make_row(ident, call=call, premium=premium, notional=notional, strike=strike)
    r[ds.C_EXEC_TS] = ts
    return r


class RepeatBlocks(unittest.TestCase):
    """Step g5: repeated prints of one block on one day (different timestamps and notionals, price within 3e-4 relative)
    -> one trade with the summed notional and the notional-weighted premium."""

    def test_repeated_prints_collapse_to_one_with_summed_notional(self):
        # prints at 0.0300000, 0.0300030 (+1e-4 rel), 0.0300060 (+2e-4 rel to the second: single linkage chains them)
        rows = [block_row(9301, "2026-03-02T10:00:00Z", notional="100,000,000", premium="3,000,000"),
                block_row(9302, "2026-03-02T11:00:00Z", notional="50,000,000", premium="1,500,150"),
                block_row(9303, "2026-03-02T12:00:00Z", notional="30,000,000", premium="900,180", )]
        rows[2][ds.C_NOTIONAL] = "30,000,000+"                                    # one print is capped
        rows += [block_row(9310, "2026-03-02T14:00:00Z", premium="3,030,000"),    # price 1% apart: a separate trade
                 block_row(9311, "2026-03-02T14:30:00Z", premium="2,500,000", call=False),   # other option type
                 block_row(9312, "2026-03-02T15:00:00Z", strike="0.041", premium="2,900,000")]  # other strike
        res = run_rows(rows)
        _, before, after, reasons = step_of(res, "g5")
        self.assertEqual((before, after), (6, 4))
        self.assertEqual(reasons, {"repeat of a block already counted": 2})
        block = [t for t in res["priced"] if t["dissem_id"] == "9301"]
        self.assertEqual(len(block), 1)
        b = block[0]
        self.assertEqual(b["notional"], 180e6)                  # summed, not 100m
        self.assertTrue(b["capped"])
        self.assertEqual(b["n_rows"], 3)
        mean_price = (100e6 * 0.03 + 50e6 * 0.030003 + 30e6 * 0.030006) / 180e6
        self.assertAlmostEqual(b["price"], mean_price, delta=1e-15)
        # the vol is the implied vol of that mean price (independent bisection on the model-convention values)
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        self.assertAlmostEqual(b["normal_vol_bp"], bisect_vol(mean_price, b["forward"], b["strike"], T, b["annuity"], True) * 1e4,
                               delta=1e-6)
        # the 1%-apart print keeps its own price, notional and vol
        other = next(t for t in res["priced"] if t["dissem_id"] == "9310")
        self.assertEqual((other["notional"], other["n_rows"]), (100e6, 1))
        self.assertAlmostEqual(other["price"], 0.0303, delta=1e-15)
        self.assertGreater(other["normal_vol_bp"], b["normal_vol_bp"])
        # switched off: the six prints stay six trades
        off = run_rows(rows, collapse_repeat_blocks=False)
        self.assertEqual(len(off["priced"]), 6)
        self.assertFalse(any(s[0].startswith("g5") for s in off["report"].steps))

    def test_tolerance_is_relative_and_prices_beyond_it_do_not_chain(self):
        # 0.03 and 0.0301 differ by 3.3e-3 relative: two blocks; the tolerance constant is the documented one
        self.assertEqual(ds.BLOCK_PRICE_RTOL, 3e-4)
        rows = [block_row(9501, "2026-03-02T10:00:00Z", premium="3,000,000"),
                block_row(9502, "2026-03-02T11:00:00Z", premium="3,010,000")]
        self.assertEqual(len(run_rows(rows)["priced"]), 2)
        close = [block_row(9503, "2026-03-02T10:00:00Z", premium="3,000,000"),
                 block_row(9504, "2026-03-02T11:00:00Z", premium="3,000,900")]   # 3.0e-4 relative: merged
        self.assertEqual(len(run_rows(close)["priced"]), 1)
        edge = [block_row(9505, "2026-03-02T10:00:00Z", premium="3,000,000"),
                block_row(9506, "2026-03-02T11:00:00Z", premium="3,001,200")]    # 4.0e-4 relative: not merged
        self.assertEqual(len(run_rows(edge)["priced"]), 2)

    def test_other_execution_date_stays_separate_and_g2_slices_are_still_summed(self):
        a = block_row(9401, "2026-03-02T10:00:00Z", notional="50,000,000", premium="1,500,000")
        b = block_row(9402, "2026-03-02T10:00:00Z", notional="50,000,000", premium="1,500,000")  # slice of a: g2 sums to 100m
        c = block_row(9403, "2026-03-02T12:00:00Z", notional="100,000,000", premium="3,000,000")  # print of the same block
        d = block_row(9404, "2026-03-01T12:00:00Z", notional="100,000,000", premium="3,000,000")  # previous day: separate trade
        res = run_rows([a, b, c, d])
        self.assertEqual(step_of(res, "g2")[1:3], (4, 3))
        self.assertEqual(step_of(res, "g5")[1:3], (3, 2))
        self.assertEqual(sorted(t["notional"] for t in res["priced"]), [100e6, 200e6])
        self.assertEqual(sorted(str(t["trade_date"]) for t in res["priced"]), ["2026-03-01", "2026-03-02"])

    def test_straddle_blocks_collapse_and_reimply_the_straddle_vol(self):
        K, sig = 0.043, 0.0090
        T = (dt.date(2027, 3, 2) - TRADE_DATE).days / 365.0
        A, F = ds.annuity_forward(FlatCurve(), T, 10)
        total = (ds.bachelier_price(F=F, K=K, T=T, sigma=sig, annuity=A, is_call=True)
                 + ds.bachelier_price(F=F, K=K, T=T, sigma=sig, annuity=A, is_call=False))
        rows = []
        for i, (n, ts) in enumerate(((100e6, "10:00"), (40e6, "11:00"))):
            prem = f"{0.5 * total * n:.2f}"   # one leg's premium on notional n; both prints at the same vol
            for j, call in enumerate((True, False)):
                r = block_row(9600 + 2 * i + j, f"2026-03-02T{ts}:00Z", premium=prem, notional=f"{int(n):,}", strike="0.043", call=call)
                rows.append(r)
        res = run_rows(rows)
        self.assertEqual(len(res["priced"]), 1)
        t = res["priced"][0]
        self.assertEqual((t["option_type"], t["notional"], t["n_rows"]), ("STRADDLE", 140e6, 4))
        self.assertAlmostEqual(t["normal_vol_bp"], 90.0, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
