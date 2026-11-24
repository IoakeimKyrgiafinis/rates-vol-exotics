"""Pure helpers of rvx_eris_curve.py (no network, no compiled module)."""
import datetime as dt
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rvx_eris_curve as ec  # noqa: E402


class FlatCurve:
    def __init__(self, r):
        self.r = r

    def df(self, t):
        return math.exp(-self.r * t)


class Helpers(unittest.TestCase):
    def test_names_and_urls(self):
        d = dt.date(2026, 11, 20)
        self.assertEqual(ec.dated_name(d), "Eris_20261120_EOD_DiscountFactors_SOFR.csv")
        self.assertEqual(ec.dated_url(d), "https://files.erisfutures.com/ftp/Eris_20261120_EOD_DiscountFactors_SOFR.csv")

    def test_weekdays(self):
        got = list(ec.weekdays(dt.date(2026, 11, 19), dt.date(2026, 11, 24)))  # Thu..Tue
        self.assertEqual(got, [dt.date(2026, 11, 19), dt.date(2026, 11, 20), dt.date(2026, 11, 23), dt.date(2026, 11, 24)])

    def test_par_rate_flat_curve(self):
        r = 0.04
        # On a flat continuous curve every annual-fixed par rate equals the annually compounded
        # rate e^r - 1 (geometric series in the annuity).
        for T in (1, 2, 5, 30):
            self.assertAlmostEqual(ec.par_rate(FlatCurve(r), T), math.exp(r) - 1, places=12)


SAMPLE = Path(__file__).resolve().parent / "fixtures" / "eris_sample.csv"
HEADER = "Date,DiscountFactor,SpotRate (Actual360 Continuous),ForwardRate,ValueDate,MaturityDate\n"


def load_text(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "eris.csv"
        p.write_text(text)
        return ec.load_eris_discount_factors(p)


class Loader(unittest.TestCase):
    def test_sample_file(self):
        e = ec.load_eris_discount_factors(SAMPLE)
        self.assertEqual(e["valuation_date"], "2027-02-27")
        self.assertEqual(len(e["dfs"]), 9)  # 10 rows, the t = 0 row is dropped
        self.assertAlmostEqual(e["times"][0], 1.0 / 365.0, places=15)
        self.assertAlmostEqual(e["times"][-1], (dt.date(2037, 2, 27) - dt.date(2027, 2, 27)).days / 365.0, places=15)
        self.assertAlmostEqual(e["dfs"][0], 0.99988889506149981, places=16)
        # the sample is a flat 4% ACT/360 continuous curve: P = exp(-0.04 days / 360)
        for t, p in zip(e["times"], e["dfs"]):
            self.assertAlmostEqual(p, math.exp(-0.04 * t * 365.0 / 360.0), places=12)

    def test_act365f(self):
        self.assertEqual(ec.act365f("2026-11-20", "2027-11-20"), 1.0)
        self.assertAlmostEqual(ec.act365f(dt.date(2026, 11, 20), dt.date(2028, 11, 20)), 731.0 / 365.0, places=15)

    def test_curve_is_log_linear_with_flat_forward_ends(self):
        e = ec.load_eris_discount_factors(SAMPLE)
        c, t, p = e["curve"], e["times"], e["dfs"]
        self.assertEqual(c.df(0.0), 1.0)
        for ti, pi in zip(t, p):
            self.assertAlmostEqual(c.df(ti), pi, places=14)
        # midpoint of two nodes: geometric mean of the DFs
        mid = 0.5 * (t[3] + t[4])
        self.assertAlmostEqual(c.df(mid), math.sqrt(p[3] * p[4]), places=14)
        # before the first node: flat forward from (0, 1)
        h = 0.5 * t[0]
        self.assertAlmostEqual(c.df(h), math.sqrt(p[0]), places=14)
        # beyond the last node: the last forward continues
        fwd = math.log(p[-2] / p[-1]) / (t[-1] - t[-2])
        self.assertAlmostEqual(c.df(t[-1] + 2.0), p[-1] * math.exp(-fwd * 2.0), places=14)
        self.assertAlmostEqual(c.zero_rate(t[-1]), -math.log(p[-1]) / t[-1], places=14)
        with self.assertRaises(ValueError):
            c.df(-0.1)

    def test_bad_files_name_the_problem(self):
        good = "02/27/2027,1.0,0.04,,,\n02/28/2027,0.9999,0.04,,,\n"
        for text, needle in (
            ("Foo,Bar\n1,2\n", "header must contain"),
            (HEADER + "02/27/2027,0.99,0.04,,,\n02/28/2027,0.98,0.04,,,\n", "first row must be"),
            (HEADER + "02/27/2027,1.0,0.04,,,\n02/27/2027,0.98,0.04,,,\n", "strictly increasing"),
            (HEADER + "02/27/2027,1.0,0.04,,,\n02/28/2027,0.0,0.04,,,\n", "must be > 0"),
            (HEADER + "02/27/2027,1.0,0.04,,,\n2027-02-28,0.9,0.04,,,\n", "bad date"),
            (HEADER + "02/27/2027,1.0,0.04,,,\n02/28/2027,abc,0.04,,,\n", "not a number"),
            (HEADER + "02/27/2027,1.0,0.04,,,\n", "No discount factor rows"),
            ("", "empty file"),
        ):
            with self.assertRaises(ValueError, msg=text) as cm:
                load_text(text)
            self.assertIn(needle, str(cm.exception))
        self.assertEqual(len(load_text(HEADER + good)["dfs"]), 1)  # sanity: the good body loads

    def test_column_order_is_taken_from_the_header(self):
        text = "SpotRate,DiscountFactor,Date\n0.04,1.0,02/27/2027\n0.04,0.9999,02/28/2027\n\n"
        e = load_text(text)
        self.assertEqual((e["valuation_date"], e["dfs"]), ("2027-02-27", [0.9999]))


if __name__ == "__main__":
    unittest.main()
