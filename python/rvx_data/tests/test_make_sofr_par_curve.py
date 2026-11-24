"""make_sofr_par_curve.py on a flat synthetic curve and on the Eris-layout fixture (no data/ folder needed)."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_sofr_par_curve as mk  # noqa: E402
import rvx_eris_curve as ec  # noqa: E402

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "eris_sample.csv"


class FlatCurve:
    def __init__(self, r):
        self.r = r

    def df(self, t):
        return math.exp(-self.r * t)


class ParCurve(unittest.TestCase):
    def test_flat_curve_rates(self):
        r = 0.04
        rows = dict(mk.par_curve_rows(FlatCurve(r), horizon=50.0))
        # annual par rate of a flat continuous curve: e^r - 1 (geometric series), for every pillar
        for T in mk.PILLARS:
            self.assertAlmostEqual(rows[float(T)], math.exp(r) - 1.0, places=13)
        # money-market simple yield of a flat continuous curve: (e^{rT} - 1) / T
        for t, _ in mk.MM_POINTS:
            self.assertAlmostEqual(rows[t], math.expm1(r * t) / t, places=13)
        self.assertEqual(sorted(rows), list(rows))  # ascending tenors, as the C++ bootstrap needs

    def test_horizon_limits_the_pillars(self):
        rows = mk.par_curve_rows(FlatCurve(0.04), horizon=10.0)
        self.assertEqual([t for t, _ in rows][-1], 10.0)
        self.assertNotIn(12.0, [t for t, _ in rows])

    def test_hand_computed_two_year_par_rate(self):
        class Two:
            def df(self, t):
                return {1.0: 0.96, 2.0: 0.92}[t]
        # (1 - 0.92) / (0.96 + 0.92)
        self.assertAlmostEqual(mk.par_rate(Two(), 2), 0.08 / 1.88, places=15)

    def test_written_file_has_directive_header_and_columns(self):
        e = ec.load_eris_discount_factors(SAMPLE)
        rows = mk.par_curve_rows(e["curve"], e["times"][-1])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "par.csv"
            import datetime as dt
            mk.write_par_csv(p, rows, mk.header(dt.date(2027, 2, 27), e))
            lines = p.read_text().splitlines()
        self.assertIn("# coupon_freq: 1", lines)
        self.assertTrue(all(ln.startswith("#") for ln in lines[:lines.index("tenor_years,par_yield")]))
        body = lines[lines.index("tenor_years,par_yield") + 1:]
        self.assertEqual(len(body), len(rows))
        t0, y0 = body[0].split(",")
        self.assertAlmostEqual(float(t0), 1.0 / 12.0, places=15)
        # the sample is a flat 4% ACT/360 curve: the 1m yield is (e^{0.04 * (365/360) / 12} - 1) * 12
        self.assertAlmostEqual(float(y0), math.expm1(0.04 * 365.0 / 360.0 / 12.0) * 12.0, places=11)


if __name__ == "__main__":
    unittest.main()
