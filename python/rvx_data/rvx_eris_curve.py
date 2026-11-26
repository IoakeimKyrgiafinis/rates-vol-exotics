#!/usr/bin/env python3
"""Download Eris Futures USD SOFR end-of-day discount factors and sanity-check them.

Source: https://files.erisfutures.com/ftp/ (a plain HTML directory listing, public, no login).
  Eris_<yyyymmdd>_EOD_DiscountFactors_SOFR.csv   one file per business day, rolling history
  Eris_Latest_EOD_DiscountFactors_SOFR.csv        copy of the most recent EOD file
Files are cached in data/eris/ (gitignored) under the dated name. The "Latest" file carries its
date only inside, so it is saved under the dated name once its valuation date is known.

Real layout (inspected on Eris_20261120_EOD_DiscountFactors_SOFR.csv, 18,362 lines, ~1.2 MB):
  header : Date,DiscountFactor,SpotRate (Actual360 Continuous),ForwardRate,ValueDate,MaturityDate
  rows   : one per CALENDAR day (weekends included) from the valuation date out to ~50 years
  Date           MM/DD/YYYY (zero padded). The first row's Date IS the valuation date (the file
                 date) and has DiscountFactor 1.0 (t = 0).
  DiscountFactor P(0, Date), 17 digits, strictly decreasing.
  SpotRate       continuously compounded, ACT/360 (so P = exp(-spot * days / 360)).
  ForwardRate, ValueDate, MaturityDate: only filled on business days (empty on weekends).
  No comment lines, LF line endings, no quoting.
Parsing (rvx copy): the companion counterparty-credit-risk project used the C++ loader reached through the `_ccr` binding; this module
has a stdlib port, load_eris_discount_factors() below, with the same semantics (times = ACT/365F years
from the valuation date, t = 0 row dropped, the same validations) and a log-linear discount curve
(ErisCurve, flat forward before the first and after the last node, like the C++ DiscountCurve), so the
pipeline needs no compiled binding.

Usage
  python python/rvx_data/rvx_eris_curve.py                          latest available business day
  python python/rvx_data/rvx_eris_curve.py --date 2026-11-20        one date
  python python/rvx_data/rvx_eris_curve.py --start 2026-11-16 --end 2026-11-20    every weekday in the range
                                                       (a missing file, e.g. a holiday, is skipped)
  python python/rvx_data/rvx_eris_curve.py --no-sanity              download only
Sanity checks printed per file: DFs strictly decreasing, zero-rate range (continuous, t >= 1m),
and the annual-fixed SOFR par swap rates S(T) = (1 - P(T)) / sum_{i=1..T} P(i) for 1/2/5/10/30y.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvx_download as dl  # noqa: E402

BASE_URL = "https://files.erisfutures.com/ftp/"
LATEST_NAME = "Eris_Latest_EOD_DiscountFactors_SOFR.csv"
ERIS_DIR = dl.DATA_DIR / "eris"
PAR_TENORS = (1, 2, 5, 10, 30)


# ----------------------------------------------------------------------------- stdlib Eris loader

def act365f(d0, d1) -> float:
    """ACT/365F year fraction between two dates (datetime.date or ISO 'YYYY-MM-DD' strings)."""
    if isinstance(d0, str):
        d0 = dt.date.fromisoformat(d0)
    if isinstance(d1, str):
        d1 = dt.date.fromisoformat(d1)
    return (d1 - d0).days / 365.0


class ErisCurve:
    """Log-linear discount curve through (times, dfs), t in ACT/365F years; df(0) = 1.

    Same rule as the C++ DiscountCurve: ln P is linear between nodes (and from (0, 0) to the first node),
    and flat-forward beyond the last node.
    """

    def __init__(self, times, dfs):
        self.times = list(times)
        self.dfs = list(dfs)
        self.log_dfs = [math.log(p) for p in self.dfs]
        t_prev, l_prev, fwds = 0.0, 0.0, []
        for t, lg in zip(self.times, self.log_dfs):
            fwds.append((l_prev - lg) / (t - t_prev))
            t_prev, l_prev = t, lg
        self.fwds = fwds  # fwds[i]: forward rate on the segment ending at times[i]

    def log_df(self, t: float) -> float:
        if not t >= 0.0:
            raise ValueError("ErisCurve.df: time must be >= 0")
        if t == 0.0:
            return 0.0
        if t >= self.times[-1]:
            return self.log_dfs[-1] - self.fwds[-1] * (t - self.times[-1])
        i = bisect.bisect_right(self.times, t)  # first node strictly greater than t
        t_left = 0.0 if i == 0 else self.times[i - 1]
        l_left = 0.0 if i == 0 else self.log_dfs[i - 1]
        return l_left - self.fwds[i] * (t - t_left)

    def df(self, t: float) -> float:
        return math.exp(self.log_df(t))

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate -ln P(t) / t."""
        return -self.log_df(t) / t


_US_DATE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def load_eris_discount_factors(path) -> dict:
    """Read an Eris EOD discount factor file (stdlib port of the C++ ccr::market::load_eris_discount_factors).

    Columns are located by header name ('Date', 'DiscountFactor'; dates MM/DD/YYYY, other columns ignored).
    Returns {"valuation_date": 'YYYY-MM-DD', "times": [...], "dfs": [...], "curve": ErisCurve} with times in
    ACT/365F years from the valuation date (the t = 0 row is dropped). ValueError naming the file and line for:
    missing header column, bad date or DF, DF <= 0, dates not strictly increasing, first row not DF = 1; and
    naming the file if no rows follow the first.
    """
    path = Path(path)
    name = str(path)
    valuation, first, prev = None, None, None
    times, dfs = [], []
    date_col = df_col = None
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            cells = line.rstrip("\r\n").split(",")
            if date_col is None:
                names = [c.strip() for c in cells]
                if "Date" not in names or "DiscountFactor" not in names:
                    raise ValueError(f"{name}:{line_no}: header must contain columns 'Date' and 'DiscountFactor'")
                date_col, df_col = names.index("Date"), names.index("DiscountFactor")
                continue
            need = max(date_col, df_col) + 1
            if len(cells) < need:
                raise ValueError(f"{name}:{line_no}: expected at least {need} columns")
            m = _US_DATE.match(cells[date_col].strip())
            if not m:
                raise ValueError(f"{name}:{line_no}: bad date '{cells[date_col].strip()}' (expected MM/DD/YYYY)")
            try:
                d = dt.date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
            except ValueError as e:
                raise ValueError(f"{name}:{line_no}: bad date '{cells[date_col].strip()}': {e}") from e
            text = cells[df_col].strip()
            try:
                p = float(text)
            except ValueError:
                raise ValueError(f"{name}:{line_no}: DiscountFactor is not a number: '{text}'") from None
            if not (p > 0.0) or not math.isfinite(p):
                raise ValueError(f"{name}:{line_no}: DiscountFactor must be > 0, got '{text}'")
            if first is None:
                if abs(p - 1.0) > 1e-9:
                    raise ValueError(f"{name}:{line_no}: first row must be the valuation date with DiscountFactor 1, "
                                     f"got '{text}'")
                valuation = first = prev = d
                continue
            if d <= prev:
                raise ValueError(f"{name}:{line_no}: dates must be strictly increasing, got '{cells[date_col].strip()}'")
            prev = d
            times.append((d - first).days / 365.0)
            dfs.append(p)
    if date_col is None:
        raise ValueError(f"{name}: empty file")
    if not times:
        raise ValueError(f"No discount factor rows after the valuation date in: {name}")
    return {"valuation_date": valuation.isoformat(), "times": times, "dfs": dfs, "curve": ErisCurve(times, dfs)}


def dated_name(d: dt.date) -> str:
    return f"Eris_{d:%Y%m%d}_EOD_DiscountFactors_SOFR.csv"


def dated_url(d: dt.date) -> str:
    return BASE_URL + dated_name(d)


def weekdays(start: dt.date, end: dt.date):
    """Mon-Fri dates in [start, end] (holidays are discovered by a 404, not by a calendar)."""
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += dt.timedelta(days=1)


def download_date(d: dt.date):
    """Download one dated file into data/eris/. Returns (path, downloaded) or None on 404."""
    try:
        return dl.fetch_to_file(dated_url(d), ERIS_DIR / dated_name(d))
    except dl.NotFound:
        return None


def download_latest():
    """Download the 'Latest' file and store it under its dated name. Returns (path, downloaded)."""
    tmp = ERIS_DIR / LATEST_NAME
    dl.fetch_to_file(BASE_URL + LATEST_NAME, tmp, force=True)
    val_date = dt.date.fromisoformat(load_eris_discount_factors(tmp)["valuation_date"])
    dest = ERIS_DIR / dated_name(val_date)
    if dest.exists():
        tmp.unlink()
        return dest, False
    tmp.replace(dest)
    return dest, True


def par_rate(curve, maturity_years: int) -> float:
    """Annual-fixed par swap rate off the discount curve (t in ACT/365F years)."""
    annuity = sum(curve.df(float(i)) for i in range(1, maturity_years + 1))
    return (1.0 - curve.df(float(maturity_years))) / annuity


def sanity(path) -> dict:
    """Run and print the spec sanity checks for one file; returns the numbers for tests/callers."""
    e = load_eris_discount_factors(path)
    times, dfs, curve = e["times"], e["dfs"], e["curve"]
    decreasing = all(a > b for a, b in zip(dfs, dfs[1:])) and dfs[0] < 1.0
    zeros = [-math.log(p) / t for t, p in zip(times, dfs) if t >= 1.0 / 12.0]
    z_min, z_max = min(zeros), max(zeros)
    plausible = -0.01 < z_min and z_max < 0.15
    horizon = times[-1]
    par = {T: par_rate(curve, T) for T in PAR_TENORS if T <= horizon}
    print(f"{Path(path).name}: valuation date {e['valuation_date']}, {len(dfs)} points, horizon {horizon:.2f}y")
    print(f"  DFs strictly decreasing: {'OK' if decreasing else 'FAIL'}")
    print(f"  zero rates (cont., t>=1m): min {z_min * 100:.3f}%  max {z_max * 100:.3f}%  "
          f"{'OK' if plausible else 'IMPLAUSIBLE'}")
    print("  annual-fixed par swap rates: " + "  ".join(f"{T}y {par[T] * 100:.4f}%" for T in par))
    return {"valuation_date": e["valuation_date"], "decreasing": decreasing, "z_min": z_min, "z_max": z_max,
            "par": par, "plausible": plausible}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", type=dt.date.fromisoformat, help="YYYY-MM-DD")
    ap.add_argument("--start", type=dt.date.fromisoformat, help="YYYY-MM-DD (with --end)")
    ap.add_argument("--end", type=dt.date.fromisoformat, help="YYYY-MM-DD (with --start)")
    ap.add_argument("--no-sanity", action="store_true", help="download only")
    args = ap.parse_args(argv)
    if (args.start is None) != (args.end is None):
        ap.error("--start and --end go together")
    if args.date and args.start:
        ap.error("use either --date or --start/--end")

    paths = []
    if args.date or args.start:
        days = [args.date] if args.date else list(weekdays(args.start, args.end))
        for d in days:
            r = download_date(d)
            if r is None:
                print(f"{d}: no Eris file (holiday or not yet published)")
                continue
            print(f"{d}: {'downloaded' if r[1] else 'cached'} {r[0]}")
            paths.append(r[0])
    else:
        path, got = download_latest()
        print(f"latest: {'downloaded' if got else 'cached'} {path}")
        paths.append(path)

    if not paths:
        print("No files available.", file=sys.stderr)
        return 1
    if not args.no_sanity:
        for p in paths:
            sanity(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
