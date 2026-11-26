#!/usr/bin/env python3
"""USD swaption normal vols from DTCC public price dissemination (CFTC cumulative RATES reports).

rvx COPY (Phase 7). Adapted from the DTCC swaption script of the companion counterparty-credit-risk project; the filter steps and the
docstrings below are unchanged. What differs:
  * data directory = this repo's gitignored data/ (rvx_download.DATA_DIR); seed it with seed_cache.py;
  * the pipeline is stdlib only: no compiled binding. The `ccr` object of the companion project (act365f, Bachelier
    price, Bachelier implied vol, Eris loader) is replaced by STDLIB below. The implied normal vol is a
    stdlib bisection on the Bachelier time value (tolerance 1e-10 bp, NaN below intrinsic, 0 at
    intrinsic), the Eris file is read by rvx_eris_curve.load_eris_discount_factors;
  * `--offline`: never contact the network (a missing cached DTCC day is an error, a missing Eris day is
    looked up on the previous available date as usual);
  * NEW STAGE `--max-moneyness-bp X` (all-moneyness output for the pooled SABR surface fit, replaces
    steps h, i and i2 of the ATM pipeline; steps 0 .. g4 are unchanged):
      h2  moneyness  keep |K - F| <= X bp (no ATM filter; Phase 7 uses 200);
      i3  grid tag   expiry bucket (EXPIRY_BUCKETS windows, see i) and tenor bucket (POOLED_TENOR_BUCKETS =
                     1,2,5,10,20,30 within 0.5y) are only TAGGED: trades outside the grid are kept, the C++
                     surface fit reports them as unassigned, and they keep their own expiry and tenor;
      i2  vol band   as i2 below (--vol-band, default 2), m = notional-weighted median vol of the trades
                     that fall in the grid, the band is applied to every trade of the file.
    The output market/real/swaption_trades_<date>_<days>d.csv has `#` header comment lines (source,
    date, window, options, filter counts) and the columns execution_date, expiry_years, tenor_years, strike,
    forward, annuity, moneyness_bp, normal_vol_bp, notional, capped, option_type. expiry_years is
    act365f(execution-day curve date, expiry); tenor_years is the pipeline's tenor (rounded to an
    integer year when within 0.1y, else the raw act365f(expiry, maturity)).

FIXED-LEG DAY COUNT (Phase 7, `--fixed-daycount {act360,act365}`, CLI default act360). Real SOFR OIS fixed
legs accrue annual ACT/360; the library prices with annual accrual tau = 1 on an ACT/365F curve. With
A360 = (365/360) A365 and F360 = (360/365) F365 (A365, F365 from the Eris DFs with tau = 1), a trade of strike K
and premium P has the market implied vol sigma360 from P = A360 Bach(F360, K, sigma360, T). Bach(F, K, s) is
positively homogeneous of degree 1 in (F, K, s), so with c = 365/360
    A360 Bach(F360, K, sigma360) = A365 c Bach(F360, K, sigma360) = A365 Bach(F365, K c, sigma360 c),
i.e. the same price is the model-convention trade K' = K c, F365, A365, sigma' = sigma360 c, moneyness K' - F365
(the written strike, vol and moneyness_bp). A straddle (payer + receiver of one strike) scales identically, the
intrinsic check is invariant (A360 (F360 - K) = A365 (F365 - K')). `act365` skips the conversion (the
companion-project behaviour: K, F365, A365 and the implied vol as is). process() defaults to act365 so the legacy
companion-project tests keep their numbers; main() defaults to act360.

Source: https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_RATES_<YYYY_MM_DD>.zip
(public, no login; one zip per dissemination day, each holding one CSV of the same name). Zips are
cached in data/dtcc/ and the CSV is extracted there with zipfile (the member name is checked and
nothing from the archive is ever executed). A weekday without a file (holiday) is skipped.

REAL LAYOUT (inspected on the 2026-11-16 .. 2026-11-20 files, ~23-25k rows x 110 columns per day;
every row is Asset Class IR; quoting is "..." for every field, UTF-8, header on line 1):
  Dissemination Identifier / Original Dissemination Identifier   numeric strings (19 digits); the
        original id is empty on NEWT and points to the first version of the trade on CORR / MODI /
        EROR / TERM / REVI rows. The original is often NOT in the same day's file.
  Action type      NEWT (new), MODI (modify), CORR (correct), TERM (terminate), EROR (error / cancel),
                   REVI (revive; originals never in the files)
  Event type       TRAD (trade), '' (on CORR / EROR), ETRM (early termination), NOVA (novation), EXER
                   (exercise), COMP (compression), CLRG (clearing)
  Event timestamp, Execution Timestamp   ISO 'YYYY-MM-DDTHH:MM:SSZ'. MODI / CORR rows carry the
                   execution timestamp of the ORIGINAL trade (can be months old).
  Expiration Date  option expiry, ISO date. Maturity date of the underlier: ISO date, but EMPTY on
                   ~15-40% of the swaption rows (mostly USD-SOFR CME Term / unspecified underliers).
                   There is NO underlier effective-date and NO premium payment date column.
  Effective Date   effective date of the OPTION (about the trade date), not of the underlying swap.
  UPI FISN         e.g. 'NA/O Call Epn OIS USD': O = option, then Call | P (put) | Opt (unspecified) |
                   Nstd (non-standard), Epn = European (Brm = Bermudan), OIS | Fxd Flt | '' for the
                   underlying swap type, currency. This is the ONLY place the option type and style
                   appear: the columns 'Option Type', 'Option Style', 'Product name', 'Delivery Type'
                   and 'Price notation' / 'Price' are EMPTY in every row.
  UPI Underlier Name  'NA/Swap OIS USD', 'USD-SOFR-OIS Compound', 'USD-SOFR-COMPOUND', 'USD-SOFR ICE
                   Swap Rate' (accepted as fixed-vs-SOFR OIS); rejected: 'USD-SOFR CME Term' (term
                   SOFR), 'USD-SOFR Average 30D', plain 'USD-SOFR', 'NA/Swap Fxd Flt USD' (floating
                   index not identifiable), 'NA/Swap Fxd Flt CNY USD' (CNY), 'USD-Municipal Swap Index'.
  Notional amount-Leg 1   '100,000,000' or capped '250,000,000+' (dissemination cap: the true notional
                   is larger); Notional currency-Leg 1 USD.
  Strike Price + Strike price notation   decimal ('0.0451', notation 3) in ~all rows; notation 1
                   (monetary) on a few; empty on a few. 2 = percent and 4 = basis points are handled.
  Option Premium Amount + Option Premium Currency   cash amount ('1,025,000'), currency USD
                   (also 'XXX', ''). 0 on package legs and on lifecycle rows.
  Package indicator  TRUE / FALSE / '' ; there is no package id column. 'Package transaction price'
                   and '... spread' are filled on package rows.
  Block trade election indicator, Prime brokerage transaction indicator, Large notional off-facility
                   swap election indicator   TRUE / FALSE / ''.

FILTER STEPS (each reported with before / after counts; see main()):
  a  product      USD European swaption (UPI FISN 'NA/O ... Epn ...USD', Notional currency USD) whose
                  underlier is a fixed-vs-SOFR OIS swap (UPI Underlier Name list above). If 'Option
                  Style' is ever filled it must be EURO.
  b  actions      rows are grouped into trades by chaining Original Dissemination Identifier. A group
                  with any EROR row is dropped entirely (the error row AND its originals). Otherwise
                  the latest NEWT / CORR / MODI row (by Event timestamp, then id) is the trade's only
                  version (a correction replaces the original); TERM / REVI rows are lifecycle-only
                  and dropped. A chain is dropped entirely (counted under its own reason) if ANY of
                  its NEWT / CORR / MODI versions, root included, has a lifecycle Event type (NOVA,
                  ETRM, EXER, COMP, CLRG): CORR rows have an EMPTY Event type, so corrections of a
                  novated / compressed / exercised trade are recognised through the original row.
  c  flags        drop Package indicator TRUE or a non-empty 'Package transaction price' / 'spread';
                  drop Prime brokerage (allocation) TRUE and Block trade election TRUE. The large
                  notional election flag is NOT a drop reason (it only marks capped notionals).
  d  fields       strike > 0 (notation 3 decimal, 2 percent / 100, 4 bp / 1e4, empty = decimal, 1 =
                  monetary unsupported -> drop), notional > 0 (trailing '+' = capped: kept, value
                  used, flagged), premium amount, expiration date and maturity of the underlier
                  parseable with expiry after the execution date and the underlier maturing after
                  expiry; execution date inside the pipeline window (older MODI / CORR rows describe
                  trades executed long before the Eris curves we hold).
  e  premium      per unit notional. Price (not empty) with Price notation 2 / 3 / 4 is a quote
                  (percent / decimal / bp of notional), else Option Premium Amount is a cash amount
                  (the real files only have this case). Currency must be USD. A premium payment date
                  later than trade date + 7 days (column absent in the real layout, optional here)
                  is a forward premium PV'd with the Eris DF. Sanity: 0 < premium / notional < 0.2.
  f  option type  CALL (FISN 'Call', or Option Type CALL) = payer swaption (right to pay fixed, call on
                  the swap rate); P / PUT / PUTO = receiver. 'Opt' / Nstd / empty -> unknown, dropped.
                  Verified empirically by counting trades priced below Bachelier intrinsic under the
                  mapping and under the swapped one (printed).
  g  pricing      Eris curve of the execution date (previous available date if missing). T_e =
                  act365f(trade date, expiration). Underlier start is taken as the expiration date
                  (no underlier effective date exists; the ~2 business day spot lag is ignored) so the
                  tenor is act365f(expiration, maturity), rounded to an integer when within 0.1y else
                  raw. Annual fixed leg, payment times T_e + i, i = 1..round(tenor), single curve:
                  A = sum P(T_e + i), F = (P(T_e) - P(T_e + n)) / A, implied normal vol by
                  the stdlib Bachelier implied vol (NaN, e.g. price below intrinsic, -> dropped).
  g2 slices       rows that are slices of ONE event (identical execution timestamp, expiry date,
                  underlier maturity, strike, option type and premium per notional rounded to 1e-10;
                  e.g. 20 CORR rows of one novation) become one trade with the summed notional; it
                  counts once in a bucket and is weighted by the summed notional. The merged rows
                  are counted in the step table.
  g3 straddles    a payer and a receiver of one event (opposite type, same execution timestamp, expiry,
                  maturity, strike, notional, premium per notional within 1e-10 relative; the real
                  files report straddles as two Package=FALSE rows) become ONE trade of option_type
                  STRADDLE: price = sum of the two premia, vol = the normal vol that reproduces it as
                  Bachelier payer + receiver (bisection in [1e-6, 2000] bp, tol 1e-10 bp; failure drops
                  the pair, counted), notional = one leg's. Pairing runs after g2 and before the ATM
                  filter; main() prints the number of pairs and, per bucket, the median straddle vol
                  next to the median vanilla vol (diagnostic only). Legs whose single-option vol is
                  undefined are kept through g2 / g3: a straddle that reports half its premium per
                  leg has an in-the-money leg below intrinsic on its own.
  g3b doubled     (Phase 7 fix) a STRADDLE whose implied vol lies in [STRADDLE_DOUBLED_LO, STRADDLE_DOUBLED_HI] =
     straddles    [1.6, 2.5] x the notional-weighted median vanilla vol of its grid cell is flagged `straddle_doubled` and
                  DROPPED. Some reporters give the FULL straddle premium on each leg (all paired straddles have exactly
                  equal leg premia), and g3 sums the two legs, so such a pair prices at twice the premium, i.e. about
                  twice the vol; which convention a reporter used cannot be told, so the trade is dropped, not
                  halved. Reference vol: the notional-weighted median of the vanilla trades (defined vol) of the
                  straddle's expiry x tenor cell (expiry window, tenor within 0.5y of POOLED_TENOR_BUCKETS) when the
                  cell has >= STRADDLE_REF_MIN_VANILLAS (3) of them, else of its expiry bucket (any tenor) with
                  the same minimum, else the check is skipped for that straddle. Runs after g3 and before g4, on the
                  trades of g3 (before g5 and the moneyness window). --no-drop-doubled-straddles switches it off.
  g4 vanilla vol  unpaired (vanilla) trades need a defined Bachelier implied vol, else dropped. The
                  option-type guard runs here on vanilla trades (see MAPPING_MARGIN): exit 3 when
                  CALL=payer is not clearly better than the swapped mapping, WARNING when > 20% of
                  in-the-money vanilla trades are below intrinsic (Nov 2026, 20 days: 29% vs 48%).
  g5 blocks       (Phase 7 addition) repeated prints of one block: trades with the same (execution DATE,
                  expiry date, underlier maturity, strike, option type) whose premium per notional agrees
                  within a relative tolerance BLOCK_PRICE_RTOL (3e-4; single linkage on the sorted prices
                  inside the group; any value from 1e-4 to 1e-3 gives the same clusters on the Nov 2026
                  data) collapse to ONE trade: notional = SUM of the prints, capped if any print was, premium
                  per notional = the notional-weighted mean (the vol is re-implied from it), n_rows = the prints
                  merged. Notional is NOT in the key: on 2026-11-19 groups of 13-27 prints (different
                  timestamps, so g2 does not merge them) share date, expiry, maturity, strike, type and the
                  price to about 1e-4 relative but split the block into allocations of 2m .. 160m (capped).
                  They are one price observation (like the slices of g2) with the block's total size; the
                  sqrt-notional weight cap of the surface fit limits its influence. Runs after g4; the
                  merged prints are counted in the step table. --no-collapse-blocks switches it off.
  h  ATM          |K - F| <= --atm-bp (25 bp).
  i  buckets      expiry grid 0.25,0.5,1,2,3,5,7,10y x tenor 1,2,5,10y; expiry bucket b if |T_e - b|
                  <= max(min(0.25, b/3), 0.15 b) (3m: +-1m, 6m: +-2m, 1y: +-3m, windows disjoint),
                  nearest tenor bucket if |n - b| <= 0.5, else dropped. Per bucket the
                  notional-weighted median vol: the smallest vol whose cumulative notional weight
                  (vols sorted ascending, ties share one value) is >= 50% of the total weight.
  i2 vol band     --vol-band X (default 2): drop a trade whose vol is outside [m/X, m*X], m = the
                  notional-weighted median vol of all bucketed trades. Real rows include premia that
                  price no option of the stated terms (6 bp of notional for an ATM 1y x 2y; straddles
                  quoting the full straddle premium on each leg). --min-count N (default 3): cells
                  with fewer trades are written with an empty vol (count kept).
  Pooling: --days 20 (about 4 weeks) is the recommended run; each trade is priced on the Eris
  curve of its own execution date, so the grid mixes 4 weeks of vol levels.

Outputs (data/derived/, gitignored): swaption_trades_<date>.csv, swaption_normal_vols_<date>.csv
(`expiry_years,tenor_years,normal_vol_bp,count`, all 32 cells, empty vol and count 0 for empty
buckets; with --min-count N a cell with fewer than N trades has an empty vol and its count) and
swaption_vols_<date>.svg (vol vs expiry per tenor, dot area proportional to count). The trades file has
an n_rows column (rows merged into the trade).

Usage
  python python/rvx_data/rvx_dtcc_swaptions.py          latest Eris date, that day + 4 previous weekdays
  python python/rvx_data/rvx_dtcc_swaptions.py --date 2026-11-20 --days 5 --atm-bp 25 --min-count 1
  python python/rvx_data/rvx_dtcc_swaptions.py --offline --date 2026-11-20 --days 20 --max-moneyness-bp 200
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvx_download as dl  # noqa: E402
import rvx_eris_curve as eris_curve  # noqa: E402

BASE_URL = "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/"
DTCC_DIR = dl.DATA_DIR / "dtcc"
ERIS_DIR = dl.DATA_DIR / "eris"
DERIVED_DIR = dl.DATA_DIR / "derived"
REAL_DIR = dl.REPO_ROOT / "market" / "real"  # committed derived inputs of Phase 7

EXPIRY_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 7, 10)  # 3m and 6m: most traded swaptions are short-dated


def expiry_tolerance(b: float) -> float:
    """Expiry bucket half-width: max(min(0.25, b / 3), 0.15 b) years.

    1y and longer: max(0.25, 0.15 b) as before. 3m: 1m, 6m: 2m, so adjacent short buckets touch
    (3m covers 2-4m, 6m covers 4-8m) but never overlap, and 1y (0.75-1.25) stays clear of 6m.
    """
    return max(min(0.25, b / 3.0), 0.15 * b)

TENOR_BUCKETS = (1, 2, 5, 10)
POOLED_TENOR_BUCKETS = (1, 2, 5, 10, 20, 30)  # tenor grid of the Phase 7 pooled surface (all-moneyness stage)

# Underlying names accepted as fixed-vs-SOFR (OIS) swaps.
SOFR_OIS_UNDERLIERS = frozenset(
    {"NA/Swap OIS USD", "USD-SOFR-OIS Compound", "USD-SOFR-COMPOUND", "USD-SOFR ICE Swap Rate"}
)
LIFECYCLE_EVENTS = frozenset({"NOVA", "ETRM", "EXER", "COMP", "CLRG"})
PREMIUM_DATE_COLUMNS = ("Option Premium Payment Date", "Premium payment date")  # absent in real files
FORWARD_PREMIUM_DAYS = 7
MAX_PREMIUM_FRACTION = 0.2
MAX_CURVE_LOOKBACK_DAYS = 4
# Option-type guard. The vanilla below-intrinsic share is a data-quality signal (mislabelled types,
# mid-curve underliers without an effective date, intraday vs EOD forward, bad premia): ~14% on 5
# days and ~29% on 20 days in Nov 2026, against ~22% / ~48% under the swapped mapping. A WRONG
# mapping shows up as the decided share not being clearly below the swapped one, so main() stops
# (exit 3) when decided share >= MAPPING_MARGIN * swapped share, and warns above WARN_BELOW_SHARE.
MAPPING_MARGIN = 0.75
WARN_BELOW_SHARE = 0.2

C_ID = "Dissemination Identifier"
C_ORIG = "Original Dissemination Identifier"
C_ACTION = "Action type"
C_EVENT = "Event type"
C_EVENT_TS = "Event timestamp"
C_EXEC_TS = "Execution Timestamp"
C_EXPIRY = "Expiration Date"
C_MATURITY = "Maturity date of the underlier"
C_NOTIONAL = "Notional amount-Leg 1"
C_NOTIONAL_CCY = "Notional currency-Leg 1"
C_STRIKE = "Strike Price"
C_STRIKE_NOTATION = "Strike price notation"
C_PREMIUM = "Option Premium Amount"
C_PREMIUM_CCY = "Option Premium Currency"
C_PRICE = "Price"
C_PRICE_NOTATION = "Price notation"
C_PACKAGE = "Package indicator"
C_PACKAGE_PRICE = "Package transaction price"
C_PACKAGE_SPREAD = "Package transaction spread"
C_PRIME = "Prime brokerage transaction indicator"
C_BLOCK = "Block trade election indicator"
C_FISN = "UPI FISN"
C_UNDERLIER = "UPI Underlier Name"
C_OPT_TYPE = "Option Type"
C_OPT_STYLE = "Option Style"
C_DELIVERY = "Delivery Type"
REQUIRED_COLUMNS = (C_ID, C_ORIG, C_ACTION, C_EVENT, C_EVENT_TS, C_EXEC_TS, C_EXPIRY, C_MATURITY, C_NOTIONAL,
                    C_NOTIONAL_CCY, C_STRIKE, C_STRIKE_NOTATION, C_PREMIUM, C_PREMIUM_CCY, C_PACKAGE, C_PRIME,
                    C_BLOCK, C_FISN, C_UNDERLIER)
# Every column name constant (C_*) defined above: the only columns read_rows keeps.
USED_COLUMNS = tuple(v for k, v in list(globals().items()) if k.startswith("C_") and isinstance(v, str))


class Drop(Exception):
    """A row fails a filter; the message is the reason that is counted."""


class Report:
    """Ordered (label, before, after) steps with optional per-reason counts."""

    def __init__(self):
        self.steps = []
        self.notes = []

    def add(self, label, before, after, reasons=None):
        self.steps.append((label, before, after, dict(reasons or {})))

    def note(self, text):
        """A free-text line printed after the steps (e.g. a step that only tags, nothing dropped)."""
        self.notes.append(text)

    def print(self, out=print):
        out(f"{'step':<64}{'before':>8}{'after':>8}")
        for label, b, a, reasons in self.steps:
            out(f"{label:<64}{b:>8}{a:>8}")
            for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
                out(f"    dropped {v:>5}  {k}")
        for text in self.notes:
            out(text)


# ----------------------------------------------------------------------------- stdlib market helpers

SQRT_2PI = math.sqrt(2.0 * math.pi)
BACHELIER_VOL_TOL_BP = 1e-10  # implied normal vol tolerance (bp), as the straddle inversion below


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def bachelier_price(*, F: float, K: float, T: float, sigma: float, annuity: float, is_call: bool) -> float:
    """annuity * E[(w (S - K))+], S ~ N(F, sigma^2 T), w = +1 for a call / payer, -1 for a put / receiver.

    sigma is a decimal normal vol (0.0100 = 100 bp).
    """
    w = 1.0 if is_call else -1.0
    s = sigma * math.sqrt(T)
    if s <= 0.0:
        return annuity * max(w * (F - K), 0.0)
    d = w * (F - K) / s
    return annuity * (w * (F - K) * _norm_cdf(d) + s * _norm_pdf(d))


def _time_value(s: float, m: float) -> float:
    """Bachelier time value s phi(m / s) - m (1 - Phi(m / s)) of an option |F - K| = m out of the money
    (the same function for an in-the-money option); s = sigma sqrt(T)."""
    x = m / s
    return s * _norm_pdf(x) - m * 0.5 * math.erfc(x / math.sqrt(2.0))


def bachelier_implied_vol(price: float, F: float, K: float, T: float, annuity: float, is_call: bool) -> float:
    """Implied normal vol (decimal) of an option price (cash per unit notional, annuity A), stdlib bisection.

    NaN for a price below intrinsic (beyond rounding) or invalid input, 0 at intrinsic, closed form at the
    money. Otherwise a bisection on the time value tv(s), s = sigma sqrt(T), in the bracket
    sqrt(2 pi) tv <= s <= sqrt(2 pi) (tv + |F - K| / 2) (tv(s) <= s / sqrt(2 pi) and
    tv(s) >= s / sqrt(2 pi) - |F - K| / 2), to BACHELIER_VOL_TOL_BP.
    """
    nan = float("nan")
    if not all(math.isfinite(x) for x in (price, F, K, annuity)) or not T > 0.0 or not annuity > 0.0:
        return nan
    w = 1.0 if is_call else -1.0
    v = price / annuity
    tv = v - max(w * (F - K), 0.0)
    scale = max(abs(v), abs(F - K)) + 1e-300
    if tv < -4.0 * sys.float_info.epsilon * scale:
        return nan  # below intrinsic
    if tv <= 0.0:
        return 0.0
    m = abs(F - K)
    root_t = math.sqrt(T)
    if m == 0.0:
        return tv * SQRT_2PI / root_t
    lo, hi = tv * SQRT_2PI, SQRT_2PI * (tv + 0.5 * m)
    tol = BACHELIER_VOL_TOL_BP * 1e-4 * root_t
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol or not (lo < mid < hi):
            break
        if _time_value(mid, m) < tv:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) / root_t


class StdlibMarket:
    """The helpers the companion project took from the compiled `_ccr` module, in stdlib Python: act365f, Bachelier price
    and implied vol, and the Eris file loader. `process()` and friends take it as their first argument."""

    act365f = staticmethod(eris_curve.act365f)
    bachelier_price = staticmethod(bachelier_price)
    bachelier_implied_vol = staticmethod(bachelier_implied_vol)
    load_eris_discount_factors = staticmethod(eris_curve.load_eris_discount_factors)


STDLIB = StdlibMarket()


# ----------------------------------------------------------------------------- download / read

def file_name(d: dt.date) -> str:
    return f"CFTC_CUMULATIVE_RATES_{d:%Y_%m_%d}"


def previous_weekdays(end: dt.date, n: int):
    """end and the weekdays before it, newest first (end itself is returned even on a weekend)."""
    d = end
    while n > 0:
        if d.weekday() < 5 or d == end:
            yield d
            n -= 1
        d -= dt.timedelta(days=1)


def download_day(d: dt.date, offline: bool = False):
    """Download + unzip one day. Returns the CSV path or None when DTCC has no file (404).

    offline=True never touches the network: a day without a cached CSV raises FileNotFoundError.
    """
    name = file_name(d)
    zip_path = DTCC_DIR / (name + ".zip")
    csv_path = DTCC_DIR / (name + ".csv")
    if not csv_path.exists():
        if offline:
            raise FileNotFoundError(f"{csv_path} is not cached (offline mode; run seed_cache.py)")
        try:
            dl.fetch_to_file(BASE_URL + name + ".zip", zip_path)
        except dl.NotFound:
            return None
        with zipfile.ZipFile(zip_path) as z:
            member = csv_path.name
            if member not in z.namelist():
                raise ValueError(f"{zip_path.name}: expected member {member}, found {z.namelist()}")
            tmp = csv_path.with_name(csv_path.name + ".tmp")
            tmp.write_bytes(z.read(member))  # only bytes are read: nothing is extracted by name or run
            tmp.replace(csv_path)
    return csv_path


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        # Keep only the columns the pipeline reads (the real files have 110): pooling 20+ days of all
        # columns would need several GB. Optional columns absent from a file come back as "".
        used = [c for c in USED_COLUMNS if c in reader.fieldnames]
        return [{c: r[c] for c in used} for r in reader]


# ----------------------------------------------------------------------------- parsing helpers

def parse_amount(text: str):
    """'1,025,000' -> (1025000.0, False); '250,000,000+' -> (250000000.0, True). ValueError if bad."""
    s = (text or "").strip()
    capped = s.endswith("+")
    if capped:
        s = s[:-1]
    v = float(s.replace(",", ""))
    if not math.isfinite(v):
        raise ValueError(text)
    return v, capped


def parse_date(text: str) -> dt.date:
    return dt.date.fromisoformat((text or "").strip()[:10])


def strike_to_decimal(text: str, notation: str) -> float:
    """Strike as a decimal rate (0.045). Notation 3 decimal, 2 percent, 4 bp, '' = decimal."""
    v = float((text or "").replace(",", ""))
    n = (notation or "").strip()
    if n in ("", "3"):
        return v
    if n == "2":
        return v / 100.0
    if n == "4":
        return v / 1e4
    raise Drop(f"strike notation {n!r} unsupported (monetary)")


def event_key(row):
    return (row.get(C_EVENT_TS, ""), int(row[C_ID]))


# ----------------------------------------------------------------------------- step a: product

def is_target_product(row):
    """(ok, reason). USD European swaption on a fixed-vs-SOFR OIS swap."""
    toks = row[C_FISN].split()
    if not row[C_FISN].startswith("NA/O ") or len(toks) < 3:
        return False, "not an option product"
    if not row[C_FISN].endswith(" USD") or row[C_NOTIONAL_CCY] != "USD":
        return False, "not USD"
    style = (row.get(C_OPT_STYLE) or "").strip().upper()
    if style:
        if style not in ("EURO", "EUROPEAN"):
            return False, "not European"
    elif "Epn" not in toks:
        return False, "not European"
    if row[C_UNDERLIER] not in SOFR_OIS_UNDERLIERS:
        return False, "underlier not fixed-vs-SOFR OIS"
    return True, ""


def settlement_of(row) -> str:
    v = (row.get(C_DELIVERY) or "").strip().upper()
    return {"PHYS": "physical", "CASH": "cash", "OPTL": "optional"}.get(v, "unknown")


# ----------------------------------------------------------------------------- step b: actions

def select_versions(all_rows, candidates):
    """Resolve NEWT / CORR / MODI / EROR / TERM chains. Returns (kept, reasons).

    all_rows is every pooled row (links may pass through rows of other products); candidates are
    the rows that passed step a. See the module docstring for the rule.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in all_rows:
        find(r[C_ID])
        if r[C_ORIG]:
            parent[find(r[C_ID])] = find(r[C_ORIG])
    errored = {find(r[C_ID]) for r in all_rows if r[C_ACTION] == "EROR"}
    groups = defaultdict(list)
    for r in candidates:
        groups[find(r[C_ID])].append(r)
    # Event type of every NEWT / CORR / MODI version of a chain, over ALL pooled rows: CORR rows carry
    # an empty Event type, so the lifecycle event (e.g. NOVA) sits on the root / earlier versions.
    chain_events = defaultdict(set)
    for r in all_rows:
        if r[C_ACTION] in ("NEWT", "CORR", "MODI") and r[C_EVENT] in LIFECYCLE_EVENTS:
            chain_events[find(r[C_ID])].add(r[C_EVENT])

    reasons = Counter()
    kept = []
    for root, rows in groups.items():
        if root in errored:
            reasons["EROR (error row and its original / corrections)"] += len(rows)
            continue
        versions = sorted((r for r in rows if r[C_ACTION] in ("NEWT", "CORR", "MODI")), key=event_key)
        reasons["TERM / REVI / other lifecycle-only action"] += len(rows) - len(versions)
        if not versions:
            continue
        if chain_events.get(root):
            evs = "/".join(sorted(chain_events[root]))
            reasons[f"lifecycle chain (a version has event type {evs}; not a new market price)"] += len(versions)
            continue
        reasons["superseded by a later CORR / MODI version"] += len(versions) - 1
        kept.append(versions[-1])
    return kept, reasons


# ----------------------------------------------------------------------------- step c, d, e, f

def package_or_block_reason(row):
    if row[C_PACKAGE].strip().upper() == "TRUE" or row.get(C_PACKAGE_PRICE, "").strip() \
            or row.get(C_PACKAGE_SPREAD, "").strip():
        return "package / strategy"
    if row[C_PRIME].strip().upper() == "TRUE":
        return "prime brokerage allocation"
    if row[C_BLOCK].strip().upper() == "TRUE":
        return "block trade election"
    return None


def parse_core_fields(row, min_exec: dt.date, max_exec: dt.date):
    """Step d. Returns a dict of parsed numbers or raises Drop(reason)."""
    try:
        exec_date = parse_date(row[C_EXEC_TS])
    except ValueError:
        raise Drop("execution date missing / unparseable")
    if not (min_exec <= exec_date <= max_exec):
        raise Drop("execution date outside the pipeline window (older MODI / CORR of earlier trades)")
    try:
        strike = strike_to_decimal(row[C_STRIKE], row[C_STRIKE_NOTATION])
    except ValueError:
        raise Drop("strike missing / unparseable")
    if not strike > 0:
        raise Drop("strike not positive")
    try:
        notional, capped = parse_amount(row[C_NOTIONAL])
    except ValueError:
        raise Drop("notional missing / unparseable")
    if not notional > 0:
        raise Drop("notional not positive")
    try:
        expiry = parse_date(row[C_EXPIRY])
    except ValueError:
        raise Drop("expiration date missing / unparseable")
    try:
        maturity = parse_date(row[C_MATURITY])
    except ValueError:
        raise Drop("underlier maturity missing / unparseable")
    if expiry <= exec_date:
        raise Drop("expiration not after execution date")
    if maturity <= expiry:
        raise Drop("underlier maturity not after expiration")
    if not ((row[C_PREMIUM] or "").strip() or (row.get(C_PRICE) or "").strip()):
        raise Drop("premium missing")
    return {"trade_date": exec_date, "strike": strike, "notional": notional, "capped": capped,
            "expiry": expiry, "maturity": maturity}


def premium_per_notional(row, notional: float, trade_date: dt.date, discount):
    """Step e. Returns (price per unit notional at the trade date, forward_premium flag, kind).

    discount(date) -> P(trade date, date) is only called for a forward premium.
    """
    price_txt = (row.get(C_PRICE) or "").strip()
    pnot = (row.get(C_PRICE_NOTATION) or "").strip()
    forward = False
    if price_txt and pnot in ("2", "3", "4"):  # a quote per unit notional
        try:
            q = float(price_txt.replace(",", ""))
        except ValueError:
            raise Drop("premium quote unparseable")
        value = {"2": q / 100.0, "3": q, "4": q / 1e4}[pnot]
        kind = {"2": "quote_percent", "3": "quote_decimal", "4": "quote_bp"}[pnot]
        ccy_ok = True
    else:  # cash amount
        text = (row[C_PREMIUM] or "").strip() or price_txt
        try:
            amount, _ = parse_amount(text)
        except ValueError:
            raise Drop("premium unparseable")
        value = amount / notional
        kind = "cash_amount"
        ccy_ok = (row[C_PREMIUM_CCY] or "").strip() == "USD"
    if not ccy_ok:
        raise Drop("premium currency not USD")
    pay_txt = next(((row.get(c) or "").strip() for c in PREMIUM_DATE_COLUMNS if (row.get(c) or "").strip()), "")
    if pay_txt:
        try:
            pay = parse_date(pay_txt)
        except ValueError:
            raise Drop("premium payment date unparseable")
        if pay > trade_date + dt.timedelta(days=FORWARD_PREMIUM_DAYS):
            value *= discount(pay)
            forward = True
    if not (0.0 < value < MAX_PREMIUM_FRACTION):
        raise Drop("premium / notional outside (0, 0.2)")
    return value, forward, kind


def option_type_of(row):
    """'payer' (CALL) / 'receiver' (PUT) / None. Option Type column first, then the UPI FISN token."""
    t = (row.get(C_OPT_TYPE) or "").strip().upper()
    if t in ("CALL",):
        return "payer"
    if t in ("PUT", "PUTO"):
        return "receiver"
    if t:
        return None
    toks = row[C_FISN].split()
    tok = toks[1] if len(toks) > 1 else ""
    return {"Call": "payer", "P": "receiver", "Put": "receiver"}.get(tok)


# ----------------------------------------------------------------------------- pricing

class CurveInfo:
    """A curve (object with .df(t), t in ACT/365F years from `date`) and its horizon in years."""

    def __init__(self, curve, date: dt.date, horizon: float):
        self.curve, self.date, self.horizon = curve, date, horizon


def tenor_years(raw: float):
    """(tenor used for bucketing, number of annual payments)."""
    n = round(raw)
    if abs(raw - n) <= 0.1 and n >= 1:
        return float(n), n
    return raw, n


def annuity_forward(curve, T_e: float, n_pay: int):
    """Annual fixed leg, payments T_e + i, i = 1..n_pay (single curve): (A, F)."""
    A = sum(curve.df(T_e + i) for i in range(1, n_pay + 1))
    F = (curve.df(T_e) - curve.df(T_e + n_pay)) / A
    return A, F


VOL_UNDEFINED = "implied vol undefined (price below intrinsic or invalid)"

DAYCOUNTS = ("act360", "act365")
ACT360_SCALE = 365.0 / 360.0  # c: A360 = c A365, F360 = F365 / c, K' = c K, sigma' = c sigma360


def to_act360(F365: float, A365: float):
    """(F360, A360) of a SOFR OIS fixed leg accruing annual ACT/360, from the tau = 1 (model) values."""
    return F365 / ACT360_SCALE, A365 * ACT360_SCALE


def to_model_convention(K: float, sigma360: float):
    """(K', sigma') in the model convention (tau = 1, ACT/365F curve) of an ACT/360 trade (K, sigma360):
    A360 Bach(F360, K, sigma360) = A365 Bach(F365, K', sigma'), K' = K 365/360, sigma' = sigma360 365/360."""
    return K * ACT360_SCALE, sigma360 * ACT360_SCALE


def price_trade(mkt, trade, info: CurveInfo, fixed_daycount: str = "act365"):
    """Fill T_e, tenor, n, A, F, vol (bp) on trade (dict). Raises Drop.

    fixed_daycount 'act360': the market vol is the implied vol of the premium on (F360, A360) at the quoted
    strike; the trade then carries the model-convention strike K' (the quoted one is kept as strike_quoted),
    forward F365, annuity A365 and vol sigma' (module docstring). 'act365': no conversion."""
    if fixed_daycount not in DAYCOUNTS:
        raise ValueError(f"fixed_daycount must be one of {DAYCOUNTS}")
    T_e = mkt.act365f(info.date.isoformat(), trade["expiry"].isoformat())
    raw = mkt.act365f(trade["expiry"].isoformat(), trade["maturity"].isoformat())
    tenor, n_pay = tenor_years(raw)
    if n_pay < 1:
        raise Drop("underlying tenor below 0.5y")
    if T_e + n_pay > info.horizon:
        raise Drop("beyond the curve horizon")
    A, F = annuity_forward(info.curve, T_e, n_pay)
    K = trade["strike"]
    payer = trade["option_type"] == "payer"
    if fixed_daycount == "act360":
        F360, A360 = to_act360(F, A)
        vol = mkt.bachelier_implied_vol(trade["price"], F360, K, T_e, A360, payer)
        trade["strike_quoted"] = K
        K, vol = to_model_convention(K, vol)
        trade["strike"] = K
    else:
        vol = mkt.bachelier_implied_vol(trade["price"], F, K, T_e, A, payer)
    trade.update(T_e=T_e, tenor_raw=raw, tenor=tenor, n_pay=n_pay, annuity=A, forward=F)
    if not math.isfinite(vol):
        raise Drop(VOL_UNDEFINED)
    trade["normal_vol_bp"] = vol * 1e4
    return trade


def mapping_verdict(intr):
    """(stop, message) of the option-type guard on intrinsic_counts() output (see MAPPING_MARGIN)."""
    n_itm, n_below = intr["CALL=payer (decided)"]
    s_itm, s_below = intr["CALL=receiver (swapped)"]
    share = n_below / n_itm if n_itm else 0.0
    swapped = s_below / s_itm if s_itm else 0.0
    if n_itm and share >= MAPPING_MARGIN * swapped:
        return True, (f"STOP: {n_below} of {n_itm} in-the-money vanilla trades ({share:.0%}) are below intrinsic "
                      f"under CALL=payer, not clearly fewer than under the swapped mapping ({swapped:.0%}); "
                      f"the option-type mapping needs a decision.")
    if share > WARN_BELOW_SHARE:
        return False, (f"WARNING: {share:.0%} of in-the-money vanilla trades are below intrinsic under CALL=payer "
                       f"(swapped mapping: {swapped:.0%}); they are dropped, but labels / forwards are noisy.")
    return False, ""


def intrinsic_counts(trades):
    """Empirical check of the option-type mapping on priced-or-not trades that carry F and A.

    For each mapping (as decided / swapped): among in-the-money trades, how many are priced below
    intrinsic A*max(+-(F-K), 0). Returns dict mapping name -> (n_itm, n_below).
    """
    out = {}
    for name, flip in (("CALL=payer (decided)", False), ("CALL=receiver (swapped)", True)):
        n_itm = n_below = 0
        for t in trades:
            payer = (t["option_type"] == "payer") != flip
            intr = t["annuity"] * max((t["forward"] - t["strike"]) if payer else (t["strike"] - t["forward"]), 0.0)
            if intr > 0:
                n_itm += 1
                if t["price"] * (1 + 1e-12) < intr:
                    n_below += 1
        out[name] = (n_itm, n_below)
    return out


# ----------------------------------------------------------------------------- slices and straddles

PREMIUM_KEY_DECIMALS = 10      # premium per notional rounded to 1e-10 to identify slices of one event
STRADDLE_PREMIUM_RTOL = 1e-10  # relative premium match of a payer / receiver pair
STRADDLE_VOL_BRACKET_BP = (1e-6, 2000.0)
STRADDLE_VOL_TOL_BP = 1e-10


def collapse_slices(trades):
    """Merge rows that are slices of ONE event into one trade with summed notional.

    Slices: identical (execution timestamp, expiry, underlier maturity, strike, option type, premium per
    notional rounded to 1e-10). DTCC reports one allocated / corrected event as many rows with the same
    economics. Returns (collapsed trades, number of rows merged away). The representative keeps the
    first (lowest id) row's fields; n_rows counts the merged rows.
    """
    groups = {}
    for t in sorted(trades, key=lambda t: (t["trade_date"], t["dissem_id"])):
        key = (t["exec_ts"], t["expiry"], t["maturity"], t["strike"], t["option_type"],
               round(t["price"], PREMIUM_KEY_DECIMALS))
        groups.setdefault(key, []).append(t)
    out = []
    for ts in groups.values():
        rep = dict(ts[0])
        rep["notional"] = sum(t["notional"] for t in ts)
        rep["capped"] = any(t["capped"] for t in ts)
        rep["n_rows"] = sum(t.get("n_rows", 1) for t in ts)
        out.append(rep)
    return out, len(trades) - len(out)


BLOCK_PRICE_RTOL = 3e-4  # g5: relative premium-per-notional tolerance of one block (1e-4 .. 1e-3 give the same clusters)


def collapse_blocks(mkt, trades, rtol: float = BLOCK_PRICE_RTOL):
    """Step g5: repeated prints of one block -> ONE trade with the summed notional.

    Group on (execution date, expiry date, underlier maturity, strike, option type); inside a group sort by
    premium per notional and start a new cluster when a price differs from the previous one by more than
    rtol * max(price) (single linkage). The execution timestamp and the notional are NOT in the key (the
    timestamp separates the repeats from the slices of g2). A cluster of several prints becomes one trade
    (the first print's fields, lowest dissemination id) with notional = sum, capped = any, price =
    notional-weighted mean, n_rows = sum of the merged rows and the vol re-implied from that price on the
    trade's own (model-convention) strike, forward and annuity: vanilla Bachelier implied vol, or the
    straddle vol; a single print is returned unchanged. Returns (trades, number of prints merged away).
    """
    groups = {}
    for t in sorted(trades, key=lambda t: (t["trade_date"], t["dissem_id"])):
        groups.setdefault((t["trade_date"], t["expiry"], t["maturity"], t["strike"], t["option_type"]), []).append(t)
    out = []
    for ts in groups.values():
        by_price = sorted(ts, key=lambda t: (t["price"], t["dissem_id"]))
        clusters = [[by_price[0]]]
        for t in by_price[1:]:
            prev = clusters[-1][-1]
            if abs(t["price"] - prev["price"]) <= rtol * max(t["price"], prev["price"]):
                clusters[-1].append(t)
            else:
                clusters.append([t])
        for c in clusters:
            c.sort(key=lambda t: t["dissem_id"])
            rep = dict(c[0])
            if len(c) > 1:
                total = sum(t["notional"] for t in c)
                rep["notional"] = total
                rep["capped"] = any(t["capped"] for t in c)
                rep["n_rows"] = sum(t.get("n_rows", 1) for t in c)
                rep["price"] = sum(t["notional"] * t["price"] for t in c) / total
                if rep["option_type"] == "STRADDLE":
                    vol_bp = straddle_implied_vol_bp(mkt, rep["price"], rep["forward"], rep["strike"], rep["T_e"],
                                                     rep["annuity"])
                else:
                    vol = mkt.bachelier_implied_vol(rep["price"], rep["forward"], rep["strike"], rep["T_e"],
                                                    rep["annuity"], rep["option_type"] == "payer")
                    vol_bp = vol * 1e4
                if math.isfinite(vol_bp):
                    rep["normal_vol_bp"] = vol_bp
            out.append(rep)
    return out, len(trades) - len(out)


def straddle_price(mkt, F, K, T, A, sigma):
    """Payer + receiver Bachelier price per unit notional (annuity A, vol sigma as a decimal)."""
    return (mkt.bachelier_price(F=F, K=K, T=T, sigma=sigma, annuity=A, is_call=True)
            + mkt.bachelier_price(F=F, K=K, T=T, sigma=sigma, annuity=A, is_call=False))


def straddle_implied_vol_bp(mkt, price, F, K, T, A):
    """Implied normal vol (bp) of a straddle price; bisection (price is strictly increasing in vol)."""
    lo, hi = STRADDLE_VOL_BRACKET_BP
    if not (straddle_price(mkt, F, K, T, A, lo * 1e-4) <= price <= straddle_price(mkt, F, K, T, A, hi * 1e-4)):
        raise Drop("straddle price outside the vol bracket")
    for _ in range(200):
        if hi - lo <= STRADDLE_VOL_TOL_BP:
            break
        mid = 0.5 * (lo + hi)
        if straddle_price(mkt, F, K, T, A, mid * 1e-4) < price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pair_straddles(mkt, trades):
    """Replace payer / receiver pairs of one event by ONE straddle trade.

    Pair: opposite option type, same execution timestamp, expiry, underlier maturity, strike, notional
    and premium per notional (relative difference <= 1e-10). The straddle has option_type 'STRADDLE',
    price = sum of the two premia and the vol that reproduces it under payer + receiver Bachelier.
    Returns (trades, n_pairs_merged, n_pairs_failed); a pair whose vol cannot be inverted is dropped.
    """
    cands = defaultdict(lambda: {"payer": [], "receiver": []})
    for t in trades:
        cands[(t["exec_ts"], t["expiry"], t["maturity"], t["strike"], t["notional"])][t["option_type"]].append(t)
    skip, replace = set(), {}
    n_pairs = n_failed = 0
    for legs in cands.values():
        free = list(legs["receiver"])
        for p in legs["payer"]:
            r = next((x for x in free if abs(p["price"] - x["price"])
                      <= STRADDLE_PREMIUM_RTOL * max(p["price"], x["price"])), None)
            if r is None:
                continue
            free.remove(r)
            skip.add(id(r))
            price = p["price"] + r["price"]
            try:
                vol = straddle_implied_vol_bp(mkt, price, p["forward"], p["strike"], p["T_e"], p["annuity"])
            except Drop:
                skip.add(id(p))
                n_failed += 1
                continue
            s = dict(p)
            s.update(option_type="STRADDLE", price=price, normal_vol_bp=vol,
                     dissem_id=f"{p['dissem_id']}+{r['dissem_id']}", capped=p["capped"] or r["capped"],
                     n_rows=p.get("n_rows", 1) + r.get("n_rows", 1))
            replace[id(p)] = s
            n_pairs += 1
    out = [replace.get(id(t), t) for t in trades if id(t) not in skip]
    return out, n_pairs, n_failed


def straddle_vs_vanilla(kept):
    """Diagnostic per bucket: (expiry, tenor, median straddle vol, n straddles, median vanilla vol, n vanilla)."""
    cells = defaultdict(lambda: ([], []))
    for t in kept:
        cells[(t["expiry_bucket"], t["tenor_bucket"])][0 if t["option_type"] == "STRADDLE" else 1].append(
            t["normal_vol_bp"])
    rows = []
    for (e, n), (s, v) in sorted(cells.items()):
        if s:
            rows.append((e, n, statistics.median(s), len(s), statistics.median(v) if v else None, len(v)))
    return rows


# ----------------------------------------------------------------------------- g3b doubled straddles

STRADDLE_DOUBLED_LO, STRADDLE_DOUBLED_HI = 1.6, 2.5  # g3b: straddle vol / reference vanilla vol range that flags a doubled premium
STRADDLE_REF_MIN_VANILLAS = 3                        # g3b: minimum vanilla trades behind a reference vol (cell, then expiry bucket)


def drop_doubled_straddles(trades, lo: float = STRADDLE_DOUBLED_LO, hi: float = STRADDLE_DOUBLED_HI,
                           min_vanillas: int = STRADDLE_REF_MIN_VANILLAS):
    """Step g3b: drop the STRADDLE trades whose vol is lo .. hi times the reference vanilla vol.

    Reference vol of a straddle: the notional-weighted median (weighted_median) of the vanilla trades with a
    defined vol in its expiry x tenor grid cell (assign_expiry_bucket on T_e, POOLED_TENOR_BUCKETS within 0.5y)
    if there are >= min_vanillas of them, else in its expiry bucket (any tenor) with the same minimum, else no
    reference and the straddle is kept (check skipped). A straddle with lo <= vol / reference <= hi is flagged
    t['straddle_doubled'] = True (on a copy returned in `doubled`) and removed. Returns
    (kept trades in input order, doubled straddles [(trade, reference vol bp, level 'cell' | 'expiry')], n_skipped).
    """
    def cell_of(t):
        return assign_expiry_bucket(t["T_e"]), assign_bucket(t["tenor"], POOLED_TENOR_BUCKETS, 0.5, 0.0)

    by_cell, by_expiry = defaultdict(list), defaultdict(list)
    for t in trades:
        if t["option_type"] == "STRADDLE" or t.get("normal_vol_bp") is None:
            continue
        e, n = cell_of(t)
        if e is None:
            continue
        by_expiry[e].append(t)
        if n is not None:
            by_cell[(e, n)].append(t)

    def reference(vs):
        return weighted_median([v["normal_vol_bp"] for v in vs], [v["notional"] for v in vs])

    kept, doubled, n_skipped = [], [], 0
    for t in trades:
        if t["option_type"] != "STRADDLE":
            kept.append(t)
            continue
        e, n = cell_of(t)
        ref, level = None, None
        if e is not None:
            if n is not None and len(by_cell[(e, n)]) >= min_vanillas:
                ref, level = reference(by_cell[(e, n)]), "cell"
            elif len(by_expiry[e]) >= min_vanillas:
                ref, level = reference(by_expiry[e]), "expiry"
        if ref is None or not ref > 0:
            n_skipped += 1
            kept.append(t)
        elif lo <= t["normal_vol_bp"] / ref <= hi:
            d = dict(t)
            d["straddle_doubled"] = True
            doubled.append((d, ref, level))
        else:
            kept.append(t)
    return kept, doubled, n_skipped


# ----------------------------------------------------------------------------- buckets

def assign_bucket(x: float, buckets, abs_tol: float, rel_tol: float):
    """Nearest bucket within max(abs_tol, rel_tol * bucket) (ties -> the smaller bucket), else None."""
    b = min(buckets, key=lambda k: (abs(x - k), k))
    return b if abs(x - b) <= max(abs_tol, rel_tol * b) + 1e-12 else None


def assign_expiry_bucket(T_e: float):
    """Grid expiry whose window |T_e - b| <= expiry_tolerance(b) contains T_e (windows do not overlap;
    nearest wins at a shared edge, ties -> the smaller bucket), else None."""
    hits = [b for b in EXPIRY_BUCKETS if abs(T_e - b) <= expiry_tolerance(b) + 1e-12]
    return min(hits, key=lambda k: (abs(T_e - k), k)) if hits else None


def weighted_median(values, weights):
    """Smallest value whose cumulative weight (ascending order) is >= 50% of the total weight."""
    pairs = sorted(zip(values, weights))
    total = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= 0.5 * total - 1e-9 * total:
            return v
    raise ValueError("empty input")


def bucket_grid(trades, min_count: int = 1):
    """32-cell grid [(expiry, tenor, median vol bp or None, count, total notional)].

    A cell with fewer than min_count trades gets no vol (None); its count and notional are still reported.
    """
    cells = defaultdict(list)
    for t in trades:
        if t.get("expiry_bucket") is not None and t.get("tenor_bucket") is not None:
            cells[(t["expiry_bucket"], t["tenor_bucket"])].append(t)
    grid = []
    for e in EXPIRY_BUCKETS:
        for n in TENOR_BUCKETS:
            ts = cells.get((e, n), [])
            med = (weighted_median([t["normal_vol_bp"] for t in ts], [t["notional"] for t in ts])
                   if ts and len(ts) >= min_count else None)
            grid.append((e, n, med, len(ts), sum(t["notional"] for t in ts)))
    return grid


# ----------------------------------------------------------------------------- pipeline

def all_moneyness_stage(rep, priced, priced_raw, intr, n_merged, n_pairs, n_failed, *, max_moneyness_bp, vol_band):
    """Steps h2, i3, i2 of the Phase 7 all-moneyness output (see the module docstring); see process()."""
    if not max_moneyness_bp > 0:
        raise ValueError("max_moneyness_bp must be > 0")
    # h2: no ATM filter, only a wide moneyness window
    before = len(priced)
    pooled = [t for t in priced if abs(t["strike"] - t["forward"]) <= max_moneyness_bp * 1e-4 + 1e-12]
    rep.add(f"h2 moneyness |K-F| <= {max_moneyness_bp:g} bp (no ATM filter)", before, len(pooled),
            {"too far from the forward": before - len(pooled)} if before > len(pooled) else {})

    # i3: tag the grid cell; nothing is dropped (the surface fit reports unassigned trades itself)
    for t in pooled:
        t["expiry_bucket"] = assign_expiry_bucket(t["T_e"])
        t["tenor_bucket"] = assign_bucket(t["tenor"], POOLED_TENOR_BUCKETS, 0.5, 0.0)
    assigned = [t for t in pooled if t["expiry_bucket"] is not None and t["tenor_bucket"] is not None]
    n_exp = sum(1 for t in pooled if t["expiry_bucket"] is None)
    n_ten = sum(1 for t in pooled if t["expiry_bucket"] is not None and t["tenor_bucket"] is None)
    rep.add("i3 expiry x tenor grid cell tagged (no trade dropped)", len(pooled), len(pooled))
    rep.note(f"    i3: {len(assigned)} of {len(pooled)} trades fall in a grid cell; kept but unassigned: "
             f"{n_exp} expiry outside every window, {n_ten} tenor not within 0.5y of {list(POOLED_TENOR_BUCKETS)}")

    # i2: vol band, m from the trades inside the grid, applied to every trade
    m = None
    kept = pooled
    if vol_band:
        if vol_band <= 1.0:
            raise ValueError("vol_band must be > 1 (or 0 = off)")
        m = weighted_median([t["normal_vol_bp"] for t in assigned], [t["notional"] for t in assigned]) if assigned else 0.0
        for t in pooled:
            t["vol_outlier"] = not (m / vol_band <= t["normal_vol_bp"] <= m * vol_band)
        kept = [t for t in pooled if not t["vol_outlier"]]
        rep.add(f"i2 vol within x{vol_band:g} of the in-grid median ({m:.1f} bp)", len(pooled), len(kept),
                {"implied vol outside the band": len(pooled) - len(kept)} if len(pooled) > len(kept) else {})
    return {"report": rep, "priced": priced, "priced_raw": priced_raw, "atm": pooled, "kept": kept, "grid": [],
            "intrinsic": intr, "slices_collapsed": n_merged, "straddle_pairs": n_pairs, "straddle_failed": n_failed,
            "pooled_median_vol_bp": m}


def process(mkt, all_rows, curve_provider, *, min_exec: dt.date, max_exec: dt.date, atm_bp: float = 25.0,
            min_count: int = 1, vol_band: float = 0.0, max_moneyness_bp=None, fixed_daycount: str = "act365",
            collapse_repeat_blocks: bool = True, drop_doubled: bool = True, log=print):
    """Run steps a..i on pooled rows. curve_provider(date) -> CurveInfo or None.

    mkt is the market-helper object (STDLIB: act365f, Bachelier price / implied vol).
    Returns dict(report, priced (after g3: slices collapsed, straddles paired), priced_raw (after g),
    atm, kept (after ATM and buckets), grid, intrinsic, slices_collapsed, straddle_pairs).

    max_moneyness_bp=None runs the ATM pipeline (steps h, i, i2). A number X runs the all-moneyness
    stage instead (h2, i3, i2, see the module docstring): atm = trades after h2, kept = trades after the
    vol band (assigned to a grid cell or not), grid = [], plus pooled_median_vol_bp (the band's m).

    fixed_daycount: 'act365' (default here: the companion-project numbers, the legacy tests) or 'act360' (the
    Phase 7 run, main()'s default): module docstring, FIXED-LEG DAY COUNT. collapse_repeat_blocks runs
    step g5 (repeated prints of one block on one day -> one trade, notional summed, price notional-weighted).
    drop_doubled runs step g3b (straddles at 1.6 .. 2.5 x their cell's vanilla vol are dropped as doubled premia;
    result key 'doubled_straddles' lists them).
    """
    if fixed_daycount not in DAYCOUNTS:
        raise ValueError(f"fixed_daycount must be one of {DAYCOUNTS}")
    rep = Report()
    n0 = len(all_rows)
    seen, rows = set(), []
    for r in all_rows:
        if r[C_ID] not in seen:
            seen.add(r[C_ID])
            rows.append(r)
    rep.add("0 all rows in the pooled files (deduplicated by id)", n0, len(rows))

    # a: product
    reasons, cand = Counter(), []
    for r in rows:
        ok, why = is_target_product(r)
        if ok:
            cand.append(r)
        else:
            reasons[why] += 1
    rep.add("a USD European swaption on fixed-vs-SOFR OIS", len(rows), len(cand), reasons)

    # b: actions
    before = len(cand)
    cand, reasons = select_versions(rows, cand)
    rep.add("b actions: EROR / TERM / superseded versions / lifecycle events", before, len(cand), reasons)
    settle = Counter(settlement_of(r) for r in cand)
    log(f"  settlement field (Delivery Type) values among surviving trades: {dict(settle)}")

    # c: package / block / allocation
    before, reasons, nxt = len(cand), Counter(), []
    for r in cand:
        why = package_or_block_reason(r)
        if why:
            reasons[why] += 1
        else:
            nxt.append(r)
    cand = nxt
    rep.add("c package / strategy, allocation and block flags", before, len(cand), reasons)

    # d: required fields
    before, reasons, trades = len(cand), Counter(), []
    for r in cand:
        try:
            t = parse_core_fields(r, min_exec, max_exec)
        except Drop as e:
            reasons[str(e)] += 1
            continue
        t.update(row=r, dissem_id=r[C_ID], action=r[C_ACTION], settlement=settlement_of(r), exec_ts=r[C_EXEC_TS],
                 n_rows=1,
                 strike_notation_assumed=not (r[C_STRIKE_NOTATION] or "").strip())
        trades.append(t)
    rep.add("d strike, premium, notional, expiry, underlier maturity present", before, len(trades), reasons)

    # curves (cached per execution date)
    cache = {}

    def curve_for(d):
        if d not in cache:
            cache[d] = curve_provider(d)
        return cache[d]

    # e: premium
    before, reasons, nxt = len(trades), Counter(), []
    for t in trades:
        info = curve_for(t["trade_date"])
        try:
            if info is None:
                raise Drop("no Eris curve for the trade date")
            t["price"], t["forward_premium"], t["premium_kind"] = premium_per_notional(
                t["row"], t["notional"], t["trade_date"],
                lambda pay, info=info: info.curve.df(mkt.act365f(info.date.isoformat(), pay.isoformat())))
            nxt.append(t)
        except Drop as e:
            reasons[str(e)] += 1
    trades = nxt
    rep.add("e premium in USD, per unit notional, 0 < p < 0.2", before, len(trades), reasons)
    log(f"  premium kinds: {dict(Counter(t['premium_kind'] for t in trades))}; "
        f"forward premiums PV'd: {sum(t['forward_premium'] for t in trades)}; "
        f"capped notionals kept: {sum(t['capped'] for t in trades)}")

    # f: option type
    before, reasons, nxt = len(trades), Counter(), []
    for t in trades:
        t["option_type"] = option_type_of(t["row"])
        if t["option_type"] is None:
            reasons["unknown option type (Opt / empty)"] += 1
        else:
            nxt.append(t)
    trades = nxt
    rep.add("f option type known (CALL=payer, PUT=receiver)", before, len(trades), reasons)

    # g: pricing. A trade whose single-option vol is undefined is KEPT here (normal_vol_bp None): it
    # may be one leg of a straddle that reports half the straddle premium per leg, where the
    # in-the-money leg alone is below intrinsic. Vanilla vol failures are dropped at g4, after pairing.
    before, reasons, priced = len(trades), Counter(), []
    for t in trades:
        info = curve_for(t["trade_date"])
        t["curve_date"] = info.date.isoformat()
        try:
            price_trade(mkt, t, info, fixed_daycount)
        except Drop as e:
            if str(e) != VOL_UNDEFINED:
                reasons[str(e)] += 1
                continue
            t["normal_vol_bp"] = None
        priced.append(t)
    rep.add("g Eris curve, forward / annuity (vol inversion checked at g4)", before, len(priced), reasons)

    # g2: slices of one event -> one trade (summed notional)
    priced_raw = priced
    before = len(priced)
    priced, n_merged = collapse_slices(priced)
    rep.add("g2 slices of one event -> 1 trade (summed notional)",
            before, len(priced), {"slice of an event already counted": n_merged} if n_merged else {})

    # g3: payer + receiver pairs of one event -> one straddle
    before = len(priced)
    priced, n_pairs, n_failed = pair_straddles(mkt, priced)
    sreasons = {}
    if n_pairs:
        sreasons["payer + receiver pair merged into one straddle"] = n_pairs
    if n_failed:
        sreasons["straddle vol inversion failed (both legs dropped)"] = 2 * n_failed
    rep.add("g3 payer + receiver pair of one event -> 1 straddle",
            before, len(priced), sreasons)

    # g3b: straddles whose vol is 1.6 .. 2.5 x their cell's vanilla vol: a reporter that gives the full straddle premium
    # on each leg makes g3 sum it twice; dropped (which convention was used cannot be told)
    doubled = []
    if drop_doubled:
        before = len(priced)
        priced, doubled, n_skipped = drop_doubled_straddles(priced)
        rep.add("g3b straddle at 1.6-2.5x its cell's vanilla vol (doubled premium) dropped", before, len(priced),
                {"straddle_doubled": len(doubled)} if doubled else {})
        log(f"  g3b: {len(doubled)} doubled straddle(s) dropped ("
            f"{sum(1 for _, _, lv in doubled if lv == 'cell')} against a cell reference, "
            f"{sum(1 for _, _, lv in doubled if lv == 'expiry')} against an expiry-bucket reference); "
            f"{n_skipped} straddle(s) without a reference vol kept unchecked")

    # g4: vanilla (unpaired) trades need a defined single-option implied vol. The option-type check
    # runs here, on vanilla trades only: straddle legs would otherwise count as violations.
    intr = intrinsic_counts([t for t in priced if t["option_type"] != "STRADDLE"])
    for name, (n_itm, n_below) in intr.items():
        log(f"  intrinsic check {name}: {n_below} of {n_itm} in-the-money vanilla trades priced below intrinsic")
    before = len(priced)
    priced = [t for t in priced if t["normal_vol_bp"] is not None]
    rep.add("g4 vanilla Bachelier implied vol defined", before, len(priced),
            {VOL_UNDEFINED: before - len(priced)} if before > len(priced) else {})

    # g5: repeated prints of one block (same day, strike, expiry, maturity, type, price) -> one trade, summed notional
    if collapse_repeat_blocks:
        before = len(priced)
        priced, n_blocks = collapse_blocks(mkt, priced)
        rep.add("g5 repeated prints of one block -> 1 trade (summed notional)", before, len(priced),
                {"repeat of a block already counted": n_blocks} if n_blocks else {})

    if max_moneyness_bp is not None:
        out = all_moneyness_stage(rep, priced, priced_raw, intr, n_merged, n_pairs, n_failed,
                                  max_moneyness_bp=max_moneyness_bp, vol_band=vol_band)
        out["doubled_straddles"] = [d for d, _, _ in doubled]
        return out

    # h: ATM
    before = len(priced)
    atm = [t for t in priced if abs(t["strike"] - t["forward"]) <= atm_bp * 1e-4 + 1e-12]
    rep.add(f"h near ATM |K-F| <= {atm_bp:g} bp", before, len(atm), {"too far from ATM": before - len(atm)})

    # i: buckets
    before, reasons, kept = len(atm), Counter(), []
    for t in atm:
        eb = assign_expiry_bucket(t["T_e"])
        tb = assign_bucket(t["tenor"], TENOR_BUCKETS, 0.5, 0.0)
        t["expiry_bucket"], t["tenor_bucket"] = eb, tb
        if eb is None:
            reasons["expiry not within tolerance of a grid expiry"] += 1
        elif tb is None:
            reasons["tenor not within 0.5y of a grid tenor"] += 1
        else:
            kept.append(t)
    rep.add("i inside an expiry x tenor bucket", before, len(kept), reasons)

    # i2: implied-vol plausibility. Real DTCC rows include premia that are no price of the stated
    # option (e.g. 6 bp of notional for an ATM 1y x 2y, straddles quoting the full straddle premium
    # on each leg); a cell median over 1-5 trades cannot absorb them. With vol_band = X > 1, a
    # trade is dropped when its vol is outside [m / X, m * X], m = notional-weighted median vol of
    # ALL bucketed trades (one cross-sectional prior, not tuned per cell). 0 = off.
    if vol_band:
        if vol_band <= 1.0:
            raise ValueError("vol_band must be > 1 (or 0 = off)")
        m = weighted_median([t["normal_vol_bp"] for t in kept], [t["notional"] for t in kept]) if kept else 0.0
        before = len(kept)
        for t in kept:
            t["vol_outlier"] = not (m / vol_band <= t["normal_vol_bp"] <= m * vol_band)
        kept = [t for t in kept if not t["vol_outlier"]]
        rep.add(f"i2 vol within x{vol_band:g} of the all-bucket median ({m:.1f} bp)", before, len(kept),
                {"implied vol outside the band": before - len(kept)} if before > len(kept) else {})
    return {"report": rep, "priced": priced, "priced_raw": priced_raw, "atm": atm, "kept": kept,
            "grid": bucket_grid(kept, min_count), "intrinsic": intr, "slices_collapsed": n_merged,
            "straddle_pairs": n_pairs, "straddle_failed": n_failed, "doubled_straddles": [d for d, _, _ in doubled]}


# ----------------------------------------------------------------------------- outputs

TRADE_COLUMNS = ("trade_date", "curve_date", "dissem_id", "action", "option_type", "settlement", "expiry_date",
                 "maturity_date", "expiry_years", "tenor_years_raw", "tenor_years", "strike", "forward",
                 "moneyness_bp", "annuity", "notional", "capped_notional", "premium_per_notional",
                 "premium_kind", "forward_premium", "normal_vol_bp", "atm", "expiry_bucket", "tenor_bucket",
                 "n_rows", "vol_outlier")


def write_trades(path, priced, atm_bp):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TRADE_COLUMNS)
        for t in sorted(priced, key=lambda t: (t["trade_date"], t["dissem_id"])):
            mny = (t["strike"] - t["forward"]) * 1e4
            w.writerow([t["trade_date"], t["curve_date"], t["dissem_id"], t["action"], t["option_type"],
                        t["settlement"], t["expiry"], t["maturity"], f"{t['T_e']:.6f}", f"{t['tenor_raw']:.6f}",
                        f"{t['tenor']:.6f}", f"{t['strike']:.8f}", f"{t['forward']:.8f}", f"{mny:.3f}",
                        f"{t['annuity']:.8f}", f"{t['notional']:.0f}", int(t["capped"]), f"{t['price']:.10f}",
                        t["premium_kind"], int(t["forward_premium"]), f"{t['normal_vol_bp']:.4f}",
                        int(abs(mny) <= atm_bp + 1e-9), t.get("expiry_bucket") or "", t.get("tenor_bucket") or "", t.get("n_rows", 1),
                        int(t.get("vol_outlier", False))])


def write_grid(path, grid):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write("expiry_years,tenor_years,normal_vol_bp,count\n")
        for e, n, med, cnt, _ in grid:
            f.write(f"{e},{n},{'' if med is None else f'{med:.4f}'},{cnt}\n")


SERIES_COLORS = {1: "#0072B2", 2: "#E69F00", 5: "#009E73", 10: "#CC79A7"}  # Okabe-Ito


def write_svg(path, grid, title):
    """Hand-written SVG: vol (bp) vs expiry, one polyline per tenor, dot area proportional to count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    W, H, L, R, T, B = 720, 440, 64, 130, 50, 56
    vols = [m for _, _, m, _, _ in grid if m is not None]
    lo = math.floor((min(vols) - 10) / 10) * 10 if vols else 0
    hi = math.ceil((max(vols) + 10) / 10) * 10 if vols else 100
    max_cnt = max([c for _, _, _, c, _ in grid] + [1])

    def sx(e):
        # sqrt scale: the short expiries (3m, 6m) stay readable next to 10y
        return L + (math.sqrt(e) - 0.4) / (math.sqrt(10.0) - 0.4) * (W - L - R)

    def sy(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="24" font-size="15" font-weight="bold">{title}</text>']
    step = 10 if hi - lo <= 100 else 20
    for v in range(int(lo), int(hi) + 1, step):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e0e0e0"/>')
        s.append(f'<text x="{L - 8}" y="{sy(v) + 4:.1f}" text-anchor="end">{v}</text>')
    for e in EXPIRY_BUCKETS:
        s.append(f'<line x1="{sx(e):.1f}" x2="{sx(e):.1f}" y1="{T}" y2="{H - B}" stroke="#f0f0f0"/>')
        s.append(f'<text x="{sx(e):.1f}" y="{H - B + 18}" text-anchor="middle">{e}y</text>')
    s.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 12}" text-anchor="middle">option expiry</text>')
    s.append(f'<text transform="translate(16 {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle">'
             f'ATM normal vol (bp)</text>')
    s.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#999"/>')
    for k, n in enumerate(TENOR_BUCKETS):
        pts = [(e, m, c) for e, nn, m, c, _ in grid if nn == n and m is not None]
        col = SERIES_COLORS[n]
        if len(pts) > 1:
            s.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.5" stroke-opacity="0.6" points="' +
                     " ".join(f"{sx(e):.1f},{sy(m):.1f}" for e, m, _ in pts) + '"/>')
        for e, m, c in pts:
            r = 3.0 + 9.0 * math.sqrt(c / max_cnt)  # area grows linearly with the trade count
            s.append(f'<circle cx="{sx(e):.1f}" cy="{sy(m):.1f}" r="{r:.1f}" fill="{col}" fill-opacity="0.75" '
                     f'stroke="#ffffff"><title>expiry {e}y, tenor {n}y: {m:.1f} bp, {c} trades</title></circle>')
        ly = T + 14 + 18 * k
        s.append(f'<circle cx="{W - R + 18}" cy="{ly}" r="5" fill="{col}"/>')
        s.append(f'<text x="{W - R + 30}" y="{ly + 4}">tenor {n}y</text>')
    s.append(f'<text x="{W - R + 12}" y="{T + 104}" font-size="11" fill="#555">dot area ~ trade count</text>')
    s.append(f'<text x="{W - R + 12}" y="{T + 119}" font-size="11" fill="#555">(max {max_cnt})</text>')
    s.append("</svg>")
    path.write_text("\n".join(s) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- main

def latest_eris_date():
    dates = sorted(p.name for p in ERIS_DIR.glob("Eris_????????_EOD_DiscountFactors_SOFR.csv"))
    if not dates:
        raise SystemExit("No Eris files in data/eris/ (run python/rvx_data/rvx_eris_curve.py or seed_cache.py first).")
    n = dates[-1][5:13]
    return dt.date(int(n[:4]), int(n[4:6]), int(n[6:8]))


def make_curve_provider(mkt, offline: bool = False):
    """Eris curve for a date, or the previous available date (<= 4 calendar days back), recorded.

    offline=True never downloads: a missing file is only looked up further back (a holiday, as online).
    """

    def provider(d: dt.date):
        for back in range(MAX_CURVE_LOOKBACK_DAYS + 1):
            day = d - dt.timedelta(days=back)
            path = ERIS_DIR / eris_curve.dated_name(day)
            if not path.exists() and day.weekday() < 5 and not offline:
                eris_curve.download_date(day)
            if path.exists():
                e = mkt.load_eris_discount_factors(path)
                return CurveInfo(e["curve"], dt.date.fromisoformat(e["valuation_date"]), e["times"][-1])
        return None

    return provider


# ----------------------------------------------------------------------------- all-moneyness output

POOLED_TRADE_COLUMNS = ("execution_date", "expiry_years", "tenor_years", "strike", "forward", "annuity",
                        "moneyness_bp", "normal_vol_bp", "notional", "capped", "option_type")


def pooled_cell_counts(trades):
    """{(expiry bucket, tenor bucket): number of trades} over the trades inside the pooled grid."""
    counts = Counter()
    for t in trades:
        if t.get("expiry_bucket") is not None and t.get("tenor_bucket") is not None:
            counts[(t["expiry_bucket"], t["tenor_bucket"])] += 1
    return counts


def write_pooled_trades(path, trades, header_lines):
    """The all-moneyness trade file: `# ` header comment lines, then POOLED_TRADE_COLUMNS, sorted by
    execution date and dissemination id. strike / forward / annuity carry 10 decimals, vol 4 (bp)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        for line in header_lines:
            f.write(("# " + line).rstrip() + "\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(POOLED_TRADE_COLUMNS)
        for t in sorted(trades, key=lambda t: (t["trade_date"], t["dissem_id"])):
            w.writerow([t["trade_date"], f"{t['T_e']:.6f}", f"{t['tenor']:.6f}", f"{t['strike']:.10f}",
                        f"{t['forward']:.10f}", f"{t['annuity']:.10f}", f"{(t['strike'] - t['forward']) * 1e4:.3f}",
                        f"{t['normal_vol_bp']:.4f}", f"{t['notional']:.0f}", int(t["capped"]), t["option_type"]])


def pooled_header(res, args, days, date):
    """Header comment lines (without the '# ') of the all-moneyness file: source, date, window, filter counts."""
    lines = [
        "rvx Phase 7: cleaned USD swaption trades, ALL moneyness, for the pooled SABR surface fit.",
        "Source: DTCC public price dissemination (CFTC cumulative RATES reports, pddata.dtcc.com), each trade priced",
        "  on the Eris Futures USD SOFR end-of-day discount factors (files.erisfutures.com) of its execution date",
        "  (single curve, annual fixed leg, payments T_e + i). Raw files are not committed; these are derived numbers.",
    ]
    if args.fixed_daycount == "act360":
        lines += [
            "Day count: real SOFR OIS fixed legs accrue annual ACT/360, the library prices with tau = 1 on an ACT/365F curve. Every trade is",
            "  converted exactly (c = 365/360): market vol sigma360 from the premium on (F360 = F365 / c, A360 = c A365) at the quoted strike K;",
            "  written strike K' = c K, forward F365, annuity A365, vol sigma' = c sigma360 (same price), moneyness = K' - F365.",
        ]
    lines += [
        f"As-of date: {date:%Y-%m-%d}. Pooling window: {len(days)} business days {min(days):%Y-%m-%d} .. {max(days):%Y-%m-%d}"
        f" (execution dates from {min(days) - dt.timedelta(days=3):%Y-%m-%d}: a Monday file holds weekend-reported trades).",
        f"Generated by python/rvx_data/rvx_dtcc_swaptions.py --date {date:%Y-%m-%d} --days {args.days} "
        f"--max-moneyness-bp {args.max_moneyness_bp:g} --vol-band {args.vol_band:g} --fixed-daycount {args.fixed_daycount}"
        + (" --no-collapse-blocks" if args.no_collapse_blocks else "")
        + (" --no-drop-doubled-straddles" if args.no_drop_doubled_straddles else ""),
        "Filter steps, rows before -> after (steps a..g5, g3b included, as documented in the pipeline docstring; h2 replaces the ATM",
        "filter; i3 only tags the expiry x tenor grid cell, off-grid trades are kept and reported as unassigned by the fit):",
    ]
    for label, before, after, reasons in res["report"].steps:
        lines.append(f"  {label}: {before} -> {after}")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"      dropped {v}  {k}")
    for text in res["report"].notes:
        lines.append(text.strip())
    kept = res["kept"]
    kinds = Counter(t["option_type"] for t in kept)
    lines.append(f"Final: {len(kept)} trades ({kinds['payer']} payers, {kinds['receiver']} receivers, "
                 f"{kinds['STRADDLE']} straddles); {sum(1 for t in kept if t['capped'])} with a capped notional.")
    conv = "model convention, " if args.fixed_daycount == "act360" else ""
    lines.append("Columns: execution_date, expiry_years = act365f(curve date, expiry), tenor_years (rounded to an integer "
                 "year within 0.1y, else raw),")
    lines.append(f"  strike / forward (decimal rates; {conv}see the day-count note), annuity (annual fixed leg, per unit notional), "
                 f"moneyness_bp = (K - F) in bp, normal_vol_bp (Bachelier, {conv.rstrip(', ') or 'as quoted'}),")
    lines.append("  notional (the disseminated value, capped = 1 when it is the dissemination cap '+'), option_type "
                 "payer / receiver / STRADDLE (payer + receiver pair of one event).")
    return lines


def print_pooled_summary(res):
    """Cell counts over the pooled grid and the moneyness distribution of the final trades."""
    kept = res["kept"]
    counts = pooled_cell_counts(kept)
    print("\ntrades per grid cell (rows expiry, columns tenor):")
    print(f"{'expiry':>8}" + "".join(f"{n:>6}" for n in POOLED_TENOR_BUCKETS))
    for e in EXPIRY_BUCKETS:
        print(f"{e:>8}" + "".join(f"{counts.get((e, n), 0):>6}" for n in POOLED_TENOR_BUCKETS))
    n_in = sum(counts.values())
    print(f"{n_in} of {len(kept)} final trades are inside the grid; cells with >= 8 trades: "
          f"{sum(1 for c in counts.values() if c >= 8)}, with >= 3: {sum(1 for c in counts.values() if c >= 3)}, "
          f"non-empty: {len(counts)}")
    mny = sorted((t["strike"] - t["forward"]) * 1e4 for t in kept)
    if mny:
        q = lambda p: mny[min(len(mny) - 1, int(p * (len(mny) - 1) + 0.5))]  # noqa: E731
        print("moneyness (K - F, bp) quantiles 0/5/25/50/75/95/100%: " + "  ".join(f"{q(p):.1f}" for p in (0, .05, .25, .5, .75, .95, 1)))
        bands = ((0, 25), (25, 50), (50, 100), (100, 200.0000001))
        print("trades by |K - F|: " + "  ".join(
            f"{lo}-{int(hi)}bp {sum(1 for x in mny if lo <= abs(x) < hi)}" for lo, hi in bands))
        print(f"ITM / OTM sides: K < F {sum(1 for x in mny if x < 0)}, K > F {sum(1 for x in mny if x > 0)}, K = F {sum(1 for x in mny if x == 0)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", type=dt.date.fromisoformat, help="trade date YYYY-MM-DD (default: latest Eris date)")
    ap.add_argument("--days", type=int, default=5, help="dissemination days to pool, newest = --date (default 5)")
    ap.add_argument("--atm-bp", type=float, default=25.0, help="keep |K - F| <= this many bp (default 25)")
    ap.add_argument("--min-count", type=int, default=3,
                    help="cells with fewer trades get an empty vol, count still written (default 3)")
    ap.add_argument("--vol-band", type=float, default=2.0,
                    help="drop trades whose vol is outside [m/X, m*X], m = all-bucket median (default 2; 0 = off)")
    ap.add_argument("--max-moneyness-bp", type=float, default=None,
                    help="all-moneyness stage: keep |K - F| <= this many bp and write market/real/swaption_trades_<date>_<days>d.csv "
                         "(replaces the ATM filter, the buckets and the legacy grid outputs)")
    ap.add_argument("--out", type=Path, default=None, help="output file of the all-moneyness stage")
    ap.add_argument("--fixed-daycount", choices=DAYCOUNTS, default="act360",
                    help="fixed-leg accrual of the quoted swaps: act360 (real SOFR OIS; converted to the model "
                         "convention tau = 1 on ACT/365F, see the docstring) or act365 (no conversion) (default act360)")
    ap.add_argument("--no-collapse-blocks", action="store_true",
                    help="skip step g5 (repeated prints of one block on one day -> one trade, summed notional)")
    ap.add_argument("--no-drop-doubled-straddles", action="store_true",
                    help="skip step g3b (straddles at 1.6 - 2.5 x their cell's vanilla vol, i.e. a doubled premium, are dropped)")
    ap.add_argument("--offline", action="store_true", help="never use the network; cached files only")
    args = ap.parse_args(argv)
    mkt = STDLIB
    date = args.date or latest_eris_date()

    all_rows, days = [], []
    for d in previous_weekdays(date, args.days):
        p = download_day(d, offline=args.offline)
        if p is None:
            print(f"{d}: no DTCC file (holiday or not yet published)")
            continue
        rows = read_rows(p)
        print(f"{d}: {p.name}, {len(rows)} rows")
        all_rows += rows
        days.append(d)
    if not days:
        print("No DTCC files available.", file=sys.stderr)
        return 1
    min_exec = min(days) - dt.timedelta(days=3)  # a Monday file can hold weekend-reported Friday trades
    res = process(mkt, all_rows, make_curve_provider(mkt, offline=args.offline), min_exec=min_exec, max_exec=date,
                  atm_bp=args.atm_bp, vol_band=args.vol_band, min_count=args.min_count,
                  max_moneyness_bp=args.max_moneyness_bp, fixed_daycount=args.fixed_daycount,
                  collapse_repeat_blocks=not args.no_collapse_blocks, drop_doubled=not args.no_drop_doubled_straddles)
    print()
    res["report"].print()
    print(f"\nslice rows collapsed into their event: {res['slices_collapsed']}; "
          f"straddle pairs found: {res['straddle_pairs']} (failed inversions: {res['straddle_failed']})")
    in_grid = [t for t in res["kept"] if t.get("expiry_bucket") is not None and t.get("tenor_bucket") is not None]
    diag = straddle_vs_vanilla(in_grid)
    if diag:
        print("straddle vs vanilla median vol per bucket (diagnostic only):")
        print(f"{'expiry':>7}{'tenor':>7}{'straddle_bp':>13}{'n_str':>7}{'vanilla_bp':>12}{'n_van':>7}")
        for e, n, sv, ns, vv, nv in diag:
            print(f"{e:>7}{n:>7}{sv:>13.2f}{ns:>7}{'' if vv is None else f'{vv:.2f}':>12}{nv:>7}")

    stop, msg = mapping_verdict(res["intrinsic"])
    if msg:
        print(f"\n{msg}", file=sys.stderr)
    if stop:
        return 3

    tag = f"{date:%Y-%m-%d}"
    if args.max_moneyness_bp is not None:
        print_pooled_summary(res)
        out = args.out or REAL_DIR / f"swaption_trades_{tag}_{args.days}d.csv"
        write_pooled_trades(out, res["kept"], pooled_header(res, args, days, date))
        print(f"\nwrote {len(res['kept'])} trades to {out}")
        return 0
    write_trades(DERIVED_DIR / f"swaption_trades_{tag}.csv", res["priced"], args.atm_bp)
    write_grid(DERIVED_DIR / f"swaption_normal_vols_{tag}.csv", res["grid"])
    write_svg(DERIVED_DIR / f"swaption_vols_{tag}.svg", res["grid"],
              f"DTCC USD ATM swaption normal vols, {tag} (+{len(days) - 1} previous days)")
    print("\nbucket grid (notional-weighted median normal vol):")
    print(f"{'expiry':>7}{'tenor':>7}{'vol_bp':>9}{'count':>7}{'notional_mm':>13}")
    for e, n, med, cnt, notl in res["grid"]:
        print(f"{e:>7}{n:>7}{'' if med is None else f'{med:.2f}':>9}{cnt:>7}{notl / 1e6:>13.0f}")
    filled = sum(1 for g in res["grid"] if g[2] is not None)
    print(f"\n{filled} of {len(res['grid'])} buckets filled; outputs in {DERIVED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
