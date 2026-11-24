"""Phase 7 report: the Phase 6 reserve study on a real market (standard library only, no matplotlib).

    C:/msys64/ucrt64/bin/python.exe python/run_real_report.py [results_dir]

Reads the CSVs of rvx_real_reserve_demo (default results/real/) -- reserve_*.csv and kappa_implied.csv (the Phase 6 set), real_cube.csv, real_fit_trades.csv, real_smiles.csv,
real_fit_summary.csv, real_cell_diagnostics.csv, real_support.csv, real_robustness.csv, real_fill_sensitivity.csv, real_vs_synthetic.csv, real_curve_check.csv (+ the _5d cube) -- the filter counts in the headers of
market/real/swaption_trades_*.csv, the par curve market/real/sofr_par_*.csv and the committed Phase 6 results (results/reserve_book.csv, reserve_models.csv). Writes next to the CSVs:
  real_report.md                 the numbers in tables and the Phase 6 verdicts (held / not held / not testable, each with the rule and the reason);
  real_cube_heatmap.svg          the expiry x tenor cube: observed cells (trade count, fitted ATM vol) vs filled cells (interpolated / extrapolated);
  real_smile_<cell>.svg          the best-populated observed cells: trades (dot area ~ fit weight), pooled fit line, per-cell Phase 1 fit line where there is one;
  real_residuals.svg             fit residual (model - market, bp of vol) against moneyness K - F;
  real_kappa_rmse_<trade>.svg    per Bermudan: RMSE of the secondary set vs the LGM kappa with the admissible band (the Phase 6 chart on the real cube).

Colours as in run_reserve_report.py (dataviz reference slots 1 and 2: blue / orange, neutral grey for filled-by-extrapolation), light and dark surfaces, a hover title on every mark.
"""
import csv
import math
import pathlib
import re
import statistics
import sys
from xml.sax.saxutils import escape

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_reserve_report as rr  # noqa: E402  (shared helpers: theme, ticks, legend, kappa chart, tables)

FONT = rr.FONT
num, slug, f2, md_table, nice_ticks = rr.num, rr.slug, rr.f2, rr.md_table, rr.nice_ticks
SUPPORT_MIN = 0.20          # verdict basis, part 1: a Bermudan's strip needs at least this share of its interpolation weight on observed cells ...
# ... and part 2: its kappa* under BOTH alternative fills (nearest observed cell, inverse distance) stays inside its spec-fill band (real_fill_sensitivity.csv).
GROSS_BP = 50.0             # a used trade with |residual| above this is a gross print (real_fit_trades.csv column `gross`)
NODE_DRIFT = 0.05           # |ln(T / node expiry)| above this: the trade is priced at its own T, away from the node its cell ATM vol belongs to
SPREAD_RATIO = 0.50         # verdict (c): "far below" = normalised spread <= this share of the raw spread
DOMINANCE = 0.50            # verdict (a): "dominates" = the kappa band is at least this share of the reserve
MOST = 0.50                 # verdict (b): "most variants fail" = fewer than this share admitted
DIVERSIFICATION = 0.50      # verdict (d): "strongly" = the netted reserve is at least this share below the sum

EXTRA_CSS = (".obs{fill:var(--s1)}.fint{fill:var(--s2)}.fext{fill:var(--grid)}.dot{fill:var(--s1);fill-opacity:.5;stroke:var(--s1);stroke-width:1}"
             ".dot2{fill:var(--s2);fill-opacity:.5;stroke:var(--s2);stroke-width:1}.l2{stroke:var(--s2);fill:none}.sep{stroke:var(--surface);stroke-width:2}")


def rd(path, allow_empty=False):
    """CSV with '#' comment lines skipped; [] for a header-only file when allow_empty."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(line for line in f if line.strip() and not line.startswith("#"))]
    header, out = rows[0], []
    for r in rows[1:]:
        if len(r) != len(header):
            raise ValueError(f"{path}: row with {len(r)} fields, header has {len(header)}")
        out.append(dict(zip(header, r)))
    if not out and not allow_empty:
        raise ValueError(f"{path}: no data rows")
    return out


def svg_wrap(w, h, title, subtitle, parts):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' role='img'><title>{escape(title)}</title>"
            f"<desc>{escape(subtitle)}</desc>{rr.theme_css()}<style>{EXTRA_CSS}</style><rect width='100%' height='100%' class='bg'/>{''.join(parts)}</svg>")


def pct(x, d=0):
    return "n/a" if not math.isfinite(x) else f"{100 * x:.{d}f}%"


# ---- charts -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def heatmap(cube):
    exps = sorted({num(r["expiry_years"]) for r in cube})
    tens = sorted({num(r["tenor_years"]) for r in cube})
    by = {(num(r["expiry_years"]), num(r["tenor_years"])): r for r in cube}
    cw, ch, L, T = 108, 54, 86, 132
    W, H = L + cw * len(tens) + 24, T + ch * len(exps) + 44
    nmax = max(int(r["count"]) for r in cube if r["observed"] == "1")
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>Cube cells: observed (own trades) vs filled</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>cell text: assigned trades and fitted / filled ATM normal vol (bp); expiry down, tenor across</text>"]
    for k, (cls, op, name) in enumerate((("obs", .6, "observed (>= 3 trades, one within +-50 bp): fitted ATM vol, shade ~ trade count"), ("fint", .4, "filled, interpolated inside the observed hull"),
                                         ("fext", 1.0, "filled, (partly) flat extrapolation"))):
        parts.append(f"<rect x='{L}' y='{58 + 18 * k}' width='12' height='12' class='{cls}' fill-opacity='{op}'/><text x='{L + 18}' y='{69 + 18 * k}' class='t1' font-size='11' {FONT}>{escape(name)}</text>")
    for j, tn in enumerate(tens):
        parts.append(f"<text x='{L + cw * (j + .5)}' y='{T - 10}' text-anchor='middle' class='t2' font-size='12' {FONT}>{tn:g}y</text>")
    for i, ex in enumerate(exps):
        parts.append(f"<text x='{L - 10}' y='{T + ch * (i + .5) + 4}' text-anchor='end' class='t2' font-size='12' {FONT}>{ex:g}y</text>")
        for j, tn in enumerate(tens):
            r = by[(ex, tn)]
            x, y = L + cw * j, T + ch * i
            m = r["method"].lower()
            n = int(r["count"])
            if r["observed"] == "1":
                cls, op = "obs", .25 + .6 * math.log1p(n) / math.log1p(nmax)
                l1 = f"n = {n}"
            elif m == "interp":
                cls, op, l1 = "fint", .4, f"interp ({n})"
            else:
                cls, op, l1 = "fext", 1.0, f"extrap ({n})"
            title = (f"expiry {ex:g}y x tenor {tn:g}y: {r['method']}, {n} assigned trades, ATM vol {num(r['atm_vol_bp']):.1f} bp, rho {num(r['rho']):.3f}, nu {num(r['nu']):.4f}"
                     + (f", weighted RMSE {num(r['rmse_bp']):.1f} bp" if r["observed"] == "1" else ""))
            parts.append(f"<rect x='{x}' y='{y}' width='{cw}' height='{ch}' class='{cls} sep' fill-opacity='{op:.2f}'><title>{escape(title)}</title></rect>"
                         f"<text x='{x + cw / 2}' y='{y + 22}' text-anchor='middle' class='t1' font-size='12' font-weight='600' {FONT}>{escape(l1)}</text>"
                         f"<text x='{x + cw / 2}' y='{y + 40}' text-anchor='middle' class='t1' font-size='12' {FONT}>{num(r['atm_vol_bp']):.1f} bp</text>")
    return svg_wrap(W, H, "Cube cells observed vs filled", "expiry x tenor grid of the real cube", parts)


def scatter_frame(W, H, L, R, T, B, xlo, xhi, ylo, yhi, xlabel, ylabel):
    pw, ph = W - L - R, H - T - B
    sx = lambda x: L + (x - xlo) / (xhi - xlo) * pw  # noqa: E731
    sy = lambda y: T + ph - (y - ylo) / (yhi - ylo) * ph  # noqa: E731
    parts = []
    for t in nice_ticks(ylo, yhi, 6):
        if ylo - 1e-9 <= t <= yhi + 1e-9:
            parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(t):.1f}' y2='{sy(t):.1f}' class='grid'/>"
                         f"<text x='{L - 8}' y='{sy(t) + 4:.1f}' text-anchor='end' class='t2' font-size='11' {FONT}>{t:g}</text>")
    for t in nice_ticks(xlo, xhi, 8):
        if xlo - 1e-9 <= t <= xhi + 1e-9:
            parts.append(f"<text x='{sx(t):.1f}' y='{T + ph + 18}' text-anchor='middle' class='t2' font-size='11' {FONT}>{t:g}</text>")
    parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{T + ph}' y2='{T + ph}' class='axis'/>")
    parts.append(f"<text x='{L + pw / 2}' y='{H - 10}' text-anchor='middle' class='t2' font-size='11' {FONT}>{escape(xlabel)}</text>")
    parts.append(f"<text x='14' y='{T + ph / 2}' text-anchor='middle' class='t2' font-size='11' {FONT} transform='rotate(-90 14 {T + ph / 2})'>{escape(ylabel)}</text>")
    return sx, sy, parts


def radius(w, wmax):
    return 3.0 + 8.0 * math.sqrt(max(w, 0.0) / wmax) if wmax > 0 else 4.0


def smile_chart(cell, trades, smile):
    ex, tn = num(cell["expiry_years"]), num(cell["tenor_years"])
    W, H, L, R, T, B = 820, 420, 74, 24, 96, 56
    pooled = [(num(r["offset_bp"]), num(r["pooled_vol_bp"])) for r in smile if math.isfinite(num(r["pooled_vol_bp"]))]
    own = [(num(r["offset_bp"]), num(r["cell_fit_vol_bp"])) for r in smile if math.isfinite(num(r["cell_fit_vol_bp"]))]
    ys = [t[1] for t in trades] + [p[1] for p in pooled] + [p[1] for p in own]
    lo, hi = min(ys), max(ys)
    pad = 0.08 * (hi - lo + 1e-9)
    ticks = nice_ticks(lo - pad, hi + pad, 6)
    ylo, yhi = min(ticks[0], lo - pad), max(ticks[-1], hi + pad)
    sx, sy, parts = scatter_frame(W, H, L, R, T, B, -200, 200, ylo, yhi, "strike - forward (bp)", "normal vol (bp)")
    head = f"{ex:g}y x {tn:g}y: {cell['count']} assigned trades, ATM vol {num(cell['atm_vol_bp']):.1f} bp, weighted RMSE {f2(num(cell['rmse_bp']), 1)} bp"
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>Smile of cell {ex:g}y x {tn:g}y: trades and fits</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>{escape(head)}</text>"] + parts
    wmax = max((t[2] for t in trades), default=1.0)
    parts.append(f"<line x1='{sx(0):.1f}' x2='{sx(0):.1f}' y1='{T}' y2='{H - B}' class='axis' stroke-dasharray='3 4'/>")
    for line, cls in ((pooled, "l1"), (own, "l2")):
        if line:
            parts.append("<polyline points='" + " ".join(f"{sx(x):.1f},{sy(v):.1f}" for x, v in line) + f"' class='{cls}' stroke-width='2.5'/>")
    for off, vol, w, label in trades:
        parts.append(f"<circle cx='{sx(off):.1f}' cy='{sy(vol):.1f}' r='{radius(w, wmax):.1f}' class='dot'><title>{escape(label)}</title></circle>")
    parts.append(f"<circle cx='{L}' cy='72' r='5' class='dot'/><text x='{L + 12}' y='76' class='t1' font-size='12' {FONT}>trade (area ~ fit weight)</text>")
    parts.append(f"<line x1='{L + 190}' x2='{L + 214}' y1='72' y2='72' class='l1' stroke-width='2.5'/><text x='{L + 220}' y='76' class='t1' font-size='12' {FONT}>pooled fit</text>")
    if own:
        parts.append(f"<line x1='{L + 310}' x2='{L + 334}' y1='72' y2='72' class='l2' stroke-width='2.5'/><text x='{L + 340}' y='76' class='t1' font-size='12' {FONT}>independent per-cell fit (free alpha)</text>")
    return svg_wrap(W, H, f"Smile {ex:g}y x {tn:g}y", head, parts)


def residual_chart(pts):
    W, H, L, R, T, B = 820, 420, 74, 24, 80, 56
    rs = [p[1] for p in pts]
    ticks = nice_ticks(min(rs + [0.0]), max(rs + [0.0]), 6)
    ylo, yhi = min(ticks[0], min(rs)), max(ticks[-1], max(rs))
    sx, sy, parts = scatter_frame(W, H, L, R, T, B, -200, 200, ylo, yhi, "strike - forward (bp)", "model - market vol (bp)")
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>Fit residuals against moneyness</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>trades of the observed cells; dot area ~ fit weight; Huber loss with delta 10 bp</text>"] + parts
    parts.append(f"<line x1='{L}' x2='{W - R}' y1='{sy(0):.1f}' y2='{sy(0):.1f}' class='axis'/>")
    wmax = max(p[2] for p in pts)
    for off, res, w, label in pts:
        parts.append(f"<circle cx='{sx(off):.1f}' cy='{sy(res):.1f}' r='{radius(w, wmax):.1f}' class='dot'><title>{escape(label)}</title></circle>")
    return svg_wrap(W, H, "Fit residuals against moneyness", "model - market vol (bp) vs strike - forward (bp)", parts)


# ---- inputs from the committed market files ---------------------------------------------------------------------------------------------------------------------------
STEP = re.compile(r"^#\s+(\S+) (.*): (\d+) -> (\d+)\s*$")


def header_steps(path):
    steps, final, lines = {}, "", []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.startswith("#"):
                break
            lines.append(ln.rstrip())
            m = STEP.match(ln.rstrip())
            if m and not m.group(1).startswith("i3:"):
                steps[m.group(1)] = (m.group(2), int(m.group(3)), int(m.group(4)))
            if ln.startswith("# Final:"):
                final = ln[2:].strip()
    return steps, final, lines


def trade_file_moneyness(path):
    with open(path, encoding="utf-8") as f:
        recs = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
    m = sorted(float(r["moneyness_bp"]) for r in recs)
    q = lambda p: m[min(len(m) - 1, int(p * (len(m) - 1) + 0.5))]  # noqa: E731
    return len(m), statistics.median(m), q(0.05), q(0.95)


def main(argv):
    root = pathlib.Path(__file__).resolve().parent.parent
    res = pathlib.Path(argv[1]) if len(argv) > 1 else root / "results" / "real"
    real_dir = root / "market" / "real"
    written = []

    def write(name, text):
        (res / name).write_text(text, encoding="utf-8")
        written.append(name)

    cube = rd(res / "real_cube.csv")
    cube5 = rd(res / "real_cube_5d.csv") if (res / "real_cube_5d.csv").exists() else []
    fit_trades = rd(res / "real_fit_trades.csv")
    smiles = rd(res / "real_smiles.csv")
    summ = {r["window"]: r for r in rd(res / "real_fit_summary.csv")}
    diag = rd(res / "real_cell_diagnostics.csv", allow_empty=True)
    support = {r["trade_id"]: num(r["data_support"]) for r in rd(res / "real_support.csv")}
    robust = rd(res / "real_robustness.csv")
    fill_rows = rd(res / "real_fill_sensitivity.csv")
    vs = rd(res / "real_vs_synthetic.csv")
    curve = rd(res / "real_curve_check.csv") if (res / "real_curve_check.csv").exists() else []
    trades = rd(res / "reserve_trades.csv")
    models = rd(res / "reserve_models.csv")
    book = {r["metric"]: r["value"] for r in rd(res / "reserve_book.csv")}
    stress = rd(res / "reserve_stress.csv")
    dsens = rd(res / "reserve_delta_sensitivity.csv")
    kappa = rd(res / "kappa_implied.csv")
    syn_book = {r["metric"]: r["value"] for r in rd(root / "results" / "reserve_book.csv")}
    syn_models = rd(root / "results" / "reserve_models.csv")
    f20, f5 = next(real_dir.glob("swaption_trades_*_20d.csv")), next(real_dir.glob("swaption_trades_*_5d.csv"))
    par_file = next(real_dir.glob("sofr_par_*.csv"))
    s20, final20, hdr20 = header_steps(f20)
    s5, final5, _ = header_steps(f5)
    b = lambda k: num(book[k])  # noqa: E731

    ids = [t["trade_id"] for t in trades]
    bermudans = [i for i in ids if i.startswith("B")]
    by_t = {t["trade_id"]: t for t in trades}
    rob20 = {r["trade_id"]: r for r in robust if r["window"] == "20d"}
    rob5 = {r["trade_id"]: r for r in robust if r["window"] == "5d"}
    f20_name = f20.name

    def fill_basis(window):
        """Verdict basis of one window: {trade: (support, kappa* inside the spec band under both alternative fills, [failure texts])} from
        real_fill_sensitivity.csv; an alternative whose valuation failed (e.g. no feasible kappa on that cube) is not inside the band."""
        out = {}
        for r in fill_rows:
            if r["window"] == window and r["fill"] == "spec":
                alts = [a for a in fill_rows if a["window"] == window and a["trade_id"] == r["trade_id"] and a["fill"] != "spec"]
                inside = len(alts) == 2 and all(a["status"] == "ok" and a["inside_spec_band"] == "1" for a in alts)
                out[r["trade_id"]] = (num(r["data_support"]), inside, [a["failure"] for a in alts if a["status"] != "ok"])
        return out

    basis20, basis5 = fill_basis("20d"), fill_basis("5d")

    def counted(basis):
        return [i for i in bermudans if i in basis and basis[i][0] >= SUPPORT_MIN and basis[i][1]]

    def dependent(basis):  # enough support but the fill decides the kappa
        return [i for i in bermudans if i in basis and basis[i][0] >= SUPPORT_MIN and not basis[i][1]]

    supported = counted(basis20)           # the Bermudans that count for the 20-day verdicts
    supported5 = counted(basis5)           # ... and for the 5-day verdicts
    low_support = [i for i in bermudans if support.get(i, 0.0) < SUPPORT_MIN]
    fill_dependent = dependent(basis20)

    md = ["# Phase 7: the Phase 6 reserve study on a real market", "",
          "Generated by `python/run_real_report.py` from the CSVs of `rvx_real_reserve_demo` (and the committed derived inputs in `market/real/`). **Real** here means: the curve is the Eris "
          "Futures USD SOFR end-of-day discount factors of 2026-11-20 and the smile data are the public DTCC dissemination trades of the 20 business days up to that date. The cube the "
          "reserve study runs on is a **fit** to those trades (a free ATM vol per observed cell, one smile pooled across cells, the rest of the cube filled), not a quoted surface: "
          "section 3 shows how little of it is observed and section 4 what that means for each Bermudan. Everything else is the Phase 6 chain unchanged (kappa implied with a band, "
          "secondary-fit rule, McCache, reserve, limits, stress, delta sensitivity). Reserves are desk reserves in currency units at position level, 100m notional per position.", ""]

    # ---- 1. data -----------------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 1. Data and filter steps", "",
           f"Trades per filter step (from the header comments of `{f20_name}` and `{f5.name}`; steps a..g4 are the Project 21 pipeline documented in `python/rvx_data/rvx_dtcc_swaptions.py`, "
           "`g3b`, `g5` and the day-count conversion are the Phase 7 additions below, `h2` replaces the ATM filter by a +-200 bp window, `i3` only tags the grid cell and `i2` is the vol band).", ""]
    rows = []
    for code, (label, _, _) in s20.items():
        a5 = s5.get(code)
        rows.append([f"`{code}`", label.replace("|", "\\|"), f"{s20[code][1]:,} -> {s20[code][2]:,}", f"{a5[1]:,} -> {a5[2]:,}" if a5 else "-"])
    md += [md_table(["step", "what", "20 business days", "5 business days"], rows), "", f"Final: 20d {final20.replace('Final: ', '')} / 5d {final5.replace('Final: ', '')}", ""]
    n20, med20, lo20, hi20 = trade_file_moneyness(f20)
    n5, med5, lo5, hi5 = trade_file_moneyness(f5)
    md += ["**Three corrections to the first version of the pipeline** (decided after the first survey and the review of the first run; counts below are what the first version produced, recorded when the corrections were made):", "",
           "1. *Day count.* Real SOFR OIS fixed legs accrue annual ACT/360; the library prices with annual accrual tau = 1 on an ACT/365F curve. Every trade is converted exactly with "
           "c = 365/360: A360 = c A365, F360 = F365 / c, the market vol sigma360 is the implied vol of the premium on (F360, A360) at the quoted strike K, and the trade is written as "
           "K' = c K, F365, A365, sigma' = c sigma360 (the identity A360 Bach(F360, K, sigma360) = A365 Bach(F365, K c, sigma360 c) follows from the degree-1 homogeneity of the Bachelier "
           "price; a test checks it to 1e-14 relative). Without it the ACT/365 forward sat about 6 bp above the ACT/360 strikes the market quotes (4.2% x 5/365), so the median strike sat "
           f"6 bp below the forward: median moneyness of the 20d file went from -6.0 bp to **{med20:+.2f} bp** (5d: -5.4 bp to {med5:+.2f} bp). It also removed a bias in the intrinsic-value test: "
           "in-the-money vanilla trades priced below intrinsic fell from about 29% to about 15%.",
           "2. *Repeated prints of one block (step g5).* On 2026-11-19 groups of 13-27 trades share execution date, expiry, underlier maturity, strike, option type and the premium per notional "
           "(to about 1e-4 relative) but are reported as allocations of 2m .. 160m with different timestamps (so g2 does not merge them): 166 of the 273 trades of the 5-day window came from that "
           "one day. They are clustered on (date, expiry, maturity, strike, type) with the premium per notional within 3e-4 relative (single linkage; any tolerance from 1e-4 to 1e-3 gives "
           "the same clusters on this data) and each cluster becomes ONE trade: summed notional, capped if any print was, notional-weighted mean premium (vol re-implied). "
           "Treated like the slices of g2: one price observation with the block's total size.",
           "3. *Doubled straddles (step g3b).* Some reporters give the FULL straddle premium on each leg: every paired straddle has exactly equal leg premia, and g3 sums the two legs, "
           "so such a pair prices at about twice the premium and about twice the vol. A straddle whose implied vol is 1.6 .. 2.5 times the notional-weighted median vanilla vol of its "
           "grid cell (cells with >= 3 vanillas; otherwise its expiry bucket, same minimum; otherwise the check is skipped) is flagged `straddle_doubled` and DROPPED, not halved: which "
           f"convention a reporter used cannot be told from the print. It dropped {s20['g3b'][1] - s20['g3b'][2]} straddles of the 20-day window and {s5['g3b'][1] - s5['g3b'][2]} of the "
           "5-day window; straddles without a reference vol (off-grid expiry, no vanillas) are kept unchecked.", "",
           md_table(["", "20d first version", f"20d now", "5d first version", "5d now"],
                    [["after g3b (new)", "-", f"{s20['g3b'][2]}", "-", f"{s5['g3b'][2]}"],
                     ["after g4 (vanilla vol defined)", "797", f"{s20['g4'][2]}", "273", f"{s5['g4'][2]}"],
                     ["after g5 (new)", "-", f"{s20['g5'][2]}", "-", f"{s5['g5'][2]}"],
                     ["after h2 (+-200 bp)", "788", f"{s20['h2'][2]}", "270", f"{s5['h2'][2]}"],
                     ["final (after the vol band)", "725", f"{s20['i2'][2]}", "258", f"{s5['i2'][2]}"],
                     ["median moneyness K - F (bp)", "-6.00", f"{med20:+.2f}", "-5.41", f"{med5:+.2f}"]]), "",
           f"Moneyness of the final files (K - F, bp): 20d median {med20:+.2f}, 5-95% range {lo20:.0f} .. {hi20:.0f}; 5d median {med5:+.2f}, range {lo5:.0f} .. {hi5:.0f}. "
           "Data caveats: public dissemination is a SAMPLE (notionals capped, block trades excluded, no dealer id, no bid / ask), premia are trade prices not mids, and the premium "
           "of an in-the-money option can price below intrinsic (dropped at g4).", ""]

    # ---- 2. curve ----------------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 2. Curve", "",
           f"`{par_file.name}`: annual-fixed single-curve SOFR par swap rates at the pillars 1 .. 30y and money-market points 1m, 3m, 6m from the Eris discount factors, bootstrapped with "
           "`coupon_freq` 1 (read from the file)."]
    par = {num(r["tenor_years"]): num(r["par_yield"]) for r in rd(par_file)}
    md += ["Par rates: " + ", ".join(f"{int(t)}y {100 * par[float(t)]:.3f}%" for t in (1, 2, 5, 10, 30) if float(t) in par) + "."]
    if curve:
        piv = [abs(num(r["diff_bp"])) for r in curve if r["pillar"] == "1"]
        btw = [abs(num(r["diff_bp"])) for r in curve if r["pillar"] != "1"]
        md += [f"Check against the Eris zero rates (continuous, ACT/365F, monthly from 0.5y to 30y, {len(curve)} points): max |bootstrapped - Eris| **{max(piv):.2f} bp at the "
               f"par pillars** and {max(btw):.2f} bp between the pillars (the bootstrap interpolates the par yields linearly between pillars, the Eris curve is daily)."]
    md.append("")

    # ---- 3. fit ------------------------------------------------------------------------------------------------------------------------------------------------------
    s = summ["20d"]
    pool = lambda w, T: (num(summ[w]["rho0"]) + num(summ[w]["rho1"]) * math.log(T), num(summ[w]["nu0"]) * T ** (-num(summ[w]["gamma"])))  # noqa: E731
    observed = [r for r in cube if r["observed"] == "1"]
    md += ["## 3. Pooled SABR surface fit", "",
           "Model: beta = 0 (normal SABR), a free ATM vol per **observed** cell (>= 3 assigned trades and at least one within +-50 bp of its forward), smile parameters shared by all "
           "cells, rho(T) = rho0 + rho1 ln T, nu(T) = nu0 T^(-gamma) (gamma in [0, 1]); one joint bounded Levenberg-Marquardt with the Huber loss (delta 10 bp, as sqrt-Huber residuals), weight = "
           "sqrt(notional) capped at its 90th percentile, run from 13 starts (a deterministic grid of 12 starts of the pooled smile plus the library default; the lowest final cost wins); "
           "trades outside the grid windows are unassigned, trades of non-observed cells are excluded. The rest of the cube is filled by the spec rule: along tenor (linear in ln tenor, "
           "flat outside) only inside expiry rows with >= 2 observed cells, then along expiry (linear in ln T, flat outside) in every tenor column from those completed rows plus the observed "
           "cells of the rows with a single observed cell; section 5b shows how much kappa* and the reserve depend on this fill. The pooled rho, nu are used everywhere.", ""]
    rows = []
    for w, lab in (("20d", "20 business days"), ("5d", "5 business days")):
        if w not in summ:
            continue
        x = summ[w]
        r1, n1 = pool(w, 1.0)
        r5, n5_ = pool(w, 5.0)
        r10, n10 = pool(w, 10.0)
        rows.append([lab, f"{x['n_trades']}", f"{x['n_assigned']}", f"{x['n_unassigned']} ({x['n_unassigned_expiry']} expiry, {x['n_unassigned_tenor']} tenor)", f"{x['n_used']} / {x['n_excluded']}",
                     f"{x['n_observed_cells']} of {x['n_cells']}", f"{num(x['rho0']):.3f} / {num(x['rho1']):.3f} / {num(x['nu0']):.3f} / {num(x['gamma']):.3f}",
                     f"{r1:.2f} / {n1:.3f}; {r5:.2f} / {n5_:.3f}; {r10:.2f} / {n10:.3f}", f"{x['lm_status']}, {x['iterations']} it., at bound: {x['at_bound']}", f"{num(x['weighted_rmse_bp']):.1f}",
                     f"{x['n_filled_interp']} / {x['n_filled_extrap']}"])
    md += [md_table(["window", "trades", "assigned", "unassigned", "used / excluded", "observed cells", "rho0 / rho1 / nu0 / gamma", "rho / nu at 1y; 5y; 10y", "LM", "weighted RMSE bp",
                     "filled interp / extrap"], rows), ""]
    nmax_cells = len(cube)
    md += [f"**Only {len(observed)} of {nmax_cells} cells are observed** in the 20-day window ({summ['5d']['n_observed_cells'] if '5d' in summ else 'n/a'} in the 5-day window); {s['n_filled_interp']} are interpolated "
           f"and {s['n_filled_extrap']} rest on (partly) flat extrapolation. The cube the reserve study uses is therefore mostly a fill of the few observed cells.", ""]
    labs = (("20d", "20 business days"), ("5d", "5 business days"))
    ms_rows, st_rows = [], []
    for w, lab in labs:
        if w not in summ:
            continue
        x = summ[w]
        c2 = num(x["second_cost"])
        second = (f"{c2:,.1f} (+{100 * (c2 / num(x['cost']) - 1):.1f}%): rho0 {num(x['second_rho0']):.3f}, rho1 {num(x['second_rho1']):.3f}, nu0 {num(x['second_nu0']):.3f}, gamma {num(x['second_gamma']):.3f}"
                  if math.isfinite(c2) else "none (every start ends within 1e-3 of the winner)")
        ms_rows.append([lab, f"{x['n_starts']} ({x['n_starts_failed']} failed)", f"{x['n_starts_at_best']}", f"{num(x['cost']):,.1f}",
                        f"{num(x['rho0']):.3f} / {num(x['rho1']):.3f} / {num(x['nu0']):.3f} / {num(x['gamma']):.3f}", x["at_bound"], second])
        st_rows.append([lab, x["n_used"], f"{num(x['weighted_rmse_bp']):.1f}", f"{num(x['rmse_flat_atm_bp']):.1f}", f"{num(x['median_abs_res_bp']):.1f}", f"{num(x['p90_abs_res_bp']):.1f}",
                        x["n_gross"], pct(num(x["gross_sse_share"])), f"{num(x['rmse_ex_gross_bp']):.1f}"])
    md += ["Multi-start outcome (the pooled smile is not convex in its parameters, so the fit is run from 12 grid starts gamma {0.1, 0.5, 0.9} x rho0 {-0.4, 0} x nu0 {0.3, 0.8} and from the "
           "library default; `reach best` = starts ending within 1e-6 relative of the best cost; the second minimum is the lowest-cost other end point, any pooled parameter more than 1e-3 away):", "",
           md_table(["window", "starts", "reach best", "best cost", "rho0 / rho1 / nu0 / gamma", "at bound", "second minimum"], ms_rows), ""]
    s20_ = summ["20d"]
    smile_gain = num(s20_["rmse_flat_atm_bp"]) - num(s20_["weighted_rmse_bp"])
    weak = smile_gain < 0.10 * num(s20_["rmse_flat_atm_bp"])
    md += [f"**Fit quality: outlier-dominated, and the smile is {'weakly identified' if weak else 'identified to some degree'}.** In the 20-day window the median |residual| is {num(s20_['median_abs_res_bp']):.1f} bp "
           f"(90th percentile {num(s20_['p90_abs_res_bp']):.1f} bp of normal vol), but {s20_['n_gross']} gross prints (|residual| > {GROSS_BP:.0f} bp) carry {pct(num(s20_['gross_sse_share']))} of the weighted "
           f"sum of squares; without them the weighted RMSE is {num(s20_['rmse_ex_gross_bp']):.1f} bp ({num(s20_['weighted_rmse_bp']):.1f} bp with them). The baseline with one FLAT ATM vol per observed cell "
           f"(each observed cell fitted with its level only, no smile: rho = nu = 0, so the beta-0 vol is constant; the same Huber loss, delta and weights as the pooled fit) has a weighted RMSE of "
           f"{num(s20_['rmse_flat_atm_bp']):.1f} bp against {num(s20_['weighted_rmse_bp']):.1f} bp for the pooled smile, i.e. the pooled smile buys {smile_gain:.1f} bp over a level per cell: the "
           "cell level explains most of what these trades say, and the smile (and with it the skew the filled cube carries) rests on the wings of a few cells. The gross prints are listed below "
           "(flag `gross` in `real_fit_trades.csv`); they are what the Huber loss declines to chase.", "",
           md_table(["window", "used trades", "weighted RMSE pooled smile", "weighted RMSE flat ATM per cell", "median abs res", "p90 abs res", f"gross prints (>{GROSS_BP:.0f} bp)", "share of weighted SSE",
                     "RMSE without gross"], st_rows), ""]
    gross = sorted((t for t in fit_trades if t["gross"] == "1"), key=lambda t: -abs(num(t["residual_bp"])))
    if gross:
        md += [f"Gross prints of the 20-day fit (|model - market| > {GROSS_BP:.0f} bp; residual = model - market):", "",
               md_table(["execution date", "type", "cell (expiry x tenor, y)", "K - F bp", "market vol bp", "model vol bp", "residual bp", "notional m"],
                        [[t["execution_date"], t["type"], f"{num(cube[int(t['cell'])]['expiry_years']):g} x {num(cube[int(t['cell'])]['tenor_years']):g} (trade {num(t['expiry_years']):.2f} x {num(t['tenor_years']):.1f})",
                          f"{num(t['moneyness_bp']):+.0f}", f"{num(t['market_vol_bp']):.1f}", f"{num(t['model_vol_bp']):.1f}", f"{num(t['residual_bp']):+.1f}", f"{num(t['notional']) / 1e6:,.0f}"] for t in gross]), ""]
    md += ["![cube heatmap](real_cube_heatmap.svg)", ""]
    write("real_cube_heatmap.svg", heatmap(cube))
    rows = [[f"{num(r['expiry_years']):g}y x {num(r['tenor_years']):g}y", r["count"], r["count_near_atm"], f"{num(r['atm_vol_bp']):.1f}", f"{num(r['rmse_bp']):.1f}"] for r in observed]
    md += ["Observed cells: assigned trades, trades within +-50 bp, fitted ATM normal vol (bp) and weighted residual RMSE (bp).", "",
           md_table(["cell", "trades", "near ATM", "ATM vol bp", "RMSE bp"], rows), ""]
    if diag:
        rows = []
        for d in diag:
            rows.append([f"{num(d['expiry_years']):g}y x {num(d['tenor_years']):g}y", d["n_trades"], d["n_quotes"], f"{num(d['cell_rho']):.3f}" if d["ok"] == "1" else "-", f"{num(d['pooled_rho']):.3f}",
                         f"{num(d['cell_nu']):.3f}" if d["ok"] == "1" else "-", f"{num(d['pooled_nu']):.3f}", f2(num(d["cell_rmse_bp"]), 1), (d["at_bound"] and f"at bound: {d['at_bound']}") or d["message"] or "-"])
        d_ok = [d for d in diag if d["ok"] == "1" and not d["at_bound"]]
        d_agree = [d for d in d_ok if abs(num(d["cell_rho"]) - num(d["pooled_rho"])) <= 0.2 and abs(num(d["cell_nu"]) / num(d["pooled_nu"]) - 1.0) <= 0.25]
        d_bound = [f"{num(d['expiry_years']):g}y x {num(d['tenor_years']):g}y" for d in diag if d["ok"] == "1" and d["at_bound"]]
        md += ["Independent per-cell SABR fits (Phase 1 calibrator, free alpha) for the cells with >= 20 trades, next to the pooled (rho, nu) at the cell's expiry. "
               f"{len(d_agree)} of the {len(diag)} cells agree with the pooled smile (not at a bound, |cell rho - pooled rho| <= 0.2 and cell nu within 25% of the pooled nu)"
               + (f"; {len(d_bound)} run into the bounds of the calibrator ({', '.join(d_bound)}), which a few dozen scattered trades cannot pin down" if d_bound else "") + ". "
               "Only these few cells have enough trades for a smile of their own at all, and none of the other cells can say anything about its smile, which is why the smile is pooled.", "",
               md_table(["cell", "trades", "quotes", "cell rho", "pooled rho", "cell nu", "pooled nu", "cell RMSE bp", "note"], rows), ""]

    ft_by_cell = {}
    for t in fit_trades:
        if t["status"] == "used":
            ft_by_cell.setdefault(int(t["cell"]), []).append(t)
    best = sorted((i for i, r in enumerate(cube) if r["observed"] == "1"), key=lambda i: (-int(cube[i]["count"]), num(cube[i]["expiry_years"])))[:6]
    md += ["Smiles of the best-populated cells (dot area ~ fit weight; the pooled line is the cube cell at its node, ATM-exact at the fitted vol):", ""]
    for i in best:
        c = cube[i]
        ex, tn = num(c["expiry_years"]), num(c["tenor_years"])
        sm = [r for r in smiles if num(r["expiry_years"]) == ex and num(r["tenor_years"]) == tn]
        pts = [(num(t["moneyness_bp"]), num(t["market_vol_bp"]), num(t["weight"]),
                f"{t['execution_date']} {t['type']}: K - F {num(t['moneyness_bp']):.1f} bp, market {num(t['market_vol_bp']):.1f} bp, model {num(t['model_vol_bp']):.1f} bp, weight {num(t['weight']):.2f}, notional {num(t['notional']) / 1e6:,.0f}m")
               for t in ft_by_cell.get(i, [])]
        if not sm or not pts:
            continue
        name = f"real_smile_{slug(f'{ex:g}y {tn:g}y')}.svg"
        write(name, smile_chart(c, pts, sm))
        md.append(f"![smile {ex:g}y x {tn:g}y]({name})")
    md.append("")
    used = [t for t in fit_trades if t["status"] == "used"]
    res_pts = [(num(t["moneyness_bp"]), num(t["residual_bp"]), num(t["weight"]),
                f"{t['execution_date']} {t['type']} cell {t['cell']}: K - F {num(t['moneyness_bp']):.1f} bp, residual {num(t['residual_bp']):+.1f} bp, weight {num(t['weight']):.2f}") for t in used]
    write("real_residuals.svg", residual_chart(res_pts))
    md += ["![residuals](real_residuals.svg)", ""]
    rows = []
    for lo_, hi_ in ((0, 10), (10, 25), (25, 50), (50, 100), (100, 201)):
        g = [(abs(p[0]), p) for p in res_pts if lo_ <= abs(p[0]) < hi_]
        if g:
            ws = [p[2] for _, p in g]
            rs_ = [p[1] for _, p in g]
            rows.append([f"{lo_}-{min(hi_, 200)} bp", str(len(g)), f"{sum(w * r for w, r in zip(ws, rs_)) / sum(ws):+.2f}", f"{math.sqrt(sum(w * w * r * r for w, r in zip(ws, rs_)) / sum(w * w for w in ws)):.1f}"])
    md += ["Residuals (model - market) by |K - F| of the trades used in the fit:", "", md_table(["|K - F|", "trades", "weighted mean residual bp", "weighted RMSE bp"], rows), ""]
    node_exp = [num(r["expiry_years"]) for r in cube]
    far, near = [], []
    for t in used:
        d_ = abs(math.log(num(t["expiry_years"]) / node_exp[int(t["cell"])]))
        (far if d_ > NODE_DRIFT else near).append((num(t["weight"]), num(t["residual_bp"])))
    wr = lambda g: math.sqrt(sum(w * w * e * e for w, e in g) / sum(w * w for w, _ in g)) if g else float("nan")  # noqa: E731
    md += [f"A trade is priced with its cell's ATM vol at ITS OWN expiry T_i, not at the node: the expiry buckets are wide (up to +-33% of the node at 3m, +-25% at 6m, +-15% beyond), and the fitted ATM "
           f"vol of a cell is not corrected for the trades' spread of T_i. Residual by that distance: the {len(far)} used trades with |ln(T / node expiry)| > {NODE_DRIFT:g} have a weighted RMSE of "
           f"{wr(far):.1f} bp, the {len(near)} within it {wr(near):.1f} bp (" + ("the distance from the node explains little of the residual in this window" if abs(wr(far) - wr(near)) < 2.0
                                                                             else "the residual is " + ("larger" if wr(far) > wr(near) else "smaller") + " away from the node") + ").", ""]

    # ---- 4. support --------------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 4. Data support", "",
           "Share of the bilinear interpolation weight of the trade's co-terminal strip (every exercise date, located on the grid exactly as the cube does) that falls on **observed** cells; the "
           "rest of the weight sits on filled cells, i.e. on the fitted pooled structure, not on market data. A European has the single instrument of its own cell.", "",
           md_table(["trade", "kind", "data support"], [[i, "Bermudan" if i.startswith("B") else "European", pct(support[i], 1)] for i in ids]), ""]
    md += [f"Bermudans below {pct(SUPPORT_MIN)} support: {', '.join(low_support) if low_support else 'none'}. For those, kappa*, the secondary-fit rule and the reserve describe the filled cube, "
           "not the market. Data support is necessary but not sufficient for a Bermudan to count in the verdicts of section 10: its kappa* must also be insensitive to the fill of the "
           f"unobserved cells (section 5b). Bermudans that count in the 20-day window: {', '.join(supported) if supported else 'none'}.", ""]

    # ---- 5. kappa ----------------------------------------------------------------------------------------------------------------------------------------------------
    ksum = {r["trade_id"]: r for r in kappa if r["row_type"] == "summary"}
    md += ["## 5. Market-implied mean reversion on the real cube", "",
           "LGM (Atm strip calibration) at each kappa of a fine grid; RMSE of the secondary Europeans (1y / 2y tenors at the strip expiries, at the forward) against the REAL cube; band = "
           "{kappa : RMSE <= RMSE* + 0.5 bp}.", ""]
    rows = []
    for i in bermudans:
        k = ksum[i]
        flags = ", ".join(x for x, c_ in (("kappa* at grid edge", k["at_grid_edge"] == "1"), ("band open low", k["open_low"] == "1"), ("band open high", k["open_high"] == "1")) if c_)
        rows.append([i, f"{num(k['kappa_star']):.4f}", f"{num(k['rmse_star_bp']):.3f}", f"{num(k['band_lo']):.4f}", f"{num(k['band_hi']):.4f}", k["n_instruments"], pct(support[i], 0), flags or "-"])
    md += [md_table(["Bermudan", "kappa*", "RMSE* bp", "band low", "band high", "# secondary", "data support", "flags"], rows), "",
           f"The RMSE floor (RMSE*) is {min(num(ksum[i]['rmse_star_bp']) for i in bermudans):.1f} bp or more ({max(num(ksum[i]['rmse_star_bp']) for i in bermudans):.1f} bp at most): the cube's 1y / 2y-tenor Europeans "
           "do not sit on an LGM at any kappa, because they were produced by a pooled smile and a filled term structure, not by a model. The 10nc5 receiver and the 10nc5 + 100 payer share one strip "
           "and therefore one kappa fit (Atm mode does not depend on strike or side).", ""]
    for i in bermudans:
        pts = [(num(r["kappa"]), num(r["rmse_bp"]) if r["feasible"] == "1" else float("nan")) for r in kappa if r["trade_id"] == i and r["row_type"] == "curve"]
        k = ksum[i]
        name = f"real_kappa_rmse_{slug(i)}.svg"
        write(name, rr.kappa_chart(f"{i}: secondary-set RMSE against kappa (real cube)", "co-terminal strip calibrated per kappa; secondary Europeans (1y / 2y tenors) vs the real cube", pts,
                                   num(k["kappa_star"]), num(k["rmse_star_bp"]), num(k["band_lo"]), num(k["band_hi"]), num(k["delta_bp"])))
        md.append(f"![kappa RMSE {i}]({name})")
    md.append("")

    # ---- 5b. fill sensitivity ----------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 5b. Fill sensitivity of kappa* and the reserve", "",
           "Most of the cube is filled, so the fill rule is part of the model. The same observed cells and the same pooled smile are filled three ways: **spec** (along tenor, linear in ln tenor, flat outside, "
           "only in expiry rows with >= 2 observed cells; then along expiry, linear in ln T, flat outside, in every tenor column from those rows plus the observed cells of the rows with one observed cell), "
           "**nearest** (the ATM vol of the nearest observed cell in (ln T, ln tenor), Euclidean; ties to the lower expiry, then the lower tenor) and **idw** (inverse-distance weighting over all observed cells, "
           "power 2, same metric). kappa*, its band, RMSE* and the reserve of every Bermudan under each fill (`real_fill_sensitivity.csv`); `*` = kappa* outside the spec-fill band; `n/a` = no kappa on the grid gives a "
           "feasible calibration on that cube, or the reserve is undefined.", ""]
    for w, basis in (("20d", basis20), ("5d", basis5)):
        rows_w = [r for r in fill_rows if r["window"] == w]
        if not rows_w:
            continue
        by = {(r["trade_id"], r["fill"]): r for r in rows_w}

        def cell(i, f_):
            r = by.get((i, f_))
            if r is None or r["status"] != "ok":
                return ["failed", "-", "-", "-"]
            star = "" if f_ == "spec" or r["inside_spec_band"] == "1" else "*"
            return [f"{num(r['kappa_star']):.4f}{star}", f"[{num(r['band_lo']):.4f}, {num(r['band_hi']):.4f}]" if f_ == "spec" else "", f"{num(r['kappa_rmse_star_bp']):.2f}",
                    f2(num(r["reserve"]), 0) if r["defined"] == "1" else "n/a"]
        rows = []
        for i in bermudans:
            if i not in basis:
                continue
            sup, inside, _ = basis[i]
            if sup < SUPPORT_MIN:
                verdict = "low support, not used"
            elif inside:
                verdict = "**counts**"
            else:
                verdict = "fill-dependent, not used"
            sp, nn, iw = cell(i, "spec"), cell(i, "nearest"), cell(i, "idw")
            rows.append([i, pct(sup, 1), sp[0], sp[1], sp[2], sp[3], nn[0], nn[2], nn[3], iw[0], iw[2], iw[3], verdict])
        md += [f"**{w} window**", "",
               md_table(["Bermudan", "support", "spec kappa*", "spec band", "spec RMSE*", "spec reserve", "nearest kappa*", "RMSE*", "reserve", "idw kappa*", "RMSE*", "reserve", "verdict basis"], rows), ""]
        for r in rows_w:
            if r["status"] != "ok":
                md.append(f"- {r['trade_id']} under the {r['fill']} fill: {r['failure']}")
        md.append("")
    md += [f"**Verdict basis (fixed before looking at the numbers):** a Bermudan counts for the held / not held verdicts of section 10 only if its data support is >= {pct(SUPPORT_MIN)} AND its kappa* under both "
           "alternative fills stays inside its spec-fill band. The others are reported as *fill-dependent, not used* (enough support, kappa* decided by the fill) or *low support, not used*.", ""]

    # ---- 6. reserve --------------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 6. Reserve per trade and for the book", "",
           "Conservative side by sign of quantity + 2 s.e. Monte Carlo buffer on the extreme variant, normalised basis (SABR European floor + the variant's switch premium); no netting in the "
           "headline. Attribution is incremental: kappa band, factor structure / skew, calibration choice, MC buffer. `# Chey` = Cheyette variants admitted by the secondary-fit rule "
           "(of 10; a European is exempt).", ""]
    rows = []
    for t in trades:
        i = t["trade_id"]
        if t["defined"] != "1":
            rows.append([i, t["quantity"], "UNDEFINED", "-", "-", "-", t["flag"], "-", "-", "-", "-", "-", pct(support[i], 0)])
            continue
        res_ = num(t["reserve"])
        sh = lambda k: f"{100 * num(t[k]) / res_:.0f}%" if res_ > 0 else "-"  # noqa: E731
        rows.append([i, t["quantity"], f"{res_:,.0f}", f"{num(t['reserve_bp_of_notional']):.2f}", f"{num(t['raw_reserve']):,.0f}", rob20[i]["n_admitted_cheyette"], t["binding_variant"] or "-",
                     sh("attr_kappa"), sh("attr_factor"), sh("attr_mc"), f2(num(t["score_bp"]), 2), "ABOVE" if t["above_threshold"] == "1" else "ok", pct(support[i], 0)])
    md += [md_table(["trade", "qty", "reserve", "bp of notional", "raw reserve", "# Chey", "binding variant", "kappa", "factor / skew", "MC", "score bp", "limit", "data support"], rows), "",
           f"**Book reserve (sum, no netting): {b('reserve_sum'):,.0f}**; netted (every variant applied to the whole book jointly, `{book['netted_variant']}`, {b('n_joint_variants'):.0f} candidates): "
           f"{b('reserve_netted'):,.0f} (diversification {pct(b('diversification'), 1)}). Raw reserve: sum {b('raw_reserve_sum'):,.0f}, netted {b('raw_reserve_netted'):,.0f}. "
           f"Attribution of the sum: kappa band {b('attr_kappa'):,.0f}, factor / skew {b('attr_factor'):,.0f}, calibration {b('attr_calibration'):,.0f}, MC buffer {b('attr_mc'):,.0f}.", "",
           f"Limits: reserve / |net PV| {pct(b('reserve_over_pv_net'), 2)} (net PV {b('pv_net'):,.0f}; gross PV {b('pv_gross'):,.0f}: {pct(b('reserve_over_pv_gross'), 2)}), book parallel vega "
           f"{b('vega_per_bp'):,.0f} per bp, reserve = {b('reserve_over_vega_bp'):.2f} bp of parallel vol, top-3 trades hold {pct(b('top_share'), 1)} ({book['top_ids']}), "
           f"{b('n_flagged'):.0f} trade(s) above the score threshold.", ""]
    for i in bermudans:
        rs = [r for r in models if r["trade_id"] == i and r["family"] == "cheyette"]
        adm = [r["variant"] for r in rs if r["admissible"] == "1"]
        md.append(f"- {i}: Cheyette variants admitted {len(adm)} of {len(rs)}" + (f" ({', '.join(adm)})" if adm else "") + f"; secondary-fit reference RMSE {f2(num(by_t[i]['secondary_reference_bp']))} bp.")
    md.append("")

    # ---- 7. delta ----------------------------------------------------------------------------------------------------------------------------------------------------
    deltas = sorted({num(r["delta_bp"]) for r in dsens})
    rows = []
    for i in ids:
        row = [i]
        for d in deltas:
            r = next(x for x in dsens if x["trade_id"] == i and num(x["delta_bp"]) == d)
            row.append(f"{num(r['reserve']):,.0f} ({r['n_alternatives']})" if r["defined"] == "1" else "UNDEFINED")
        rows.append(row)
    brow = ["**BOOK (sum)**"]
    for d in deltas:
        r = next(x for x in dsens if x["trade_id"] == "BOOK" and num(x["delta_bp"]) == d)
        brow.append(f"**{num(r['reserve']):,.0f}**")
    rows.append(brow)
    md += ["## 7. Sensitivity of the reserve to delta", "",
           "delta is the one tolerance shared by the kappa band and the secondary-fit admissibility of every variant; reserve (admitted alternatives in brackets).", "",
           md_table(["trade"] + [f"delta = {d:g} bp" for d in deltas], rows), ""]

    # ---- 8. stress ---------------------------------------------------------------------------------------------------------------------------------------------------
    rows = []
    for r in stress:
        if r["trade_id"] == "BOOK":
            tr = [x for x in stress if x["scenario"] == r["scenario"] and x["trade_id"] != "BOOK"]
            chg = [x["trade_id"] for x in tr if x["ordering_changed"] == "1"]
            rows.append([r["scenario"], r["model_set"], f"{num(r['pnl']):,.0f}", f"{num(r['reserve']):,.0f}", f"{num(r['delta_reserve']):+,.0f}" if r["delta_reserve"] else "-",
                         f"{num(r['reserve_netted']):,.0f}", ", ".join(chg) if chg else "none"])
    md += ["## 8. Stress tests", "",
           "Phase 6 scenario set, unchanged (reduced model set: LGM in full, only the default Cheyette variant priced; the first row is the full-set base, compare scenarios with the reduced `base` "
           "row). kappa* and its band are re-estimated on the stressed cube; the kappa scenarios shift the desk kappa and band by +-0.02.", "",
           md_table(["scenario", "model set", "book P&L", "book reserve", "change", "netted reserve", "model ordering changed for"], rows), ""]

    # ---- 9. robustness -----------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 9. Robustness: 20 vs 5 business days (same curve, same book)", ""]
    if rob5 and any(r["status"] == "failed" for r in rob5.values()):
        md += [f"The 5-day window **failed**: {next(iter(rob5.values()))['failure']}", ""]
    else:
        rows = []
        for i in ids:
            a_, c_ = rob20[i], rob5[i]
            rows.append([i, f"{num(a_['kappa_star']):.4f}" if math.isfinite(num(a_["kappa_star"])) else "-", f"[{num(a_['band_lo']):.4f}, {num(a_['band_hi']):.4f}]" if math.isfinite(num(a_["band_lo"])) else "-",
                         f"{num(a_['reserve']):,.0f}", pct(num(a_["data_support"]), 0), a_["n_admitted_cheyette"],
                         f"{num(c_['kappa_star']):.4f}" if math.isfinite(num(c_["kappa_star"])) else "-", f"[{num(c_['band_lo']):.4f}, {num(c_['band_hi']):.4f}]" if math.isfinite(num(c_["band_lo"])) else "-",
                         f"{num(c_['reserve']):,.0f}", pct(num(c_["data_support"]), 0), c_["n_admitted_cheyette"]])
        t20 = sum(num(a["reserve"]) for a in rob20.values())
        t5 = sum(num(a["reserve"]) for a in rob5.values())
        out_band = []
        for i in bermudans:
            a_, c_ = rob20[i], rob5[i]
            k20, k5 = num(a_["kappa_star"]), num(c_["kappa_star"])
            if math.isfinite(k20) and math.isfinite(k5) and not (num(a_["band_lo"]) <= k5 <= num(a_["band_hi"])):
                out_band.append(f"{i} ({k20:.4f} -> {k5:.4f})")
        sup5 = [num(rob5[i]["data_support"]) for i in bermudans]
        md += [md_table(["trade", "kappa* 20d", "band 20d", "reserve 20d", "support 20d", "# Chey 20d", "kappa* 5d", "band 5d", "reserve 5d", "support 5d", "# Chey 5d"], rows), "",
               f"Book reserve (sum): 20d {t20:,.0f}, 5d {t5:,.0f} ({(t5 / t20 - 1) * 100:+.0f}%). The 5-day fit has {summ['5d']['n_observed_cells']} observed cells and {summ['5d']['n_used']} used trades "
               f"(20d: {summ['20d']['n_observed_cells']} cells, {summ['20d']['n_used']} trades); its Bermudan strips have {pct(min(sup5))} .. {pct(max(sup5))} data support (20d: "
               f"{pct(min(support[i] for i in bermudans))} .. {pct(max(support[i] for i in bermudans))}). In the 5-day window kappa* lies outside the 20-day band for "
               f"{len(out_band)} of the {len(bermudans)} Bermudans" + (": " + "; ".join(out_band) if out_band else "") + ". Level drift over four weeks is mixed into the 20-day cells (each trade is priced on "
               "the curve of its own execution date); the 5-day window has far fewer trades per cell. The verdicts (a) and (b) of section 10 are evaluated on both windows.", ""]
    if cube5:
        md += [f"5-day cube: {sum(1 for r in cube5 if r['observed'] == '1')} observed, {sum(1 for r in cube5 if r['method'].lower() == 'interp')} interpolated, {sum(1 for r in cube5 if r['method'].lower() == 'extrap')} extrapolated cells.", ""]

    # ---- 10. synthetic vs real + verdicts ----------------------------------------------------------------------------------------------------------------------------
    md += ["## 10. Synthetic (Phase 6) vs real: the three comparison Bermudans", "",
           "Synthetic = the Phase 6 fixture cube (24 smiles calibrated per cell) and its committed results; real = this run. Strikes are ATM of the respective curve (+100 bp where named).", ""]
    rows = []
    for r in vs:
        rows.append([r["trade_id"], r["source"], f"{num(r['kappa_star']):.4f}", f"{num(r['kappa_rmse_star_bp']):.3f}", f"[{num(r['band_lo']):.4f}, {num(r['band_hi']):.4f}]", f"{num(r['reserve']):,.0f}",
                     r["binding_variant"] or "-", f"{num(r['attr_kappa']):,.0f} / {num(r['attr_factor']):,.0f} / {num(r['attr_calibration']):,.0f} / {num(r['attr_mc']):,.0f}", r["n_admitted_cheyette"]])
    md += [md_table(["trade", "market", "kappa*", "RMSE* bp", "band", "reserve", "binding variant", "attribution kappa / factor / calib / MC", "# Chey admitted"], rows), ""]

    # verdicts (a) and (b), per window, on the Bermudans that count (data support and a fill-insensitive kappa*)
    def verdict_ab(rob, ids_):
        pairs = [(num(rob[i]["reserve"]), num(rob[i]["attr_kappa"])) for i in ids_ if math.isfinite(num(rob[i]["reserve"]))]
        tot = sum(r_ for r_, _ in pairs)
        n_ = sum(int(rob[i]["n_admitted_cheyette"]) for i in ids_)
        d_ = sum(int(rob[i]["n_cheyette_variants"]) for i in ids_)
        return (sum(a_ for _, a_ in pairs) / tot if tot > 0 else float("nan")), n_, d_

    rob5_ok = bool(rob5) and not any(r["status"] == "failed" for r in rob5.values())
    sh_sup, na_sup, nd_sup = verdict_ab(rob20, supported)
    sh_all, na_all, nd_all = verdict_ab(rob20, bermudans)
    fa_sup = na_sup / nd_sup if nd_sup else float("nan")
    sh5, na5, nd5 = verdict_ab(rob5, supported5) if rob5_ok else (float("nan"), 0, 0)
    fa5 = na5 / nd5 if nd5 else float("nan")
    sh5_all, na5_all, nd5_all = verdict_ab(rob5, bermudans) if rob5_ok else (float("nan"), 0, 0)
    syn_sh = num(syn_book["attr_kappa"]) / num(syn_book["reserve_sum"])
    syn_bermudans = sorted({r["trade_id"] for r in syn_models if r["trade_id"].startswith("B")})
    syn_n = sum(1 for r in syn_models if r["trade_id"] in syn_bermudans and r["family"] == "cheyette" and r["admissible"] == "1")
    syn_d = sum(1 for r in syn_models if r["trade_id"] in syn_bermudans and r["family"] == "cheyette")
    # verdict (c): spread of the admissible, priced, in-reserve variants (the demo's table c), 20-day window only
    def spread(models_, i, key):
        v = [num(r[key]) for r in models_ if r["trade_id"] == i and r["in_reserve"] == "1" and r["admissible"] == "1" and r["priced"] == "1"]
        return max(v) - min(v) if v else float("nan")
    def spread_ratio(models_, ids_):
        raw = sum(spread(models_, i, "raw_bp") for i in ids_)
        nrm = sum(spread(models_, i, "normalised_bp") for i in ids_)
        return nrm / raw if raw > 0 else float("nan"), raw, nrm
    r_sup, raw_sup, nrm_sup = spread_ratio(models, supported)
    r_all, raw_all, nrm_all = spread_ratio(models, bermudans)
    r_syn, raw_syn, nrm_syn = spread_ratio(syn_models, syn_bermudans)
    euro = [i for i in ids if i.startswith("E")]
    e_raw = max(spread(models, i, "raw_bp") for i in euro)
    e_nrm = max(spread(models, i, "normalised_bp") for i in euro)
    # verdict (d)
    div, syn_div = b("diversification"), num(syn_book["diversification"])
    halfw = [(num(ksum[i]["band_hi"]) - num(ksum[i]["band_lo"])) / 2 for i in supported]
    band_halfwidths = f"{min(halfw):.3f} .. {max(halfw):.3f}" if halfw else "n/a"
    rmse_min = min(num(ksum[i]["rmse_star_bp"]) for i in bermudans)
    admitted_txt = "; ".join(f"{i}: " + (", ".join(r["variant"] for r in models if r["trade_id"] == i and r["family"] == "cheyette" and r["admissible"] == "1") or "none")
                             for i in supported) or "n/a"
    names = lambda ids_: ", ".join(ids_) if ids_ else "none"  # noqa: E731

    def verdict(ok, testable=True):
        return "not testable" if not testable else ("held" if ok else "not held")

    va = verdict(math.isfinite(sh_sup) and sh_sup >= DOMINANCE, bool(supported) and math.isfinite(sh_sup))
    vb = verdict(math.isfinite(fa_sup) and fa_sup < MOST, bool(supported) and nd_sup > 0)
    va5 = verdict(math.isfinite(sh5) and sh5 >= DOMINANCE, bool(supported5) and math.isfinite(sh5))
    vb5 = verdict(math.isfinite(fa5) and fa5 < MOST, bool(supported5) and nd5 > 0)
    vc = verdict(math.isfinite(r_sup) and r_sup <= SPREAD_RATIO, bool(supported) and math.isfinite(r_sup))
    vd = verdict(div >= DIVERSIFICATION, b("n_undefined") == 0)
    md += ["### Phase 6 conclusions on the real market", "",
           f"Rules (fixed before looking at the numbers): a verdict is drawn on the Bermudans whose strip has >= {pct(SUPPORT_MIN)} data support AND whose kappa* stays inside its spec-fill band under both "
           f"alternative fills (section 5b): 20d {names(supported)}, 5d {names(supported5)}. Fill-dependent (enough support, kappa* decided by the fill), 20d: {names(fill_dependent)}; "
           f"low support, 20d: {names(low_support)}. A verdict is *not testable* when no Bermudan counts or the quantity is undefined.", "",
           md_table(["Phase 6 conclusion", "rule", "real, 20 days", "real, 5 days", "Phase 6 synthetic", "verdict (20d / 5d)"],
                    [["(a) kappa uncertainty dominates the Bermudan reserve", f"kappa-band share of the reserve >= {pct(DOMINANCE)}",
                      f"{pct(sh_sup)} on the counted Bermudans ({names(supported)}); {pct(sh_all)} on all five", (f"{pct(sh5)} on the counted Bermudans ({names(supported5)}); " if supported5 else "no Bermudan counts; ") + f"{pct(sh5_all)} on all five",
                      f"{pct(syn_sh)} of the book", f"**{va}** / **{va5}**"],
                     ["(b) most Cheyette variants fail the secondary-fit rule", f"fewer than {pct(MOST)} of the 10 variants admitted",
                      f"{na_sup} of {nd_sup} admitted on the counted Bermudans; {na_all} of {nd_all} on all five", (f"{na5} of {nd5} admitted on the counted Bermudans; " if supported5 else "no Bermudan counts; ") + f"{na5_all} of {nd5_all} on all five",
                      f"{syn_n} of {syn_d} admitted", f"**{vb}** / **{vb5}**"],
                     ["(c) the normalised reserve is far below the raw one", f"normalised spread of the admitted variants <= {pct(SPREAD_RATIO)} of the raw spread",
                      f"Bermudans (counted): {nrm_sup:.1f} vs {raw_sup:.1f} bp = {pct(r_sup)}; all five {pct(r_all)}; Europeans {e_nrm:.2f} vs {e_raw:.2f} bp", "not evaluated (no model table for the 5-day window)",
                      f"Bermudans {nrm_syn:.1f} vs {raw_syn:.1f} bp = {pct(r_syn)}: the {pct(SPREAD_RATIO)} rule fails on the synthetic numbers too", f"**{vc}** for Bermudans (it also fails on the synthetic numbers) / n.e."],
                     ["(d) netting diversifies the book reserve strongly", f"1 - netted / sum >= {pct(DIVERSIFICATION)}", f"{pct(div, 1)} ({b('reserve_netted'):,.0f} vs {b('reserve_sum'):,.0f})", "not evaluated",
                      f"{pct(syn_div, 1)}", f"**{vd}** / n.e."]]), ""]
    md += [f"- **(a) {va} (20d), {va5} (5d).** The kappa band is {pct(sh_sup)} of the reserve of the counted Bermudans ({names(supported)}; {pct(sh_all)} of all five Bermudans, "
           f"{pct(b('attr_kappa') / b('reserve_sum'))} of the book sum; Phase 6: {pct(syn_sh)})"
           + (f"; 5-day window: {pct(sh5)} on {names(supported5)}." if supported5 else "; 5-day window: no Bermudan counts, not testable.")
           + (f" Reason: the secondary set pins kappa* only to a band of half-width {band_halfwidths} (the cube is reproduced to {rmse_min:.1f} bp at best), and the reserve is the price of moving kappa "
              "across that band." if supported else "")
           + f" Excluded: fill-dependent {names(fill_dependent)}; low support {names(low_support)} (their kappa band is a statement about the fill, not the market).",
           f"- **(b) {vb} (20d), {vb5} (5d).** {na_sup} of {nd_sup} Cheyette variants pass on the counted Bermudans ({na_all} of {nd_all} on all five; Phase 6: {syn_n} of {syn_d})"
           + (f"; 5-day window {na5} of {nd5}." if supported5 else "; 5-day window: no Bermudan counts, not testable.")
           + " The rule keeps a variant only if its secondary RMSE is within delta of the best clean variant's; the Cheyette grid fits the real cube's 1y / 2y-tenor Europeans worse than the best "
           f"variant by more than delta. Admitted (20d): {admitted_txt}.",
           f"- **(c) {vc}.** Single-exercise trades have a normalised spread of exactly {e_nrm:.2f} bp against a raw spread up to {e_raw:.2f} bp (by construction). For the Bermudans the "
           f"normalisation removes only {pct(1 - r_sup)} of the raw spread on the counted ones ({pct(1 - r_all)} on all five): the spread is the switch / kappa uncertainty, which normalisation does not "
           f"touch. The same rule on the Phase 6 synthetic numbers gives {pct(r_syn)}, so \"far below\" does not hold for Bermudans there either; at the reserve level the normalised book reserve is "
           f"{pct(b('reserve_sum') / b('raw_reserve_sum'))} of the raw one (Phase 6: {pct(num(syn_book['reserve_sum']) / num(syn_book['raw_reserve_sum']))}).",
           f"- **(d) {vd}.** Netting (the best single variant applied to the whole book) cuts the reserve from {b('reserve_sum'):,.0f} to {b('reserve_netted'):,.0f} ({pct(div, 1)}; Phase 6 {pct(syn_div, 1)}). "
           f"The book is long and short payers / receivers across 5 .. 20y structures, so one variant is rarely adverse for all legs; with only {b('n_joint_variants'):.0f} joint candidates the netted figure is "
           "itself a coarse number.", ""]

    # ---- 11. caveats -------------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 11. Caveats", "",
           "- The disseminated trades are a sample of the market: notionals are capped (`+`), block trades are excluded, there is no dealer or bid / ask, and premia are trade prices, not mids. "
           "About 15% of in-the-money vanilla trades still price below intrinsic and are dropped (with the ACT/365 convention it was about 29%: that was a 6 bp forward bias, removed by the "
           "day-count conversion). **Dropping them biases the kept in-the-money vols upward** (the dropped prints are the low ones), so the in-the-money wing of the pooled smile and the cell "
           "levels fitted with in-the-money trades lean high.",
           "- Four weeks of trades are pooled and each is priced on the Eris curve of its own execution date, so level drift over the window is mixed into the cell vols; the 5-day window shows how "
           "much the answer depends on that choice (section 9).",
           "- One single curve (OIS discount = SOFR projection), beta = 0, one smile pooled across all cells (rho(T), nu(T)), the ATM level is the only per-cell freedom; the cube is mostly filled "
           f"({len(cube) - len(observed)} of {len(cube)} cells), and the reserves of strips with low data support describe the fit, not the market.",
           f"- The fit is outlier-dominated (median |residual| {num(summ['20d']['median_abs_res_bp']):.1f} bp, {summ['20d']['n_gross']} gross prints carry {pct(num(summ['20d']['gross_sse_share']))} of the weighted SSE, "
           f"RMSE {num(summ['20d']['rmse_ex_gross_bp']):.1f} bp without them) and the smile is weakly identified (a flat ATM level per cell has a weighted RMSE of {num(summ['20d']['rmse_flat_atm_bp']):.1f} bp against "
           f"{num(summ['20d']['weighted_rmse_bp']):.1f} bp for the pooled smile). The Phase 6 secondary set (1y / 2y-tenor Europeans) is read off that cube, so RMSE* and the kappa band measure how "
           "far the fitted cube is from an LGM as much as the market's own mean reversion.",
           "- A trade is priced with its cell's ATM vol at its own expiry; the cell ATM vol is not corrected for the spread of expiries inside a bucket (windows up to +-33% of the node at 3m), see section 3.",
           "- The fill of the unobserved cells is a modelling choice: kappa* and the reserve of the Bermudans with enough data support are checked against two alternative fills in section 5b and only the "
           "fill-insensitive ones enter the verdicts.",
           "- Cheyette prices are Longstaff-Schwartz lows with Euler bias, the Andersen-Broadie gap is computed for the default variant only, and the stress runs price only the default Cheyette variant, "
           "exactly the Phase 6 caveats.", ""]
    write("real_report.md", "\n".join(md))
    print("wrote " + ", ".join(written) + f" into {res}")


if __name__ == "__main__":
    main(sys.argv)
