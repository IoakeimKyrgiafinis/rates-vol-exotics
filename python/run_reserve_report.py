"""Phase 6 report: model uncertainty, reserve, desk limits and stress tests (standard library only, no matplotlib).

    C:/msys64/ucrt64/bin/python.exe python/run_reserve_report.py [results_dir]

Reads the CSVs written by rvx_reserve_demo (default results/): reserve_models.csv (trade x variant), reserve_trades.csv, reserve_book.csv, reserve_limits.csv (structure table),
reserve_stress.csv, reserve_delta_sensitivity.csv and kappa_implied.csv. Writes next to them:
  reserve_report.md                   the numbers in tables (kappa band, raw vs normalised divergence, variants, reserve and attribution, limits, stress);
  reserve_divergence_<trade>.svg      per Bermudan: divergence of every variant from the desk model, raw (the model's own price) and normalised (SABR European floor + the
                                      variant's switch premium), bp of notional;
  kappa_rmse_<trade>.svg              per book Bermudan: RMSE of the secondary Europeans against the cube as a function of the LGM mean reversion kappa, the admissible band
                                      (RMSE <= minimum + 0.5 bp) shaded and kappa* marked;
  reserve_by_structure_{long,short}.svg   reserve per unit notional (bp) of ATM Bermudans by maturity x lockout, payer and receiver.

Colours: the dataviz skill's reference categorical slots 1 and 2 (blue / orange) for the two series of every chart (at most two series per chart, so the first-three-slot
validation covers them), text in the ink tokens, light and dark surfaces; every bar and point carries its value as a hover title and every chart has a legend.
"""
import csv
import math
import pathlib
import re
import sys
from xml.sax.saxutils import escape

FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"
LIGHT = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", axis="#c3c2b7", s1="#2a78d6", s2="#eb6834", band="#d6e6fa")
DARK = dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#2c2c2a", axis="#383835", s1="#3987e5", s2="#d95926", band="#1f3552")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(line for line in f if line.strip() and not line.startswith("#"))]
    header, body = rows[0], rows[1:]
    out = []
    for r in body:
        if len(r) != len(header):
            raise ValueError(f"{path}: row with {len(r)} fields, header has {len(header)}")
        out.append(dict(zip(header, r)))
    if not out:
        raise ValueError(f"{path}: no data rows")
    return out


def num(x):
    x = x.strip()
    return float("nan") if x == "" else float(x)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def theme_css():
    def block(t):
        return ";".join(f"--{k}:{v}" for k, v in t.items()) + ";"
    return (f"<style>:root{{{block(LIGHT)}}}@media (prefers-color-scheme: dark){{:root{{{block(DARK)}}}}}"
            ".bg{fill:var(--surface)}.t1{fill:var(--ink)}.t2{fill:var(--ink2)}.grid{stroke:var(--grid)}.axis{stroke:var(--axis)}"
            ".b1{fill:var(--s1)}.b2{fill:var(--s2)}.l1{stroke:var(--s1);fill:none}.p1{fill:var(--s1);stroke:var(--surface);stroke-width:2}.band{fill:var(--band)}"
            ".mark{stroke:var(--s2);fill:none}</style>")


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    t = math.floor(lo / step) * step
    ticks = []
    while t <= hi + 1e-9 * step:
        ticks.append(round(t, 10))
        t += step
    return ticks


def svg_wrap(w, h, title, subtitle, parts):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' role='img'><title>{escape(title)}</title>"
            f"<desc>{escape(subtitle)}</desc>{theme_css()}<rect width='100%' height='100%' class='bg'/>{''.join(parts)}</svg>")


def legend(names, x, y):
    parts, lx = [], x
    for s, n in enumerate(names):
        parts.append(f"<rect x='{lx}' y='{y}' width='12' height='12' class='b{s + 1}'/><text x='{lx + 18}' y='{y + 11}' class='t1' font-size='12' {FONT}>{escape(n)}</text>")
        lx += 40 + 7 * len(n)
    return parts


def bars(title, subtitle, labels, series, names, ylabel, unit, width=820, rotate=False):
    """Grouped bars (two series at most), values may be negative; hover title on every bar."""
    W, H, L, R, T = width, 430 if rotate else 400, 74, 24, 92
    B = 120 if rotate else 62
    pw, ph = W - L - R, H - T - B
    allv = [v for s in series for v in s if math.isfinite(v)] + [0.0]
    ticks = nice_ticks(min(allv), max(allv), 6)
    lo, hi = min(ticks[0], min(allv)), max(ticks[-1], max(allv))
    sy = lambda v: T + ph - (v - lo) / (hi - lo) * ph  # noqa: E731
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>{escape(title)}</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>{escape(subtitle)}</text>"]
    for t in ticks:
        parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(t):.1f}' y2='{sy(t):.1f}' class='grid'/>"
                     f"<text x='{L - 8}' y='{sy(t) + 4:.1f}' text-anchor='end' class='t2' font-size='11' {FONT}>{t:,.4g}</text>")
    parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(0):.1f}' y2='{sy(0):.1f}' class='axis'/>")
    n, k = len(labels), len(series)
    gw = pw / n
    bw = gw * 0.78 / k
    for g, lab in enumerate(labels):
        gx = L + gw * g + gw * 0.11
        cx, cy = L + gw * (g + 0.5), T + ph + 16
        if rotate:
            parts.append(f"<text x='{cx:.1f}' y='{cy}' text-anchor='end' class='t2' font-size='11' {FONT} transform='rotate(-40 {cx:.1f} {cy})'>{escape(lab)}</text>")
        else:
            parts.append(f"<text x='{cx:.1f}' y='{cy + 2}' text-anchor='middle' class='t2' font-size='11' {FONT}>{escape(lab)}</text>")
        for s in range(k):
            v = series[s][g]
            if not math.isfinite(v):
                continue
            y0, y1 = sorted((sy(0), sy(v)))
            parts.append(f"<rect x='{gx + bw * s:.1f}' y='{y0:.1f}' width='{max(bw - 2, 1):.1f}' height='{max(y1 - y0, 0.5):.1f}' class='b{s + 1}' rx='2'>"
                         f"<title>{escape(lab)}, {escape(names[s])}: {v:,.2f} {unit}</title></rect>")
    parts.append(f"<text x='14' y='{T + ph / 2}' text-anchor='middle' class='t2' font-size='11' {FONT} transform='rotate(-90 14 {T + ph / 2})'>{escape(ylabel)}</text>")
    parts += legend(names, L, 58)
    return svg_wrap(W, H, title, subtitle, parts)


def kappa_chart(title, subtitle, pts, k_star, rmse_star, lo, hi, delta):
    """RMSE (bp) against kappa: line over the feasible grid points, band shaded, kappa* marked."""
    W, H, L, R, T, B = 820, 400, 74, 24, 92, 56
    pw, ph = W - L - R, H - T - B
    ks = [p[0] for p in pts]
    ok = [p for p in pts if math.isfinite(p[1])]
    kmin, kmax = min(ks), max(ks)
    ymax = max(p[1] for p in ok)
    ticks = nice_ticks(0.0, ymax, 5)
    top = ticks[-1]
    sx = lambda k: L + (k - kmin) / (kmax - kmin) * pw  # noqa: E731
    sy = lambda v: T + ph - v / top * ph  # noqa: E731
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>{escape(title)}</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>{escape(subtitle)}</text>",
             f"<rect x='{sx(lo):.1f}' y='{T}' width='{max(sx(hi) - sx(lo), 1):.1f}' height='{ph}' class='band'><title>admissible band [{lo:.4f}, {hi:.4f}] (RMSE &lt;= {rmse_star + delta:.2f} bp)</title></rect>"]
    for t in ticks:
        parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(t):.1f}' y2='{sy(t):.1f}' class='grid'/>"
                     f"<text x='{L - 8}' y='{sy(t) + 4:.1f}' text-anchor='end' class='t2' font-size='11' {FONT}>{t:g}</text>")
    for k in nice_ticks(kmin, kmax, 5):
        if kmin - 1e-12 <= k <= kmax + 1e-12:
            parts.append(f"<text x='{sx(k):.1f}' y='{T + ph + 18}' text-anchor='middle' class='t2' font-size='11' {FONT}>{k:.2f}</text>")
    parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{T + ph}' y2='{T + ph}' class='axis'/>")
    segs, cur = [], []
    for k, v in pts:
        if math.isfinite(v):
            cur.append((k, v))
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    for seg in segs:
        parts.append("<polyline points='" + " ".join(f"{sx(k):.1f},{sy(v):.1f}" for k, v in seg) + "' class='l1' stroke-width='2'/>")
    for k, v in ok:
        parts.append(f"<circle cx='{sx(k):.1f}' cy='{sy(v):.1f}' r='4' class='p1'><title>kappa {k:.3f}: RMSE {v:.3f} bp</title></circle>")
    parts.append(f"<line x1='{sx(k_star):.1f}' x2='{sx(k_star):.1f}' y1='{T}' y2='{T + ph}' class='mark' stroke-width='2' stroke-dasharray='5 4'><title>kappa* {k_star:.4f}, RMSE {rmse_star:.3f} bp</title></line>")
    parts.append(f"<text x='{sx(k_star) + 6:.1f}' y='{T + 14}' class='t1' font-size='12' {FONT}>kappa* {k_star:.4f}  (RMSE {rmse_star:.2f} bp)</text>")
    parts.append(f"<text x='{L + pw / 2}' y='{H - 12}' text-anchor='middle' class='t2' font-size='11' {FONT}>LGM mean reversion kappa</text>")
    parts.append(f"<text x='14' y='{T + ph / 2}' text-anchor='middle' class='t2' font-size='11' {FONT} transform='rotate(-90 14 {T + ph / 2})'>RMSE of the secondary set (bp of normal vol)</text>")
    parts.append(f"<rect x='{L}' y='58' width='12' height='12' class='band'/><text x='{L + 18}' y='69' class='t1' font-size='12' {FONT}>admissible band (RMSE &lt;= minimum + {delta:g} bp)</text>")
    parts.append(f"<circle cx='{L + 330}' cy='64' r='4' class='p1'/><text x='{L + 340}' y='69' class='t1' font-size='12' {FONT}>RMSE at each kappa of the grid</text>")
    return svg_wrap(W, H, title, subtitle, parts)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def f2(x, d=2):
    return "n/a" if not math.isfinite(x) else f"{x:,.{d}f}"


def main(argv):
    root = pathlib.Path(__file__).resolve().parent.parent
    res = pathlib.Path(argv[1]) if len(argv) > 1 else root / "results"
    models = read_csv(res / "reserve_models.csv")
    trades = read_csv(res / "reserve_trades.csv")
    book = {r["metric"]: r["value"] for r in read_csv(res / "reserve_book.csv")}
    structs = read_csv(res / "reserve_limits.csv")
    stress = read_csv(res / "reserve_stress.csv")
    kappa = read_csv(res / "kappa_implied.csv")
    delta_sens = read_csv(res / "reserve_delta_sensitivity.csv")
    written = []

    def write(name, text):
        (res / name).write_text(text, encoding="utf-8")
        written.append(name)

    ids = [t["trade_id"] for t in trades]
    notional = {t["trade_id"]: num(t["notional"]) for t in trades}
    qty = {t["trade_id"]: num(t["quantity"]) for t in trades}
    by_trade = {i: [r for r in models if r["trade_id"] == i] for i in ids}
    md = ["# Phase 6: model uncertainty, reserve and desk limits", "",
          "Generated by `python/run_reserve_report.py` from the CSVs of `rvx_reserve_demo`. Prices are in bp of notional unless a column says otherwise; "
          "the book is 100m of notional per position (signed quantity).", ""]

    # ---- kappa ---------------------------------------------------------------------------------------------------------------------------------------------
    summ = {r["trade_id"]: r for r in kappa if r["row_type"] == "summary"}
    md += ["## 1. Market-implied mean reversion", "",
           "LGM calibrated to the co-terminal strip (Atm mode: every strip instrument at its own forward, so kappa* does not depend on the trade's strike) at each kappa of a fine grid; "
           "RMSE (bp of normal vol) of the secondary Europeans (1y and 2y tenors at the strip expiries, at the forward) against the cube; band = {kappa : RMSE <= RMSE* + delta}. "
           "A fit with kappa* on the scan edge or a band open on a side is flagged in the table and in every CSV (kappa_flags); the desk model is still the strike-matched LGM "
           "at the trade's strike with this kappa*.", ""]
    rows = []
    for i in ids:
        if i in summ:
            s = summ[i]
            flags = ", ".join(x for x, c in (("kappa* at grid edge", s["at_grid_edge"] == "1"), ("band open low", s["open_low"] == "1"), ("band open high", s["open_high"] == "1")) if c)
            rows.append([i, f"{num(s['kappa_star']):.4f}", f2(num(s["rmse_star_bp"]), 3), f"{num(s['band_lo']):.4f}", f"{num(s['band_hi']):.4f}", s["n_instruments"], flags or "-"])
    md += [md_table(["Bermudan", "kappa*", "RMSE* bp", "band low", "band high", "# secondary", "flags"], rows), ""]
    flagged = [(t["trade_id"], t["kappa_flags"]) for t in trades if t.get("kappa_flags")]
    if flagged:
        md += ["**Kappa-fit flags in the book: " + "; ".join(f"{i}: {f}" for i, f in flagged) + ".** The reserve of these trades rests on a kappa that the secondary set does not bound.", ""]
    else:
        md += ["No kappa-fit flag in the book (kappa* inside the scanned range, band closed on both sides for every book trade).", ""]
    sw = [r for r in summ.values()]
    if sw:
        ks = [num(r["kappa_star"]) for r in sw]
        md += [f"Over all {len(sw)} Bermudans valued (book and structure grid) kappa* ranges from {min(ks):.4f} to {max(ks):.4f}; "
               f"{sum(1 for r in sw if r['open_low'] == '1' or r['open_high'] == '1' or r['at_grid_edge'] == '1')} of them have a band open at a grid edge.", ""]
    for i in ids:
        pts = [(num(r["kappa"]), num(r["rmse_bp"]) if r["feasible"] == "1" else float("nan")) for r in kappa if r["trade_id"] == i and r["row_type"] == "curve"]
        if pts and i in summ:
            s = summ[i]
            name = f"kappa_rmse_{slug(i)}.svg"
            write(name, kappa_chart(f"{i}: secondary-set RMSE against kappa", "co-terminal strip calibrated per kappa; secondary Europeans (1y / 2y tenors) vs the cube", pts,
                                    num(s["kappa_star"]), num(s["rmse_star_bp"]), num(s["band_lo"]), num(s["band_hi"]), num(s["delta_bp"])))
            md.append(f"![kappa RMSE {i}]({name})")
    md.append("")

    # ---- divergence ----------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 2. Divergence between the models, raw and normalised", "",
           "Raw = the model's own price. Normalised = SABR European floor + the variant's switch premium (Bermudan minus its own largest co-terminal European): it removes each "
           "model's smile-calibration error on the Europeans and leaves the switch-option uncertainty. Spread = max - min over the admissible variants in the reserve "
           "(desk, kappa band, Atm calibration, the Cheyette variants that fit the secondary set). `vol bp` = spread / desk parallel vega. A variant is admissible only if its calibration "
           "is clean and its RMSE on the secondary set (the cube's 1y / 2y tenors at the strip expiries, at the forward, co-terminal excluded) is <= the best clean variant's + delta "
           "(delta = 0.5 bp, the same option as the kappa band; LGM variants are scored with the kappa fit's Atm metric); rejected variants have the reason `secondary fit` and the "
           "Cheyette Monte Carlo is skipped for them. The desk model and single-exercise trades are exempt.", ""]
    rows = []
    for i in ids:
        rs = [r for r in by_trade[i] if r["in_reserve"] == "1" and r["admissible"] == "1" and r["priced"] == "1"]
        desk = next(r for r in by_trade[i] if r["variant"] == "desk")
        raw = [num(r["raw_bp"]) for r in rs]
        nrm = [num(r["normalised_bp"]) for r in rs]
        rv = [num(r["raw_div_vega_bp"]) for r in rs]
        nv = [num(r["norm_div_vega_bp"]) for r in rs]
        rsp, nsp = max(raw) - min(raw), max(nrm) - min(nrm)
        rows.append([i, f2(num(desk["raw_bp"])), f2(rsp), f2(nsp), f2(max(rv) - min(rv)) if all(map(math.isfinite, rv)) else "n/a",
                     f2(max(nv) - min(nv)) if all(map(math.isfinite, nv)) else "n/a", f"{len(rs)}"])
    md += [md_table(["trade", "desk price bp", "raw spread bp", "normalised spread bp", "raw spread (vol bp)", "normalised spread (vol bp)", "# admissible variants"], rows), ""]
    for i in ids:
        rs = by_trade[i]
        desk = next(r for r in rs if r["variant"] == "desk")
        ref = num(desk["secondary_reference_bp"])
        md += [f"### {i}", "",
               f"{desk['description']}; quantity {desk['quantity']}, desk kappa {num(desk['desk_kappa']):.4f}, band [{num(desk['band_lo']):.4f}, {num(desk['band_hi']):.4f}], "
               f"SABR European floor {num(desk['sabr_floor_bp']):.2f} bp. Secondary-fit reference RMSE {f2(ref)} bp (the best clean variant): a variant is admitted only if its "
               f"secondary RMSE is <= reference + delta" + (" (single-exercise trade: reported, not applied)." if i[0] == "E" else ".")
               + (f" **Kappa-fit flag: {desk['kappa_flags']}.**" if desk.get("kappa_flags") else ""), ""]
        rows = []
        for r in rs:
            if r["group"] == "floor":
                continue
            ab = f"; AB gap {num(r['ab_gap_bp']):.2f} bp ({100 * num(r['ab_gap_rel']):.2f}%)" if math.isfinite(num(r["ab_gap_bp"])) else ""
            rows.append([r["variant"], r["group"] + ("" if r["in_reserve"] == "1" else " (ref.)"), "yes" if r["admissible"] == "1" else "NO", f2(num(r["secondary_rmse_bp"])),
                         f2(num(r["raw_bp"])), f2(num(r["switch_premium_bp"])), f2(num(r["normalised_bp"])), f2(num(r["normalised_se_bp"])), f2(num(r["raw_div_bp"])),
                         f2(num(r["norm_div_bp"])), (r["reason"] + ab).strip("; ") or "-"])
        md += [md_table(["variant", "group", "admissible", "secondary RMSE bp", "raw bp", "switch premium bp", "normalised bp", "norm. s.e.", "raw div bp", "norm. div bp", "note"], rows), ""]
        labels = [r["variant"] for r in rs if r["group"] not in ("floor", "desk") and r["priced"] == "1"]
        if len(labels) >= 3 and desk["family"] == "lgm" and "B" == i[0]:
            sel = [r for r in rs if r["group"] not in ("floor", "desk") and r["priced"] == "1"]
            name = f"reserve_divergence_{slug(i)}.svg"
            write(name, bars(f"{i}: divergence from the desk model", "bp of notional; raw = the model's own price, normalised = SABR European floor + switch premium (the lgm_grid_* bars are reference rows, not in the reserve)",
                             [r["variant"] for r in sel], [[num(r["raw_div_bp"]) for r in sel], [num(r["norm_div_bp"]) for r in sel]], ["raw", "normalised"],
                             "divergence from the desk (bp of notional)", "bp", width=980, rotate=True))
            md += [f"![divergence {i}]({name})", ""]

    # ---- reserve ---------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 3. Reserve per trade and for the book", "",
           "Conservative side by sign of quantity, + 2 s.e. Monte Carlo buffer on the extreme variant; no netting across trades in the headline. Attribution is incremental in the "
           "order kappa band, factor structure / skew, calibration choice, MC buffer. Score = reserve / |desk parallel vega| (bp of normal vol); flagged above 2 bp. "
           "Currency units, position level.", ""]
    rows = []
    for t in trades:
        if t["defined"] == "1":
            res_ = num(t["reserve"])
            sh = lambda k: f"{100 * num(t[k]) / res_:.0f}%" if res_ > 0 else "-"  # noqa: E731
            rows.append([t["trade_id"], t["quantity"], f"{res_:,.0f}", f"{num(t['reserve_bp_of_notional']):.2f}", f"{num(t['half_range']):,.0f}", f"{num(t['raw_reserve']):,.0f}",
                         t["binding_variant"] or "-", sh("attr_kappa"), sh("attr_factor"), sh("attr_calibration"), sh("attr_mc"), t["score_bp"], "ABOVE" if t["above_threshold"] == "1" else "ok"])
        else:
            rows.append([t["trade_id"], t["quantity"], "UNDEFINED", "-", "-", "-", t["flag"], "-", "-", "-", "-", "-", "-"])
    md += [md_table(["trade", "qty", "reserve", "bp of notional", "half-range", "raw reserve", "binding variant", "kappa", "factor / skew", "calibration", "MC", "score bp", "limit"], rows), ""]
    for t in trades:
        if t["defined"] == "1" and int(t["n_secondary_excluded"]) > 0:
            md.append(f"- {t['trade_id']}: {t['n_secondary_excluded']} in-reserve variant(s) rejected by the secondary-fit rule (reference {f2(num(t['secondary_reference_bp']))} bp), "
                      f"{t['n_alternatives']} admitted alternatives.")
    md.append("")
    b = lambda k: num(book[k])  # noqa: E731
    md += [f"**Book reserve (sum, no netting): {b('reserve_sum'):,.0f}**; netted alternative (every variant applied to the whole book jointly, `{book['netted_variant']}`, "
           f"{b('n_joint_variants'):.0f} candidates): {b('reserve_netted'):,.0f} (diversification {100 * b('diversification'):.1f}%). Raw (un-normalised) reserve: sum "
           f"{b('raw_reserve_sum'):,.0f}, netted {b('raw_reserve_netted'):,.0f}. Half-range sum {b('half_range_sum'):,.0f}.", "",
           f"Attribution of the sum: kappa band {b('attr_kappa'):,.0f}, factor / skew {b('attr_factor'):,.0f}, calibration choice {b('attr_calibration'):,.0f}, MC buffer {b('attr_mc'):,.0f}.", "",
           f"Book limits: reserve / |net PV| {100 * b('reserve_over_pv_net'):.2f}% (net PV {b('pv_net'):,.0f}; against the gross PV {b('pv_gross'):,.0f}: {100 * b('reserve_over_pv_gross'):.2f}%); "
           f"book parallel vega {b('vega_per_bp'):,.0f} per bp, reserve = {b('reserve_over_vega_bp'):.2f} bp of parallel vol; top-3 trades hold {100 * b('top_share'):.1f}% of the reserve "
           f"({book['top_ids']}); {b('n_flagged'):.0f} trade(s) above the score threshold.", ""]

    # ---- sensitivity to delta ----------------------------------------------------------------------------------------------------------------------------------------
    deltas = sorted({num(r["delta_bp"]) for r in delta_sens})
    md += ["## 4. Sensitivity of the reserve to delta", "",
           "delta is the one tolerance shared by the kappa band and by the secondary-fit admissibility of every variant. For each delta the book is revalued (the kappa fit is repeated, the band "
           "moves, Cheyette variants are re-admitted); the Monte Carlo prices do not depend on delta. Reserve in currency units, position level, + 2 s.e. buffer; in brackets the number "
           "of admitted alternatives.", ""]
    rows = []
    for i in ids:
        row = [i]
        for d in deltas:
            r = next(x for x in delta_sens if x["trade_id"] == i and num(x["delta_bp"]) == d)
            row.append(f"{num(r['reserve']):,.0f} ({r['n_alternatives']})" if r["defined"] == "1" else "UNDEFINED")
        rows.append(row)
    brow = ["**BOOK (sum)**"]
    for d in deltas:
        r = next(x for x in delta_sens if x["trade_id"] == "BOOK" and num(x["delta_bp"]) == d)
        brow.append(f"**{num(r['reserve']):,.0f}**" + ("" if r["defined"] == "1" else " (incomplete)"))
    rows.append(brow)
    md += [md_table(["trade"] + [f"delta = {d:g} bp" for d in deltas], rows), ""]
    for i in ids:
        for d in deltas:
            r = next(x for x in delta_sens if x["trade_id"] == i and num(x["delta_bp"]) == d)
            if r["admitted_variants"] and i[0] == "B":
                md.append(f"- {i}, delta {d:g} bp: band [{num(r['band_lo']):.4f}, {num(r['band_hi']):.4f}], binding `{r['binding_variant']}`, admitted: {r['admitted_variants'].replace(';', ', ')}.")
    md.append("")

    # ---- structure limits ---------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 5. Structure limits", "",
           "Reserve per unit notional (bp) of ATM Bermudans, long and short positions, and the notional that a reserve budget buys (`max notional`, currency units of notional). "
           "The structure table values 22 Bermudans with the full model set: the ten Cheyette variants are calibrated and scored on every structure's secondary set and the Monte Carlo "
           "runs for the admitted variants only (no hand-picked subset).", ""]
    nflag = sorted({r["structure"] for r in structs if r.get("kappa_flags")})
    if nflag:
        md += ["Kappa-fit flags: " + ", ".join(nflag) + ".", ""]
    key = lambda r: (num(r["maturity"]), num(r["lockout"]))  # noqa: E731
    structures = sorted({key(r) for r in structs})
    rows = []
    for m, l in structures:
        cell = {}
        for r in structs:
            if key(r) == (m, l):
                cell[(r["side"], r["position"])] = r
        any_row = next(iter(cell.values()))
        def c(side, pos, f="reserve_bp"):
            r = cell.get((side, pos))
            return "-" if r is None or r["defined"] != "1" else f"{num(r[f]):,.2f}" if f == "reserve_bp" else f"{num(r[f]):,.0f}"
        rows.append([f"{m:g}nc{l:g}", f"{num(any_row['kappa_star']):.3f}", f"[{num(any_row['band_lo']):.3f}, {num(any_row['band_hi']):.3f}]",
                     c("payer", "long"), c("payer", "short"), c("receiver", "long"), c("receiver", "short"),
                     c("payer", "long", "max_notional"), c("receiver", "long", "max_notional")])
    md += [md_table(["structure", "kappa*", "band", "payer long bp", "payer short bp", "receiver long bp", "receiver short bp", "max notional payer long", "max notional receiver long"], rows), ""]
    for pos in ("long", "short"):
        labs = [f"{m:g}nc{l:g}" for m, l in structures]
        def ser(side):
            out = []
            for m, l in structures:
                r = next((x for x in structs if key(x) == (m, l) and x["side"] == side and x["position"] == pos and x["defined"] == "1"), None)
                out.append(num(r["reserve_bp"]) if r else float("nan"))
            return out
        name = f"reserve_by_structure_{pos}.svg"
        write(name, bars(f"Model reserve by structure, {pos} position", "ATM Bermudans, reserve per unit notional (normalised, conservative side, + 2 s.e.)", labs, [ser("payer"), ser("receiver")],
                         ["payer", "receiver"], "reserve (bp of notional)", "bp", width=900))
        md += [f"![reserve by structure {pos}]({name})", ""]
    md.append("")

    # ---- stress ----------------------------------------------------------------------------------------------------------------------------------------------
    md += ["## 6. Stress tests", "",
           "Reduced model set: LGM band / grid / Atm in full, only the default Cheyette variant priced; the whole Cheyette grid is still scored on the secondary set, so the secondary-fit "
           "rule is applied with the full-set reference and the default variant is admitted or rejected as in the full set (the kappa scenarios do not apply the rule to the shifted LGM "
           "variants). kappa* and its band are re-estimated on the stressed cube; the kappa scenarios shift the desk kappa and its band. Currency units; P&L is under the desk model. "
           "The first row is the base with the FULL model set; compare each scenario with the `base` row of the reduced set (model set column), not with the full-set row.", ""]
    rows = []
    for r in stress:
        if r["trade_id"] == "BOOK":
            tr = [x for x in stress if x["scenario"] == r["scenario"] and x["trade_id"] != "BOOK"]
            chg = [x["trade_id"] for x in tr if x["ordering_changed"] == "1"]
            fl = sorted({x["kappa_flags"] for x in tr if x.get("kappa_flags")})
            rows.append([r["scenario"], r["model_set"], f"{num(r['pnl']):,.0f}", f"{num(r['reserve']):,.0f}", f"{num(r['delta_reserve']):+,.0f}", f"{num(r['reserve_netted']):,.0f}",
                         ", ".join(chg) if chg else "none", "; ".join(fl) if fl else "-"])
    md += [md_table(["scenario", "model set", "book P&L", "book reserve", "change in reserve", "netted reserve", "model ordering changed for", "kappa-fit flags"], rows), ""]

    md += ["## 7. Caveats", "",
           "- Synthetic fixture market (a normal-SABR surface with beta = 0 and a hand-made par curve), single curve; the numbers show the method, not a market.",
           "- A DESK reserve: the cost of marking at the desk model instead of the most conservative admissible model of the set. It is not the regulatory prudent-valuation (AVA) "
           "calculation, which has further uncertainty classes and prescribes 90% confidence ranges.",
           "- The model set is a finite grid: kappa within a fitted band, one Atm calibration, a (rho, kappa2) grid of one two-factor model with a linear local-vol skew and FixedSkew. "
           "Models outside it (stochastic-vol Cheyette, other factor structures, smile dynamics) are not reserved for.",
           "- Cheyette values are Longstaff-Schwartz lows with a rule-replicated s.e.; the 2 s.e. buffer covers pricing and rule noise, not the Euler bias (+0.1 to +0.5% for long Bermudans at 24 steps / year, Phase 4).",
           "- The Andersen-Broadie gap check is run for the default Cheyette variant only; the other Cheyette variants are admitted on calibration status and the secondary-fit rule.",
           "- Admissibility rests on the secondary-fit rule: a variant is kept only if its RMSE on the cube's 1y / 2y-tenor Europeans inside the strip's expiry range is within delta "
           "(0.5 bp) of the best variant's. That makes the reserve depend on delta (section 4) and on which instruments make up the secondary set; Cheyette variants that cannot reproduce "
           "the cube's tenor structure (the rho -0.9 corner: 8 - 16 bp) are no longer reserved for.",
           "- kappa is identified only through the 1y / 2y-tenor Europeans inside the strip's expiry range; on real data with sparse quotes the band may be open (flagged in section 1). "
           "kappa* is fitted with the Atm strip calibration, so it does not depend on the trade's strike (a strike-matched fit lets kappa* absorb the smile of an off-ATM trade); the desk model "
           "is still the strike-matched LGM at the trade's strike.",
           "- The stress runs price only the default Cheyette variant (reduced model set); where the secondary-fit rule rejects it (on the fixture: all three book Bermudans) the reduced set has no "
           "Cheyette variant at all for that trade, so the stress reserve of such a trade is an LGM reserve and the stress says nothing about the factor structure. Compare a scenario with the `base` row of the reduced set, not with the "
           "full-set row or section 3.", ""]
    write("reserve_report.md", "\n".join(md))
    print("wrote " + ", ".join(written) + f" into {res}")


if __name__ == "__main__":
    main(sys.argv)
