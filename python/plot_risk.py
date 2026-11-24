"""SVG risk charts for the Phase 5 book (standard library only, no matplotlib).

    C:/msys64/ucrt64/bin/python.exe python/plot_risk.py [results_dir]

Reads the CSVs written by rvx_risk_demo (default results/): risk_vega.csv (trade x expiry x tenor), risk_dv01.csv (trade x par pillar, with the DV01 under a held
model calibration next to the recalibrated one) and, when present, risk_summary.csv (descriptions). Writes next to them:
  risk_vega_<trade>.svg   heatmap of the vega per 1 bp of cell ATM vol on the expiry x tenor grid for every Bermudan and for the whole book. For a "<end>nc<lockout>"
                          Bermudan the dashed line is its co-terminal strip, the points (exercise time, end - exercise time) placed on the grid by linear interpolation of
                          the node positions: the vega sits on the cells around that line (the cube interpolates bilinearly between the nodes the line passes through);
  risk_dv01_book.svg      bars of the book's DV01 per par pillar;
  risk_dv01_<trade>.svg   for every Bermudan (LGM): DV01 per pillar with the calibration recalibrated (market sensitivity) and with zeta held (model sensitivity).

Colours: the dataviz skill's reference categorical slots for the two bar series (blue / orange) and, for the heatmaps, a diverging scheme (orange = positive, blue =
negative, white-ish at zero) drawn as the series colour at an opacity proportional to |value| over the surface, so it follows the light / dark theme. Every cell and bar
carries its value as text or a hover title.
"""
import csv
import math
import pathlib
import re
import sys
from xml.sax.saxutils import escape

FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"
LIGHT = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", axis="#c3c2b7", pos="#eb6834", neg="#2a78d6", s1="#2a78d6", s2="#eb6834")
DARK = dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#2c2c2a", axis="#383835", pos="#d95926", neg="#3987e5", s1="#3987e5", s2="#d95926")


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


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def theme_css():
    def block(t):
        return ";".join(f"--{k}:{v}" for k, v in t.items()) + ";"
    return (f"<style>:root{{{block(LIGHT)}}}@media (prefers-color-scheme: dark){{:root{{{block(DARK)}}}}}"
            ".bg{fill:var(--surface)}.t1{fill:var(--ink)}.t2{fill:var(--ink2)}.grid{stroke:var(--grid)}.axis{stroke:var(--axis)}"
            ".pos{fill:var(--pos)}.neg{fill:var(--neg)}.b1{fill:var(--s1)}.b2{fill:var(--s2)}.cell{stroke:var(--surface);stroke-width:2}</style>")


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


def fmt_k(v):
    return f"{v / 1000:.1f}k" if abs(v) >= 995 else f"{v:.0f}"


def axis_position(nodes, v):
    """Position of the value v on a categorical axis whose nodes sit at 0, 1, 2, ...: linear between nodes, clamped at the ends."""
    if v <= nodes[0]:
        return 0.0
    if v >= nodes[-1]:
        return float(len(nodes) - 1)
    for k in range(len(nodes) - 1):
        if nodes[k] <= v <= nodes[k + 1]:
            return k + (v - nodes[k]) / (nodes[k + 1] - nodes[k])
    return 0.0


def heatmap(title, subtitle, expiries, tenors, values, strip=None):
    """values[(expiry, tenor)] -> vega; strip: list of (expiry, tenor) points of the co-terminal strip, or None."""
    W, H, L, T, cw, ch = 640, 0, 86, 92, 96, 52
    H = T + ch * len(expiries) + 56
    W = max(560, L + cw * len(tenors) + 40)
    vmax = max(abs(v) for v in values.values()) or 1.0
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>{escape(title)}</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>{escape(subtitle)}</text>",
             f"<text x='{L + cw * len(tenors) / 2}' y='{T - 14}' text-anchor='middle' class='t2' font-size='11' {FONT}>swap tenor</text>",
             f"<text x='14' y='{T + ch * len(expiries) / 2}' text-anchor='middle' class='t2' font-size='11' {FONT} transform='rotate(-90 14 {T + ch * len(expiries) / 2})'>option expiry</text>"]
    for j, tn in enumerate(tenors):
        parts.append(f"<text x='{L + cw * (j + 0.5)}' y='{T - 2}' text-anchor='middle' class='t2' font-size='11' {FONT}>{tn:g}y</text>")
    for i, ex in enumerate(expiries):
        parts.append(f"<text x='{L - 8}' y='{T + ch * (i + 0.5) + 4}' text-anchor='end' class='t2' font-size='11' {FONT}>{ex:g}y</text>")
        for j, tn in enumerate(tenors):
            v = values[(ex, tn)]
            cls = "pos" if v >= 0 else "neg"
            op = min(1.0, abs(v) / vmax) * 0.85
            x, y = L + cw * j, T + ch * i
            parts.append(f"<rect x='{x}' y='{y}' width='{cw}' height='{ch}' class='cell' fill='none'/>"
                         f"<rect x='{x}' y='{y}' width='{cw}' height='{ch}' class='cell {cls}' fill-opacity='{op:.3f}'><title>{ex:g}y x {tn:g}y: {v:,.1f} per 1 bp</title></rect>")
            parts.append(f"<text x='{x + cw / 2}' y='{y + ch / 2 + 4}' text-anchor='middle' class='t1' font-size='12' {FONT}>{fmt_k(v)}</text>")
    if strip:
        pts = " ".join(f"{L + cw * (axis_position(tenors, tn) + 0.5):.1f},{T + ch * (axis_position(expiries, ex) + 0.5):.1f}" for ex, tn in strip)
        parts.append(f"<polyline points='{pts}' fill='none' class='axis' stroke-width='2' stroke-dasharray='5 4'><title>co-terminal strip</title></polyline>")
        for ex, tn in strip:
            parts.append(f"<circle cx='{L + cw * (axis_position(tenors, tn) + 0.5):.1f}' cy='{T + ch * (axis_position(expiries, ex) + 0.5):.1f}' r='3' class='t1'/>")
        parts.append(f"<text x='{L}' y='{H - 14}' class='t2' font-size='11' {FONT}>dashed: co-terminal strip (exercise time, end - exercise time)</text>")
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img'><title>{escape(title)}</title>"
            f"<desc>{escape(subtitle)}</desc>{theme_css()}<rect width='100%' height='100%' class='bg'/>{''.join(parts)}</svg>")


def bars(title, subtitle, labels, series, names):
    """Grouped bars: series = list of value lists (one per name), labels one per group."""
    W, H, L, R, T, B = 820, 400, 74, 24, 84, 56
    pw, ph = W - L - R, H - T - B
    allv = [v for s in series for v in s] + [0.0]
    ticks = nice_ticks(min(allv), max(allv), 6)
    lo, hi = min(ticks[0], min(allv)), max(ticks[-1], max(allv))
    sy = lambda v: T + ph - (v - lo) / (hi - lo) * ph  # noqa: E731
    parts = [f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>{escape(title)}</text>",
             f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>{escape(subtitle)}</text>"]
    for t in ticks:
        parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(t):.1f}' y2='{sy(t):.1f}' class='grid'/>"
                     f"<text x='{L - 8}' y='{sy(t) + 4:.1f}' text-anchor='end' class='t2' font-size='11' {FONT}>{t:,.0f}</text>")
    parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(0):.1f}' y2='{sy(0):.1f}' class='axis'/>")
    n, k = len(labels), len(series)
    gw = pw / n
    bw = gw * 0.7 / k
    for g, lab in enumerate(labels):
        gx = L + gw * g + gw * 0.15
        parts.append(f"<text x='{L + gw * (g + 0.5):.1f}' y='{T + ph + 18}' text-anchor='middle' class='t2' font-size='11' {FONT}>{escape(lab)}</text>")
        for s in range(k):
            v = series[s][g]
            y0, y1 = sorted((sy(0), sy(v)))
            parts.append(f"<rect x='{gx + bw * s:.1f}' y='{y0:.1f}' width='{bw - 1:.1f}' height='{max(y1 - y0, 0.5):.1f}' class='b{s + 1}'>"
                         f"<title>{escape(lab)}y pillar, {escape(names[s])}: {v:,.1f} per 1 bp</title></rect>")
    parts.append(f"<text x='{L + pw / 2}' y='{H - 10}' text-anchor='middle' class='t2' font-size='11' {FONT}>par pillar (years)</text>")
    parts.append(f"<text x='14' y='{T + ph / 2}' text-anchor='middle' class='t2' font-size='11' {FONT} transform='rotate(-90 14 {T + ph / 2})'>DV01 per 1 bp</text>")
    if k > 1:
        lx = L
        for s in range(k):
            parts.append(f"<rect x='{lx}' y='58' width='12' height='12' class='b{s + 1}'/><text x='{lx + 18}' y='69' class='t1' font-size='12' {FONT}>{escape(names[s])}</text>")
            lx += 40 + 7 * len(names[s])
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img'><title>{escape(title)}</title>"
            f"<desc>{escape(subtitle)}</desc>{theme_css()}<rect width='100%' height='100%' class='bg'/>{''.join(parts)}</svg>")


def main(argv):
    root = pathlib.Path(__file__).resolve().parent.parent
    res = pathlib.Path(argv[1]) if len(argv) > 1 else root / "results"
    vega_rows = read_csv(res / "risk_vega.csv")
    dv01_rows = read_csv(res / "risk_dv01.csv")
    desc = {}
    if (res / "risk_summary.csv").exists():
        for r in read_csv(res / "risk_summary.csv"):
            desc[r["trade_id"]] = r["description"]

    trades = []
    for r in vega_rows:
        if r["trade_id"] not in trades:
            trades.append(r["trade_id"])
    written = []
    for tid in trades:
        rows = [r for r in vega_rows if r["trade_id"] == tid]
        expiries = sorted({float(r["expiry_years"]) for r in rows})
        tenors = sorted({float(r["tenor_years"]) for r in rows})
        values = {(float(r["expiry_years"]), float(r["tenor_years"])): float(r["vega"]) for r in rows}
        m = re.search(r"(\d+(?:\.\d+)?)nc(\d+(?:\.\d+)?)", desc.get(tid, "") + " " + tid)
        strip = None
        if m:
            end, lock = float(m.group(1)), float(m.group(2))
            strip = [(t, end - t) for t in [lock + k for k in range(int(end - lock))] if t < end]
        is_book = tid == "BOOK"
        if not is_book and not m:
            continue  # heatmaps for the book and the Bermudans (the European vega is one bilinear stencil, see risk_vega.csv)
        title = "Vega, book (quantity-weighted)" if is_book else f"Vega, {desc.get(tid, tid)}"
        sub = "per 1 bp of cell ATM normal vol" + ("" if is_book else ", per unit quantity")
        out = res / f"risk_vega_{slug(tid)}.svg"
        out.write_text(heatmap(title, sub, expiries, tenors, values, strip), encoding="utf-8", newline="\n")
        written.append(out)

    for tid in trades:
        rows = [r for r in dv01_rows if r["trade_id"] == tid]
        labels = [f"{float(r['pillar_tenor_years']):.3g}" for r in rows]
        recal = [float(r["dv01"]) for r in rows]
        held = [float(r["dv01_held_calibration"]) for r in rows]
        if tid == "BOOK":
            out = res / "risk_dv01_book.svg"
            out.write_text(bars("DV01 by par pillar, book (quantity-weighted)", "central 1 bp bump of one par quote, curve re-bootstrapped, StickyAtm smile", labels, [recal], ["DV01"]),
                           encoding="utf-8", newline="\n")
            written.append(out)
        elif any(abs(a - b) > 1e-9 * (1 + abs(a)) for a, b in zip(recal, held)):
            out = res / f"risk_dv01_{slug(tid)}.svg"
            out.write_text(bars(f"DV01 by par pillar, {desc.get(tid, tid)}", "recalibrated LGM (market sensitivity) against zeta held (model sensitivity), per unit quantity",
                                labels, [recal, held], ["recalibrated", "zeta held"]), encoding="utf-8", newline="\n")
            written.append(out)
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
