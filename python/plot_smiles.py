"""SVG smile charts, one per swaption tenor (standard library only, no matplotlib).

    C:/msys64/ucrt64/bin/python.exe python/plot_smiles.py [results_dir]

Reads the CSVs written by rvx_sabr_demo (default results/): sabr_smiles.csv (market vs model vol at the quoted strikes),
sabr_smiles_dense.csv (the SABR cube's model smile on a fine strike grid) and, when present, sabr_fit.csv (for the RMSE in the
subtitle). Writes sabr_smiles_tenor_<t>y.svg next to them: for one tenor, the normal vol (bp) against the strike offset from the
at-the-money forward (bp), market quotes as dots and the calibrated SABR smile as a line, one colour per expiry.

Colours: the six-slot categorical palette of the dataviz skill's reference instance (validated: lightness band, chroma floor,
adjacent-pair CVD separation and normal-vision floor pass in both modes; light-mode contrast against the surface is below 3:1 for
three slots, so every series is also identified by a legend entry, a direct label at the right end and a hover title). The SVG
carries a prefers-color-scheme: dark block with the dark-surface steps.
"""
import csv
import math
import pathlib
import sys
from xml.sax.saxutils import escape

FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"
LIGHT = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", axis="#c3c2b7",
             series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"])
DARK = dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#2c2c2a", axis="#383835",
            series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"])


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(line for line in f if line.strip() and not line.startswith("#"))]
    header, body = rows[0], rows[1:]
    out = []
    for r in body:
        if len(r) != len(header):
            raise ValueError(f"{path}: row with {len(r)} fields, header has {len(header)}")
        out.append({k: v for k, v in zip(header, r)})
    if not out:
        raise ValueError(f"{path}: no data rows")
    return out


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


def theme_css():
    def block(t):
        s = "".join(f"--s{i + 1}:{c};" for i, c in enumerate(t["series"]))
        return f"--surface:{t['surface']};--ink:{t['ink']};--ink2:{t['ink2']};--grid:{t['grid']};--axis:{t['axis']};{s}"
    return (f"<style>:root{{{block(LIGHT)}}}@media (prefers-color-scheme: dark){{:root{{{block(DARK)}}}}}"
            ".bg{fill:var(--surface)}.t1{fill:var(--ink)}.t2{fill:var(--ink2)}.grid{stroke:var(--grid)}.axis{stroke:var(--axis)}"
            ".dot{stroke:var(--surface);stroke-width:2}</style>")


def spread_labels(ys, min_gap):
    """Vertical positions for direct labels: sorted, pushed apart to at least min_gap, kept in order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = {}
    prev = -1e9
    for i in order:
        p = max(ys[i], prev + min_gap)
        pos[i] = p
        prev = p
    # pull the whole stack back up if it was pushed down as a block
    shift = sum(pos[i] - ys[i] for i in order) / len(order)
    return [pos[i] - 0.5 * shift for i in range(len(ys))]


def render(tenor, market, dense, rmse_by_expiry):
    """SVG text of the smile chart of one tenor. market / dense: {expiry: [(offset_bp, vol_bp), ...]} sorted by offset."""
    expiries = sorted(dense)
    xs_all = [x for e in expiries for x, _ in dense[e]]
    ys_all = [y for e in expiries for _, y in dense[e]] + [y for e in expiries for _, y in market.get(e, [])]
    xlo, xhi = min(xs_all), max(xs_all)
    yticks = nice_ticks(min(ys_all), max(ys_all), 6)
    ylo, yhi = min(yticks[0], min(ys_all)), max(yticks[-1], max(ys_all))
    xticks = [x for x in range(-250, 251, 50) if xlo <= x <= xhi]

    W, H, L, R, T, B = 820, 480, 64, 70, 84, 52
    pw, ph = W - L - R, H - T - B
    sx = lambda x: L + (x - xlo) / (xhi - xlo) * pw  # noqa: E731
    sy = lambda y: T + ph - (y - ylo) / (yhi - ylo) * ph  # noqa: E731

    tn = f"{tenor:g}"
    parts = [
        f"<text x='{L}' y='24' class='t1' font-size='15' font-weight='600' {FONT}>SABR smiles, {escape(tn)}y swap tenor (beta = 0, ATM-exact)</text>",
        f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>dots: market normal vols, lines: calibrated SABR; "
        f"RMSE {min(rmse_by_expiry.values()):.2f}-{max(rmse_by_expiry.values()):.2f} bp</text>"
        if rmse_by_expiry else
        f"<text x='{L}' y='44' class='t2' font-size='12' {FONT}>dots: market normal vols, lines: calibrated SABR</text>",
    ]
    for y in yticks:
        py = sy(y)
        parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{py:.1f}' y2='{py:.1f}' class='grid'/>")
        parts.append(f"<text x='{L - 8}' y='{py + 4:.1f}' text-anchor='end' class='t2' font-size='11' {FONT}>{y:g}</text>")
    for x in xticks:
        parts.append(f"<text x='{sx(x):.1f}' y='{T + ph + 18}' text-anchor='middle' class='t2' font-size='11' {FONT}>{x:+d}</text>"
                     if x else f"<text x='{sx(x):.1f}' y='{T + ph + 18}' text-anchor='middle' class='t2' font-size='11' {FONT}>ATM</text>")
    parts.append(f"<line x1='{sx(0):.1f}' x2='{sx(0):.1f}' y1='{T}' y2='{T + ph}' class='axis' stroke-dasharray='3 3'/>")
    parts.append(f"<line x1='{L}' x2='{L + pw}' y1='{T + ph}' y2='{T + ph}' class='axis'/>")
    parts.append(f"<text x='{L + pw / 2}' y='{H - 10}' text-anchor='middle' class='t2' font-size='11' {FONT}>strike minus forward (bp)</text>")
    parts.append(f"<text x='14' y='{T + ph / 2}' text-anchor='middle' class='t2' font-size='11' {FONT} "
                 f"transform='rotate(-90 14 {T + ph / 2})'>normal vol (bp)</text>")

    # legend (always present for >= 2 series)
    lx = L
    for i, e in enumerate(expiries):
        parts.append(f"<line x1='{lx}' x2='{lx + 16}' y1='64' y2='64' stroke='var(--s{i % 6 + 1})' stroke-width='2'/>"
                     f"<circle cx='{lx + 8}' cy='64' r='4' fill='var(--s{i % 6 + 1})' class='dot'/>")
        label = f"{e:g}y"
        parts.append(f"<text x='{lx + 22}' y='68' class='t1' font-size='12' {FONT}>{label}</text>")
        lx += 40 + 7 * len(label)
    parts.append(f"<text x='{lx + 4}' y='68' class='t2' font-size='12' {FONT}>expiry</text>")

    # model lines first, then market dots on top (2px surface ring so overlapping dots stay readable), then direct labels
    for i, e in enumerate(expiries):
        col = f"var(--s{i % 6 + 1})"
        d = " ".join(f"{'M' if k == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for k, (x, y) in enumerate(dense[e]))
        parts.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2' stroke-linejoin='round'><title>{e:g}y expiry, SABR model</title></path>")
    for i, e in enumerate(expiries):
        col = f"var(--s{i % 6 + 1})"
        for x, y in market.get(e, []):
            parts.append(f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='4' fill='{col}' class='dot'>"
                         f"<title>{e:g}y x {escape(tn)}y, K - F = {x:+.0f} bp: market {y:.2f} bp</title></circle>")
    ends = [sy(dense[e][-1][1]) for e in expiries]
    for i, (e, y) in enumerate(zip(expiries, spread_labels(ends, 13.0))):
        parts.append(f"<text x='{L + pw + 8}' y='{y + 4:.1f}' class='t1' font-size='12' {FONT}>{e:g}y</text>")

    body = "".join(parts)
    desc = escape(f"Market and SABR-calibrated normal vols against strike offset for the {tn}y tenor, expiries "
                  + ", ".join(f"{e:g}y" for e in expiries))
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}' role='img'>"
            f"<title>SABR smiles, {escape(tn)}y tenor</title><desc>{desc}</desc>{theme_css()}"
            f"<rect width='100%' height='100%' class='bg'/>{body}</svg>")


def main(argv):
    root = pathlib.Path(__file__).resolve().parent.parent
    res = pathlib.Path(argv[1]) if len(argv) > 1 else root / "results"
    market_rows = read_csv(res / "sabr_smiles.csv")
    dense_rows = read_csv(res / "sabr_smiles_dense.csv")
    fit = {}
    fit_path = res / "sabr_fit.csv"
    if fit_path.exists():
        for r in read_csv(fit_path):
            fit[(float(r["expiry"]), float(r["tenor"]))] = float(r["rmse_bp"])

    tenors = sorted({float(r["tenor"]) for r in dense_rows})
    written = []
    for tenor in tenors:
        market, dense, rmse = {}, {}, {}
        for r in market_rows:
            if float(r["tenor"]) == tenor:
                market.setdefault(float(r["expiry"]), []).append((float(r["strike_offset_bp"]), float(r["market_vol_bp"])))
        for r in dense_rows:
            if float(r["tenor"]) == tenor:
                dense.setdefault(float(r["expiry"]), []).append((float(r["strike_offset_bp"]), float(r["model_vol_bp"])))
        for e in dense:
            dense[e].sort()
            market[e] = sorted(market.get(e, []))
            if (e, tenor) in fit:
                rmse[e] = fit[(e, tenor)]
        out = res / f"sabr_smiles_tenor_{tenor:g}y.svg"
        out.write_text(render(tenor, market, dense, rmse), encoding="utf-8", newline="\n")
        written.append(out)
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
