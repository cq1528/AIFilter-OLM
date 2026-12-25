"""Dependency-free SVG chart helpers (vector, theme-light, UTF-8 Chinese labels).

matplotlib's C-extension is refused by the local Windows application-control
policy, so the simulation report uses pure-Python SVG instead of PNG raster
plots.  Output is crisp, small and embeds directly into the HTML report.
"""
from html import escape
import numpy as np

FONT = "Microsoft YaHei, Segoe UI, DejaVu Sans, sans-serif"
INK = "#1f2937"
GRID = "#e5e7eb"
BG = "#ffffff"
_CID = [0]


def _f(v):
    if abs(v) >= 1000 or (0 < abs(v) < 0.001):
        return f"{v:.2e}"
    return f"{v:.4g}"


def _header(w, h):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" font-family="{FONT}" '
            f'style="background:{BG}">'
            f'<rect width="{w}" height="{h}" fill="{BG}"/>')


def _axes(w, h, m, xlim, ylim, xticks, yticks, xlabel, ylabel, title):
    L, R, T, B = m
    x0, x1 = xlim
    y0, y1 = ylim
    s = []
    if title:
        s.append(f'<text x="{w/2:.1f}" y="22" text-anchor="middle" '
                 f'font-size="15" font-weight="600" fill="{INK}">{escape(title)}</text>')
    for t in yticks:
        if not (y0 <= t <= y1):
            continue
        yp = T + (y1 - t) / (y1 - y0) * (h - T - B)
        s.append(f'<line x1="{L}" y1="{yp:.1f}" x2="{w-R}" y2="{yp:.1f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{L-7}" y="{yp+4:.1f}" text-anchor="end" '
                 f'font-size="11" fill="#6b7280">{escape(_f(t))}</text>')
    for t in xticks:
        if not (x0 <= t <= x1):
            continue
        xp = L + (t - x0) / (x1 - x0) * (w - L - R)
        s.append(f'<line x1="{xp:.1f}" y1="{T}" x2="{xp:.1f}" '
                 f'y2="{h-B}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{xp:.1f}" y="{h-B+18}" text-anchor="middle" '
                 f'font-size="11" fill="#6b7280">{escape(_f(t))}</text>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#9ca3af"/>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{h-B}" stroke="#9ca3af"/>')
    s.append(f'<text x="{(L+w-R)/2:.1f}" y="{h-6}" text-anchor="middle" '
             f'font-size="12" fill="#4b5563">{escape(xlabel)}</text>')
    s.append(f'<text x="14" y="{(T+h-B)/2:.1f}" text-anchor="middle" '
             f'font-size="12" fill="#4b5563" '
             f'transform="rotate(-90 14 {(T+h-B)/2:.1f})">{escape(ylabel)}</text>')
    return "".join(s), (L, R, T, B)


def line_chart(series, xlim, ylim, xlabel="", ylabel="", title="",
               xticks=None, yticks=None, w=920, h=340,
               bands=None, hlines=None, legend=True, stride=1):
    """series: [{x, y, color, label, width, dash, opacity}]; x/y arrays or scalars."""
    m = (64, 20, 40, 46)
    L, R, T, B = m
    if xticks is None:
        xticks = np.linspace(xlim[0], xlim[1], 7)
    if yticks is None:
        yticks = np.linspace(ylim[0], ylim[1], 6)
    _CID[0] += 1
    cid = f"clip{_CID[0]}"
    out = [_header(w, h)]
    ax, _ = _axes(w, h, m, xlim, ylim, xticks, yticks, xlabel, ylabel, title)
    out.append(ax)
    out.append(f'<defs><clipPath id="{cid}"><rect x="{L}" y="{T}" '
               f'width="{w-L-R}" height="{h-T-B}"/></clipPath></defs>')
    out.append(f'<g clip-path="url(#{cid})">')

    def sx(x):
        return L + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * (w - L - R)

    def sy(y):
        return T + (ylim[1] - np.asarray(y)) / (ylim[1] - ylim[0]) * (h - T - B)

    for seg in (bands or []):
        xa, xb = sx(seg["x0"]), sx(seg["x1"])
        out.append(f'<rect x="{xa:.1f}" y="{T}" width="{max(xb-xa,0.4):.1f}" '
                   f'height="{h-T-B}" fill="{seg.get("color","#f59e0b")}" '
                   f'opacity="{seg.get("opacity",0.10)}"/>')
    for hl in (hlines or []):
        yp = float(sy(hl["y"]))
        out.append(f'<line x1="{L}" y1="{yp:.1f}" x2="{w-R}" y2="{yp:.1f}" '
                   f'stroke="{hl["color"]}" stroke-width="1.3" '
                   f'stroke-dasharray="{hl.get("dash","5 4")}"/>')
        if hl.get("label"):
            out.append(f'<text x="{w-R-4}" y="{yp-5:.1f}" text-anchor="end" '
                       f'font-size="10" fill="{hl["color"]}">{escape(hl["label"])}</text>')

    for s in series:
        x = np.asarray(s["x"], dtype=float)[::stride]
        y = np.asarray(s["y"], dtype=float)[::stride]
        xp, yp = sx(x), sy(y)
        if "fill" in s:
            lo = np.asarray(s["fill"], dtype=float)[::stride]
            lp = sy(lo)
            pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xp, yp))
            pts += " " + " ".join(f"{a:.1f},{b:.1f}"
                                  for a, b in zip(xp[::-1], lp[::-1]))
            out.append(f'<polygon points="{pts}" fill="{s["color"]}" '
                       f'opacity="{s.get("fill_opacity",0.13)}"/>')
        if s.get("width", 1.8) > 0:
            pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xp, yp))
            dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
            out.append(f'<polyline points="{pts}" fill="none" '
                       f'stroke="{s["color"]}" stroke-width="{s.get("width",1.8)}" '
                       f'opacity="{s.get("opacity",1.0)}"'
                       f'{dash} stroke-linejoin="round"/>')
    out.append("</g>")
    if legend:
        ly = T + 8
        for s in series:
            if not s.get("label"):
                continue
            lx = w - R - 196
            out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+22}" y2="{ly}" '
                       f'stroke="{s["color"]}" stroke-width="2.4"/>')
            out.append(f'<text x="{lx+28}" y="{ly+4}" font-size="11" '
                       f'fill="{INK}">{escape(s["label"])}</text>')
            ly += 17
    out.append("</svg>")
    return "".join(out)


def scatter_chart(xs, ys, xlim, ylim, xlabel="", ylabel="", title="",
                  color="#2563eb", trend=None, w=520, h=340):
    m = (62, 18, 40, 46)
    L, R, T, B = m
    out = [_header(w, h)]
    ax, _ = _axes(w, h, m, xlim, ylim,
                  np.linspace(xlim[0], xlim[1], 6),
                  np.linspace(ylim[0], ylim[1], 6), xlabel, ylabel, title)
    out.append(ax)

    def sx(x):
        return L + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * (w - L - R)

    def sy(y):
        return T + (ylim[1] - np.asarray(y)) / (ylim[1] - ylim[0]) * (h - T - B)
    xp, yp = sx(xs), sy(ys)
    for a, b in zip(xp, yp):
        out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="1.6" '
                   f'fill="{color}" opacity="0.35"/>')
    if trend is not None:
        tx, ty = trend
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(sx(tx), sy(ty)))
        out.append(f'<polyline points="{pts}" fill="none" stroke="#dc2626" '
                   f'stroke-width="2.2"/>')
    out.append("</svg>")
    return "".join(out)


def bar_chart(labels, groups, ylabel="", title="", w=920, h=340,
              ylim=None, value_fmt="{:.3f}"):
    """groups: [{name, values, color}]."""
    m = (64, 20, 40, 58)
    L, R, T, B = m
    vals = np.concatenate([np.asarray(g["values"], float) for g in groups])
    if ylim is None:
        ylim = (0.0, float(np.nanmax(vals)) * 1.18 + 1e-9)
    out = [_header(w, h)]
    ax, _ = _axes(w, h, m, (0, len(labels)), ylim,
                  np.arange(len(labels)) + 0.5, np.linspace(ylim[0], ylim[1], 6),
                  "", ylabel, title)
    out.append(ax)
    for j, lab in enumerate(labels):
        out.append(f'<text x="{L + (j+0.5)/len(labels)*(w-L-R):.1f}" '
                   f'y="{h-B+18}" text-anchor="middle" font-size="10.5" '
                   f'fill="#4b5563">{escape(str(lab))}</text>')
    n = len(groups)
    slot = (w - L - R) / len(labels)
    bw = slot / (n + 1.0)
    for j in range(len(labels)):
        for k, g in enumerate(groups):
            v = float(np.asarray(g["values"])[j])
            x = L + j * slot + (k + 0.5) * bw
            yp = T + (ylim[1] - v) / (ylim[1] - ylim[0]) * (h - T - B)
            yb = T + (ylim[1] - ylim[0]) / (ylim[1] - ylim[0]) * (h - T - B)
            out.append(f'<rect x="{x:.1f}" y="{yp:.1f}" width="{bw*0.86:.1f}" '
                       f'height="{max(yb-yp,0.5):.1f}" fill="{g["color"]}" '
                       f'rx="2"/>')
            if n <= 3:
                out.append(f'<text x="{x+bw*0.43:.1f}" y="{yp-4:.1f}" '
                           f'text-anchor="middle" font-size="9" '
                           f'fill="#6b7280">{value_fmt.format(v)}</text>')
    ly = T + 8
    for g in groups:
        lx = w - R - 190
        out.append(f'<rect x="{lx}" y="{ly-9}" width="14" height="10" '
                   f'fill="{g["color"]}" rx="2"/>')
        out.append(f'<text x="{lx+20}" y="{ly}" font-size="11" '
                   f'fill="{INK}">{escape(g["name"])}</text>')
        ly += 17
    out.append("</svg>")
    return "".join(out)


def reliability_chart(bins, cal, w=520, h=340):
    obs = [b["observed_err"] for b in bins]
    pred = [b["predicted_err"] for b in bins]
    ymax = max(obs + pred + [cal.tol]) * 1.2
    x = np.arange(len(bins), dtype=float)
    out = [_header(w, h)]
    m = (62, 18, 40, 46)
    L, R, T, B = m
    ax, _ = _axes(w, h, m, (-0.5, len(bins) - 0.5), (0, ymax),
                  np.arange(len(bins)), np.linspace(0, ymax, 6),
                  "uncertainty quantile bin", "absolute error (fraction FS)",
                  "Uncertainty calibration: predicted vs observed error")
    out.append(ax)

    def sy(y):
        return T + (ymax - np.asarray(y)) / ymax * (h - T - B)
    for i, (o, p) in enumerate(zip(obs, pred)):
        x0 = L + (i - 0.32) / len(bins) * (w - L - R)
        x1 = L + (i + 0.32) / len(bins) * (w - L - R)
        yo, yp = float(sy(o)), float(sy(p))
        out.append(f'<rect x="{x0:.1f}" y="{yo:.1f}" width="{x1-x0:.1f}" '
                   f'height="{max(h-B-yo,0.5):.1f}" fill="#93c5fd" opacity="0.85"/>')
        out.append(f'<line x1="{x0:.1f}" y1="{yp:.1f}" x2="{x1:.1f}" '
                   f'y2="{yp:.1f}" stroke="#dc2626" stroke-width="2.5"/>')
    ytol = float(sy(cal.tol))
    out.append(f'<line x1="{L}" y1="{ytol:.1f}" x2="{w-R}" y2="{ytol:.1f}" '
               f'stroke="#059669" stroke-dasharray="5 4" stroke-width="1.4"/>')
    out.append(f'<text x="{w-R-4}" y="{ytol-5:.1f}" text-anchor="end" '
               f'font-size="10" fill="#059669">tolerance 2%FS</text>')
    out.append(f'<text x="{L+8}" y="{T+16}" font-size="10.5" fill="#4b5563">'
               f'blue = observed error, red = predicted E[e]</text>')
    out.append("</svg>")
    return "".join(out)
