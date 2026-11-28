"""Tiny dependency-free SVG charts (small files that render directly on GitHub)."""
from __future__ import annotations

from html import escape

W, H, L, R, T, B = 760, 320, 56, 20, 40, 52


def _frame(title: str, ylabel: str, xlabel: str, ymin: float, ymax: float, nticks: int = 5) -> list[str]:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{L}" y="24" font-size="15" font-weight="bold" fill="#222">{escape(title)}</text>',
           f'<text x="14" y="{T + (H - T - B) / 2}" font-size="11" fill="#666" transform="rotate(-90 14 {T + (H - T - B) / 2})" text-anchor="middle">{escape(ylabel)}</text>',
           f'<text x="{W - R}" y="{H - B + 30}" font-size="11" fill="#666" text-anchor="end">{escape(xlabel)}</text>']
    for v in _ticks(ymin, ymax, nticks):
        y = T + (H - T - B) * (1 - (v - ymin) / (ymax - ymin))
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.0f}" y2="{y:.0f}" stroke="#eee"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.0f}" font-size="11" text-anchor="end" fill="#666">{v:g}</text>')
    return out


def _step(lo: float, hi: float, n: int) -> float:
    import math
    raw = (hi - lo) / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    import math
    st = _step(lo, hi, n)
    v = math.ceil(lo / st - 1e-9) * st
    out = []
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += st
    return out


def _nice(lo: float, hi: float, n: int = 5) -> tuple[float, float]:
    import math
    st = _step(lo, hi, n)
    return math.floor(lo / st) * st, math.ceil(hi / st) * st


def lines(x, series: dict, colors: dict, title: str, xlabel: str, ylabel: str,
          labels: dict | None = None, zero_line: bool = False) -> str:
    import numpy as np
    labels = labels or {}
    ymin = min(float(np.min(v)) for v in series.values())
    ymax = max(float(np.max(v)) for v in series.values())
    ymin, ymax = _nice(ymin, ymax)
    xmin, xmax = float(x[0]), float(x[-1])
    sx = lambda v: L + (W - L - R) * (v - xmin) / (xmax - xmin or 1)  # noqa: E731
    sy = lambda v: T + (H - T - B) * (1 - (v - ymin) / (ymax - ymin))  # noqa: E731
    out = _frame(title, ylabel, xlabel, ymin, ymax)
    for k in range(6):
        xv = xmin + (xmax - xmin) * k / 5
        out.append(f'<text x="{sx(xv):.0f}" y="{H - B + 16}" font-size="11" text-anchor="middle" fill="#666">{xv:.1f}</text>')
    if zero_line and ymin < 0 < ymax:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(0):.0f}" y2="{sy(0):.0f}" stroke="#999" stroke-dasharray="4 3"/>')
    lx = L
    for name, ys in series.items():
        pts = " ".join(f"{sx(a):.0f},{sy(b):.0f}" for a, b in zip(x, ys))
        width = 2.4 if name in ("true", "Actual") else 1.6
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[name]}" stroke-width="{width}"/>')
        lab = labels.get(name, name)
        out.append(f'<rect x="{lx}" y="{H - 22}" width="12" height="3" fill="{colors[name]}"/>'
                   f'<text x="{lx + 16}" y="{H - 17}" font-size="11" fill="#333">{escape(lab)}</text>')
        lx += 30 + 6.5 * len(lab)
    out.append("</svg>")
    return "\n".join(out)


def bars(groups: list[str], values: dict, colors: dict, title: str, ylabel: str) -> str:
    _, ymax = _nice(0, max(max(v) for v in values.values()) * 1.1)
    out = _frame(title, ylabel, "", 0, ymax)
    gw = (W - L - R) / len(groups)
    bw = gw * 0.7 / len(values)
    sy = lambda v: T + (H - T - B) * (1 - v / ymax)  # noqa: E731
    for gi, g in enumerate(groups):
        for si, (name, vals) in enumerate(values.items()):
            x = L + gi * gw + gw * 0.15 + si * bw
            out.append(f'<rect x="{x:.1f}" y="{sy(vals[gi]):.1f}" width="{bw - 3:.1f}" '
                       f'height="{sy(0) - sy(vals[gi]):.1f}" fill="{colors[name]}" rx="2"/>')
            out.append(f'<text x="{x + (bw - 3) / 2:.1f}" y="{sy(vals[gi]) - 4:.1f}" font-size="10" '
                       f'text-anchor="middle" fill="#333">{vals[gi]:.2f}</text>')
        out.append(f'<text x="{L + gi * gw + gw / 2:.1f}" y="{H - B + 16}" font-size="11" text-anchor="middle" fill="#222">{escape(g)}</text>')
    lx = L
    for name in values:
        out.append(f'<rect x="{lx}" y="{H - 24}" width="10" height="10" fill="{colors[name]}"/>'
                   f'<text x="{lx + 14}" y="{H - 15}" font-size="11" fill="#333">{escape(name)}</text>')
        lx += 30 + 6.5 * len(name)
    out.append("</svg>")
    return "\n".join(out)
