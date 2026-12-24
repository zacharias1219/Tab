"""Static SVG charts for the results page. No JS: hover text comes from <title>, values from the tables."""

from __future__ import annotations

import math
from typing import Any

from report.markup import Raw, esc, interval, signed

SERIES = {  # categorical slots 1-3 for the AutoML systems; floors are neutral with distinct shapes
    "tab": ("--series-1", "circle"),
    "flaml": ("--series-2", "circle"),
    "autogluon": ("--series-3", "circle"),
}
NEUTRAL_SHAPES = {"hgb_default": "square", "logreg": "triangle", "prior": "diamond"}

LABELS = {
    "tab": "Tab",
    "flaml": "FLAML",
    "autogluon": "AutoGluon",
    "hgb_default": "default gradient boosting",
    "logreg": "logistic regression",
    "prior": "class prior",
}


def label(system: str) -> str:
    return LABELS.get(system, system)


def style_of(system: str) -> tuple[str, str]:
    return SERIES.get(system, ("--neutral", NEUTRAL_SHAPES.get(system, "diamond")))


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values (steps of 1, 2 or 5 x 10^n) that cover [lo, hi]."""
    span = max(hi - lo, 1e-9)
    raw = span / target
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * (1 - 1e-9))
    first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    return [round(i * step, 10) for i in range(first, max(last, first + 1) + 1)]


def _decimals(ticks: list[float]) -> int:
    return max(0, -math.floor(math.log10(ticks[1] - ticks[0]) + 1e-9))


def _tick_label(v: float, nd: int) -> str:
    return f"{v + 0.0:.{nd}f}".replace("-", "−")


def _marker(system: str, x: float, y: float, title: str | None = None) -> str:
    var, shape = style_of(system)
    style = f"class='pt' style='fill:var({var})'"
    if shape == "circle":
        m = f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' {style}/>"
    elif shape == "square":
        m = f"<rect x='{x - 4.5:.1f}' y='{y - 4.5:.1f}' width='9' height='9' rx='1.5' {style}/>"
    elif shape == "triangle":
        m = f"<path d='M{x:.1f},{y - 6:.1f} l5.5,10 l-11,0 Z' {style}/>"
    else:
        m = f"<path d='M{x:.1f},{y - 6:.1f} l6,6 l-6,6 l-6,-6 Z' {style}/>"
    if title is None:
        return m
    return (
        m
        + f"<circle cx='{x:.1f}' cy='{y:.1f}' r='11' class='hit'><title>{esc(title)}</title></circle>"
    )


def scatter(per_dataset: list[dict[str, Any]]) -> Raw:
    """Primary plot (PREREG section 2): mean skill vs actual seconds, log x."""
    pts = [r for r in per_dataset if r.get("median_actual_s") and r.get("mean_skill") is not None]
    if not pts:
        return Raw("")
    W, H, L, R, T, B = 760, 380, 56, 20, 16, 48
    xs = [math.log10(max(r["median_actual_s"], 1e-2)) for r in pts]
    ys = [r["mean_skill"] for r in pts]
    x0, x1 = math.floor(min(xs)), math.ceil(max(xs) + 1e-9)
    if x1 == x0:
        x1 = x0 + 1
    ticks = nice_ticks(min(0.0, *ys), max(0.1, *ys))
    y0, y1, nd = ticks[0], ticks[-1], _decimals(ticks)

    def sx(v: float) -> float:
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def sy(v: float) -> float:
        return T + (1 - (v - y0) / (y1 - y0)) * (H - T - B)

    g = []
    for d in range(x0, x1 + 1):
        g.append(
            f"<line x1='{sx(d):.1f}' x2='{sx(d):.1f}' y1='{T}' y2='{H - B}' class='grid'/>"
            f"<text x='{sx(d):.1f}' y='{H - B + 18}' class='tick' text-anchor='middle'>{10**d:g} s</text>"
        )
    for v in ticks:
        g.append(
            f"<line x1='{L}' x2='{W - R}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' class='grid{' zero' if v == 0 else ''}'/>"
            f"<text x='{L - 8}' y='{sy(v) + 4:.1f}' class='tick y' text-anchor='end'>{_tick_label(v, nd)}</text>"
        )
    marks = [
        _marker(
            r["system"],
            sx(xv),
            sy(yv),
            f"{label(r['system'])} on {r['dataset']}: skill {yv:.3f}, {r['median_actual_s']:.1f} s",
        )
        for r, xv, yv in zip(pts, xs, ys, strict=True)
    ]
    systems = sorted({r["system"] for r in pts}, key=lambda s: (s not in SERIES, s))
    legend = "".join(
        f"<span class='lg'><svg width='14' height='14' viewBox='0 0 14 14' aria-hidden='true'>{_marker(s, 7, 7)}</svg>{esc(label(s))}</span>"
        for s in systems
    )
    mid = (T + H - B) / 2
    return Raw(
        "<figure class='chart'><figcaption>Skill score versus actual seconds: one mark per system and dataset, "
        "mean over folds. Higher is better, left is cheaper. Hover a mark for its values.</figcaption>"
        f"<div class='legend'>{legend}</div><div class='plot' tabindex='0'>"
        f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Scatter of skill score against actual seconds. The tables below list every value.'>"
        + "".join(g)
        + f"<text x='{(L + W - R) / 2}' y='{H - 8}' class='axis-label' text-anchor='middle'>actual seconds (log scale, measured by the runner)</text>"
        + f"<text x='14' y='{mid}' class='axis-label' text-anchor='middle' transform='rotate(-90 14 {mid})'>skill score</text>"
        + "".join(marks)
        + "</svg></div></figure>"
    )


def forest(comparisons: list[dict[str, Any]], primary: str) -> Raw:
    """Headline intervals: mean skill difference to each baseline, 95% interval, zero marked."""
    rows = [c for c in comparisons if c.get("ci_low") is not None and c.get("ci_high") is not None]
    if not rows:
        return Raw("")
    W, L, R, T, RH = 760, 190, 190, 12, 40
    H = T + RH * len(rows) + 46
    ticks = nice_ticks(
        min(0.0, *(c["ci_low"] for c in rows)), max(0.0, *(c["ci_high"] for c in rows))
    )
    x0, x1, nd = ticks[0], ticks[-1], _decimals(ticks)
    bottom = T + RH * len(rows)

    def sx(v: float) -> float:
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    g = [
        f"<line x1='{sx(v):.1f}' x2='{sx(v):.1f}' y1='{T}' y2='{bottom}' class='grid{' zero' if v == 0 else ''}'/>"
        f"<text x='{sx(v):.1f}' y='{bottom + 18}' class='tick' text-anchor='middle'>{_tick_label(v, nd)}</text>"
        for v in ticks
    ]
    for i, c in enumerate(rows):
        y = T + RH * i + RH / 2
        g.append(
            f"<text x='{L - 12}' y='{y + 4}' class='row-label' text-anchor='end'>vs {esc(label(c['baseline']))}</text>"
            f"<line x1='{sx(c['ci_low']):.1f}' x2='{sx(c['ci_high']):.1f}' y1='{y}' y2='{y}' class='ci'/>"
            f"<circle cx='{sx(c['mean_diff']):.1f}' cy='{y}' r='5' class='pt' style='fill:var(--series-1)'/>"
            f"<text x='{W - R + 14}' y='{y + 4}' class='row-value'>{signed(c['mean_diff'], 3)} ({esc(interval(c))})</text>"
        )
    return Raw(
        f"<figure class='chart'><figcaption>Mean skill difference, {esc(label(primary))} minus baseline, with 95% bootstrap "
        "interval over datasets. An interval that crosses zero is a tie.</figcaption><div class='plot' tabindex='0'>"
        f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Mean skill difference and 95% interval per baseline. The table below lists every value.'>"
        + "".join(g)
        + f"<text x='{(L + W - R) / 2}' y='{H - 6}' class='axis-label' text-anchor='middle'>← baseline better · {esc(label(primary))} better →</text>"
        "</svg></div></figure>"
    )


def diagram() -> Raw:
    steps = [
        ("Datasets", "one split per fold: labelled train, unlabelled test"),
        ("Runner", "one process per run; measures time and memory"),
        ("System", "Tab, FLAML, AutoGluon or a floor; writes probabilities"),
        ("evalkit", "scores them against labels the system never saw"),
        ("This page", "built from schema-checked results.json"),
    ]
    return Raw(
        "<ol class='flow' aria-label='Data flow'>"
        + "".join(f"<li><strong>{esc(t)}</strong><span>{esc(s)}</span></li>" for t, s in steps)
        + "</ol>"
    )
