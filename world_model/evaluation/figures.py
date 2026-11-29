"""Experiment figures from the aggregated core-suite results (outputs/core/results.json), as standalone SVG.

No plotting dependency: each chart is a small hand-written SVG with CSS
variables, so it renders in a browser in light and dark mode.

Uncertainty: every point is the mean over training seeds (each seed is one
number, its mean over the paired evaluation episodes). The interval is the
95% Student-t interval over seeds, mean +/- t_{0.975, n-1} * SEM, with
n = number of seeds. With n = 5, t = 2.78, so the intervals are wide by
design. Within-seed episode variation is not shown as replication.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import Any

from scipy import stats

CONDITIONS = ("current_K1", "current_K4", "history_K1", "history_K4")
DEPLOYABLE = "learned_dynamics/learned_value"
COLOURS = {c: f"var(--series-{i + 1})" for i, c in enumerate(CONDITIONS)}
MARKERS = dict(zip(CONDITIONS, ("circle", "square", "triangle", "diamond")))
SVG_STYLE = """<style>
svg{--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;--grid:#e4e4e4;--baseline:#8c8c8c;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;
font:12px system-ui,-apple-system,sans-serif}
@media (prefers-color-scheme:dark){svg{--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#333333;--baseline:#9c9c9c;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;
--series-5:#e24d8b}}
</style>"""


def t_interval(mean: float | None, sem: float | None, n: int, level: float = 0.95) -> tuple[float, float] | None:
    """mean +/- t_{(1+level)/2, n-1} * sem; None when undefined (n < 2 or missing values)."""
    if mean is None or sem is None or n < 2 or not math.isfinite(sem):
        return None
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * sem
    return mean - half, mean + half


def across_seeds(values) -> dict[str, Any]:
    """Summary of one number per training seed: mean, SEM, 95% t-interval, one-sample p vs. 0, sign counts.

    Missing (None) and non-finite values are dropped; `n` is the number kept.
    """
    values = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(values)
    if n == 0:
        return {"mean": None, "sem": None, "n": 0}
    mean = sum(values) / n
    sem = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else None
    ci = t_interval(mean, sem, n)
    p = float(stats.ttest_1samp(values, 0).pvalue) if n > 1 and sem else None
    return {"mean": mean, "sem": sem, "n": n, "ci95": list(ci) if ci else None, "p_vs_0": p, "per_seed": values,
            "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values)}


@dataclass
class Series:
    name: str
    colour: str
    points: list[tuple[float, dict[str, Any]]]  # (x, {"mean", "sem", "n"})
    dashed: bool = False
    marker: str = "circle"
    note: str = ""


@dataclass
class Chart:
    title: str
    x_label: str
    y_label: str
    series: list[Series] = field(default_factory=list)
    zero_line: bool = False
    y_range: tuple[float, float] | None = None


def _marker(shape: str, x: float, y: float, colour: str, title: str) -> str:
    r = 4.5
    common = f'fill="{colour}" stroke="var(--surface-1)" stroke-width="1.5"'
    if shape == "square":
        body = f'<rect x="{x - r}" y="{y - r}" width="{2 * r}" height="{2 * r}" rx="1" {common}>'
        end = "</rect>"
    elif shape == "triangle":
        body = f'<polygon points="{x},{y - r - 1} {x - r - 1},{y + r} {x + r + 1},{y + r}" {common}>'
        end = "</polygon>"
    elif shape == "diamond":
        body = f'<polygon points="{x},{y - r - 1} {x + r + 1},{y} {x},{y + r + 1} {x - r - 1},{y}" {common}>'
        end = "</polygon>"
    else:
        body, end = f'<circle cx="{x}" cy="{y}" r="{r}" {common}>', "</circle>"
    return f"{body}<title>{html.escape(title)}</title>{end}"


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    start = math.floor(lo / step) * step
    ticks, value = [], start
    while value <= hi + 1e-12:
        ticks.append(round(value, 10))
        value += step
    return ticks


def render_svg(chart: Chart, width: int = 520, height: int = 320) -> str:
    """Line chart with 95% t-interval error bars, dodged horizontally so the bars do not overlap."""
    left, right, bottom = 58, 16, 44
    # Legend rows (wrapped to the plot width); the plot starts below them.
    legend_rows, row, used = [], [], 0.0
    for s in chart.series:
        entry = 30 + 6.2 * len(s.name)
        if row and used + entry > width - left - right:
            legend_rows.append(row)
            row, used = [], 0.0
        row.append(s)
        used += entry
    legend_rows.append(row)
    top = 40 + 16 * len(legend_rows)
    xs = sorted({x for s in chart.series for x, _ in s.points})
    values = []
    for s in chart.series:
        for _, p in s.points:
            if p.get("mean") is None:
                continue
            values.append(p["mean"])
            interval = t_interval(p["mean"], p.get("sem"), p.get("n", 0))
            if interval:
                values.extend(interval)
    if chart.zero_line:
        values.append(0.0)
    lo, hi = chart.y_range or (min(values), max(values))
    ticks = _nice_ticks(lo, hi)
    lo, hi = min(ticks[0], lo), max(ticks[-1], hi)
    x_lo, x_hi = xs[0], xs[-1] if xs[-1] > xs[0] else xs[0] + 1
    px = lambda x: left + (x - x_lo) / (x_hi - x_lo) * (width - left - right)  # noqa: E731
    py = lambda y: top + (hi - y) / (hi - lo) * (height - top - bottom)  # noqa: E731
    dodge = 5.0
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'role="img" aria-label="{html.escape(chart.title)}">', SVG_STYLE,
           f'<rect width="{width}" height="{height}" fill="var(--surface-1)"/>',
           f'<text x="{left}" y="16" font-weight="600" fill="var(--text-primary)">{html.escape(chart.title)}</text>']
    # Legend in one row under the title (identity never by colour alone: marker shapes differ too).
    for r, entries in enumerate(legend_rows):
        lx, ly = left, 32 + 16 * r
        for s in entries:
            dash = ' stroke-dasharray="5 4"' if s.dashed else ""
            out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{s.colour}" stroke-width="2"{dash}/>')
            if not s.dashed:
                out.append(_marker(s.marker, lx + 9, ly, s.colour, s.name))
            out.append(f'<text x="{lx + 22}" y="{ly + 4}" font-size="11" fill="var(--text-secondary)">'
                       f'{html.escape(s.name)}</text>')
            lx += 30 + 6.2 * len(s.name)
    for t in ticks:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(t)}" y2="{py(t)}" stroke="var(--grid)"/>')
        out.append(f'<text x="{left - 6}" y="{py(t) + 4}" text-anchor="end" font-size="11" '
                   f'fill="var(--text-secondary)">{t:g}</text>')
    if chart.zero_line:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(0)}" y2="{py(0)}" stroke="var(--text-secondary)"/>')
    for x in xs:
        out.append(f'<text x="{px(x)}" y="{height - bottom + 16}" text-anchor="middle" font-size="11" '
                   f'fill="var(--text-secondary)">{x:g}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 8}" text-anchor="middle" '
               f'fill="var(--text-secondary)">{html.escape(chart.x_label)}</text>')
    out.append(f'<text x="14" y="{(top + height - bottom) / 2}" text-anchor="middle" fill="var(--text-secondary)" '
               f'transform="rotate(-90 14 {(top + height - bottom) / 2})">{html.escape(chart.y_label)}</text>')
    for i, s in enumerate(chart.series):
        offset = (i - (len(chart.series) - 1) / 2) * dodge
        pts = [(px(x) + offset, py(p["mean"]), x, p) for x, p in s.points if p.get("mean") is not None]
        dash = ' stroke-dasharray="5 4"' if s.dashed else ""
        out.append(f'<polyline fill="none" stroke="{s.colour}" stroke-width="2"{dash} '
                   f'points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _, _ in pts)}"/>')
        for a, b, x, p in pts:
            interval = t_interval(p["mean"], p.get("sem"), p.get("n", 0))
            label = f"{s.name}, {chart.x_label} {x:g}: {p['mean']:.4f}"
            if interval:
                label += f" [95% CI {interval[0]:.4f}, {interval[1]:.4f}], n={p['n']} seeds"
                out.append(f'<line x1="{a}" x2="{a}" y1="{py(interval[0])}" y2="{py(interval[1])}" '
                           f'stroke="{s.colour}" stroke-width="1.5"/>')
            if not s.dashed:
                out.append(_marker(s.marker, a, b, s.colour, label))
            else:
                out.append(f'<circle cx="{a}" cy="{b}" r="8" fill="transparent"><title>{html.escape(label)}</title></circle>')
    out.append("</svg>")
    return "\n".join(out)


def chart_table(chart: Chart) -> str:
    """The same numbers as an HTML table (the accessible view; also the relief for low-contrast hues)."""
    xs = sorted({x for s in chart.series for x, _ in s.points})
    rows = []
    for s in chart.series:
        cells = []
        for x in xs:
            p = dict(s.points).get(x)
            if p is None or p.get("mean") is None:
                cells.append("n/a")
                continue
            interval = t_interval(p["mean"], p.get("sem"), p.get("n", 0))
            cells.append(f"{p['mean']:.4f}" + (f" [{interval[0]:.4f}, {interval[1]:.4f}]" if interval else ""))
        rows.append(f"<tr><td>{html.escape(s.name)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th>{html.escape(chart.x_label)} {x:g}</th>" for x in xs)
    return f"<table><tr><th>series</th>{head}</tr>{''.join(rows)}</table>"


# ---- chart definitions --------------------------------------------------------------
def _cell_series(out: dict[str, Any], key: str, cell: str = DEPLOYABLE) -> list[Series]:
    series = []
    for condition in CONDITIONS:
        stats_by_h = out["cells"].get(condition, {}).get(cell, {})
        points = [(float(h), stats_by_h[h][key]) for h in sorted(stats_by_h, key=int) if key in stats_by_h[h]]
        if points:
            series.append(Series(condition, COLOURS[condition], points, marker=MARKERS[condition]))
    return series


def build_charts(results: dict[str, Any]) -> dict[str, list[tuple[str, Chart]]]:
    """Observation mode -> [(file stem, chart)]."""
    charts: dict[str, list[tuple[str, Chart]]] = {}
    for observation, out in results.items():
        items: list[tuple[str, Chart]] = []
        pred = Chart(f"{observation}: feature prediction error (test split)", "prediction horizon k",
                     "MSE (standardized features)")
        for condition in CONDITIONS:
            p = out["prediction"].get(condition)
            if p and p.get("model_mse") and p.get("horizons"):
                pred.series.append(Series(condition, COLOURS[condition], list(zip(map(float, p["horizons"]),
                                                                                   p["model_mse"])),
                                          marker=MARKERS[condition]))
        first = next((out["prediction"][c] for c in CONDITIONS if out["prediction"].get(c)
                      and out["prediction"][c].get("horizons")), None)
        if first and isinstance(first["copy_mse"][0], dict):
            pred.series.append(Series("copy baseline", "var(--baseline)",
                                      list(zip(map(float, first["horizons"]), first["copy_mse"])), dashed=True))
        items.append(("prediction_error", pred))
        for key, title, label, y_range in (
                ("mean_exploitation_gap", "exploitation gap J_model(c*) − J_sim_latent(c*)", "mean per step", None),
                ("success", "success rate", "fraction of episodes", (0.0, 1.0)),
                ("mean_top_agreement", "action-ranking agreement (executed action is Q*-optimal)",
                 "fraction of steps", (0.0, 1.0)),
                ("mean_regret", "per-step regret V*(s) − Q*(s, a)", "mean per step", None)):
            chart = Chart(f"{observation}: {title}", "planning horizon H", label, _cell_series(out, key),
                          y_range=y_range)
            if key == "success":
                perfect = _cell_series(out, key, "perfect_dynamics/learned_value")
                if perfect:
                    chart.series.append(Series("perfect dynamics, same value (privileged)", "var(--baseline)",
                                               perfect[0].points, dashed=True))
            items.append((key.removeprefix("mean_"), chart))
        for key, label in (("success", "success"), ("mean_regret", "regret"),
                           ("mean_exploitation_gap", "exploitation gap"), ("mean_top_agreement", "agreement")):
            chart = Chart(f"{observation}: history − current, {label} (paired by seed)", "planning horizon H",
                          f"difference in {label}", zero_line=True)
            for i, k in enumerate(("K1", "K4")):
                by_h = out["history_minus_current"].get(k, {})
                points = [(float(h), by_h[h][key]) for h in sorted(by_h, key=int) if key in by_h[h]]
                if points:
                    chart.series.append(Series(f"{k}: history_{k} − current_{k}", f"var(--series-{i + 1})", points,
                                               marker=("circle", "square")[i]))
            items.append((f"history_minus_current_{key.removeprefix('mean_')}", chart))
        charts[observation] = items
    return charts


def report_html(charts: dict[str, list[tuple[str, Chart]]], svgs: dict[str, str]) -> str:
    sections = []
    for observation, items in charts.items():
        blocks = "".join(f"<figure>{svgs[f'{observation}_{stem}']}<details><summary>table</summary>"
                         f"{chart_table(chart)}</details></figure>" for stem, chart in items)
        sections.append(f"<h2>{html.escape(observation)}</h2><div class='grid'>{blocks}</div>")
    return ("<!doctype html><html><head><meta charset='utf-8'><title>Core suite figures</title><style>"
            "body{margin:0;font:13px system-ui,sans-serif;background:#fff;color:#191919;padding:16px 20px}"
            "@media (prefers-color-scheme:dark){body{background:#191919;color:#efefef}}"
            ".grid{display:flex;flex-wrap:wrap;gap:18px} figure{margin:0} table{border-collapse:collapse;"
            "font-variant-numeric:tabular-nums;font-size:12px} td,th{padding:2px 8px;border-bottom:1px solid #8884}"
            "</style></head><body><h1>Core suite figures</h1><p>Points are means over training seeds (each seed = "
            "its mean over the paired evaluation episodes). Bars are 95% Student-t intervals over seeds. Hover a "
            "point for values; each chart has a table.</p>" + "".join(sections) + "</body></html>")
