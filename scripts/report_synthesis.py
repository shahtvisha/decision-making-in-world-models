"""Cross-experiment synthesis: prediction quality, value estimation, ranking, regret and closed-loop success.

Analysis of existing outputs only (no new runs; docs/value_multistep_spec.md §9). Top-down S9N2, 5 training seeds,
the same 200 paired held-out episodes and the same 1,000 held-out fixed states throughout. Every quantity is a
per-seed value summarized as mean [95% t-CI over seeds]; a measurement that does not exist for a condition is shown
as missing ("–"), never filled in by a new run.

Usage (from the repository root, after the per-experiment reports):
    python -m scripts.report_synthesis
Writes outputs/synthesis/{summary.json, table.md, figure.svg}.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from scripts.report_dynamics_blocked import fmt
from world_model.evaluation.figures import SVG_STYLE, across_seeds, t_interval

RUNS = [f"topdown_seed{s}" for s in range(5)]
OUT = Path("outputs/synthesis")
HORIZONS = (1, 4, 8)
# condition: (group, dynamics, value head, closed-loop dir template, change relative to A)
CONDITIONS = {
    "A": ("value head", "K4", "A", "outputs/closed_loop_eval/{r}/A", "baseline (true one-step latents)"),
    "B": ("value head", "K4", "B", "outputs/closed_loop_eval/{r}/B", "head on one-step predicted latents"),
    "C": ("value head", "K4", "C", "outputs/closed_loop_eval/{r}/C", "head on a 50/50 mix"),
    "D": ("value head", "K4", "D", "outputs/value_multistep/{r}/closed_loop_D/D", "head on 1-8-step predicted latents"),
    "D-true": ("value head", "K4", "D_true", "outputs/value_multistep/{r}/closed_loop_D_true/D_true", "coverage control (true latents)"),
    "V1": ("dynamics", "V1", "A", "outputs/dynamics_blocked/{r}/closed_loop/v1_oversample/A", "blocked windows oversampled"),
    "V2": ("dynamics", "V2", "A", "outputs/dynamics_blocked/{r}/closed_loop/v2_stepweight/A", "blocked steps up-weighted"),
    "K8": ("dynamics", "K8", "A", "outputs/dynamics_k8/{r}/closed_loop/A", "8-step rollout loss (K4 protocol)"),
    "R-blocked": ("privileged", "K4 + true blocked steps", "A", "outputs/dynamics_blocked/{r}/closed_loop/ref_blocked/A", "oracle: blocked moves"),
    "R-all": ("privileged", "perfect", "A", "outputs/dynamics_blocked/{r}/closed_loop/ref_all/A", "oracle: perfect dynamics"),
}


def success(cond: str, h: int) -> list[float]:
    tmpl = CONDITIONS[cond][3]
    return [float(np.mean([e["success"] for e in json.loads((Path(tmpl.format(r=r)) / f"H{h}_episodes.json").read_text())]))
            for r in RUNS]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def collect() -> dict:
    rows = {}
    attr = {r: load(f"outputs/rollout_attribution/{r}/results.json") for r in RUNS}
    k8 = {r: load(f"outputs/dynamics_k8/{r}/rollout_attribution/results.json") for r in RUNS}
    fixed = {r: load(f"outputs/value_multistep/{r}/fixed_states.json") for r in RUNS}
    for cond, (group, dyn, head, _, change) in CONDITIONS.items():
        m = {"group": group, "dynamics": dyn, "head": head, "change": change}
        for h in HORIZONS:
            m[f"success_H{h}"] = across_seeds(success(cond, h))
        if dyn == "K4":       # prediction quality of the frozen K4 dynamics (held-out, decoded pose accuracy)
            m["pose_step1"] = across_seeds([attr[r]["partA"]["model"]["combined"]["pose_correct"][0] for r in RUNS])
            m["pose_step8"] = across_seeds([attr[r]["partA"]["model"]["combined"]["pose_correct"][7] for r in RUNS])
            for d in (1, 8):
                cell = [fixed[r]["depths"][str(d)][head]["model"] for r in RUNS]
                m[f"rmse_depth{d}"] = across_seeds([c["value"]["rmse"] for c in cell])
                m[f"ranking_depth{d}"] = across_seeds([c["ranking"]["d1"] for c in cell])
                m[f"optimal_H{d}"] = across_seeds([c["optimal"] for c in cell])
                m[f"regret_H{d}"] = across_seeds([c["regret"] for c in cell])
        elif dyn == "K8":
            m["pose_step1"] = across_seeds([k8[r]["partA"]["model"]["combined"]["pose_correct"][0] for r in RUNS])
            m["pose_step8"] = across_seeds([k8[r]["partA"]["model"]["combined"]["pose_correct"][7] for r in RUNS])
            for d in (1, 8):
                m[f"optimal_H{d}"] = across_seeds([k8[r]["partB"][str(d)]["heldout_states"]["model"]["optimal"] for r in RUNS])
                m[f"regret_H{d}"] = across_seeds([k8[r]["partB"][str(d)]["heldout_states"]["model"]["regret"] for r in RUNS])
        elif group == "privileged":  # head A with corrected rollouts on the same held-out states (rollout attribution)
            variant = "fix_all" if cond == "R-all" else "fix_blocked"
            if cond == "R-all":
                m["pose_step1"] = m["pose_step8"] = {"mean": 1.0, "n": 0, "note": "true latents by construction"}
            for d in (1, 8):
                m[f"optimal_H{d}"] = across_seeds([attr[r]["partB"][str(d)]["heldout_states"][variant]["optimal"] for r in RUNS])
                m[f"regret_H{d}"] = across_seeds([attr[r]["partB"][str(d)]["heldout_states"][variant]["regret"] for r in RUNS])
        rows[cond] = m
    return rows


def table(rows: dict) -> str:
    cols = [("pose_step1", "pose acc. step 1"), ("pose_step8", "pose acc. step 8"), ("rmse_depth8", "V̂ RMSE, depth 8"),
            ("ranking_depth1", "sibling rank, depth 1"), ("ranking_depth8", "sibling rank, depth 8"),
            ("optimal_H1", "optimal H=1"), ("optimal_H8", "optimal H=8"), ("regret_H8", "regret H=8"),
            ("success_H1", "success H=1"), ("success_H4", "success H=4"), ("success_H8", "success H=8")]
    L = ["# Cross-experiment synthesis (top-down S9N2, 5 seeds; mean [95% t-CI over seeds])", "",
         "Prediction quality: decoded pose accuracy of autoregressive rollouts on 1,000 held-out states. Value estimation and "
         "ranking: value head on the predicted end state (model rollouts), same states. Decisions: first-action Q*-optimality "
         "and regret of the deployed objective at fixed held-out states. Success: closed loop, 200 paired held-out episodes. "
         "'–' = not measured for that condition. Privileged rows use simulator ground truth and are not achievable.", "",
         "| condition | group | change | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for cond, m in rows.items():
        cells = []
        for k, _ in cols:
            x = m.get(k)
            cells.append("–" if not x or x.get("mean") is None else (f"{x['mean']:.2f}*" if x.get("note") else
                                                                       fmt(x, 4 if k.startswith(("rmse", "regret")) else 3).split(" (")[0]))
        L.append(f"| {cond} | {m['group']} | {m['change']} | " + " | ".join(cells) + " |")
    L += ["", "\\* by construction (true latents)."]
    return "\n".join(L) + "\n"


def scatter_panel(rows: dict, xkey: str, ykey: str, title: str, xlabel: str, ylabel: str, x0: float, width: int, height: int,
                  xr: tuple[float, float], yr: tuple[float, float]) -> list[str]:
    """One labelled scatter panel (mean, 95% seed CI on y) as SVG elements, offset horizontally by x0."""
    left, right, top, bottom = 52, 14, 34, 42
    pw, ph = width - left - right, height - top - bottom
    sx = lambda v: x0 + left + (v - xr[0]) / (xr[1] - xr[0]) * pw  # noqa: E731
    sy = lambda v: top + (1 - (v - yr[0]) / (yr[1] - yr[0])) * ph  # noqa: E731
    colour = {"value head": "var(--series-1)", "dynamics": "var(--series-2)", "privileged": "var(--baseline)"}
    out = [f'<text x="{x0 + left}" y="16" fill="var(--text-primary)" font-weight="600">{html.escape(title)}</text>']
    for i in range(5):
        gy, gx = yr[0] + i * (yr[1] - yr[0]) / 4, xr[0] + i * (xr[1] - xr[0]) / 4
        out.append(f'<line x1="{x0 + left}" x2="{x0 + left + pw}" y1="{sy(gy):.1f}" y2="{sy(gy):.1f}" stroke="var(--grid)"/>')
        out.append(f'<text x="{x0 + left - 6}" y="{sy(gy) + 4:.1f}" text-anchor="end" fill="var(--text-secondary)">{gy:.2f}</text>')
        out.append(f'<text x="{sx(gx):.1f}" y="{top + ph + 16}" text-anchor="middle" fill="var(--text-secondary)">{gx:.2f}</text>')
    out.append(f'<text x="{x0 + left + pw / 2}" y="{height - 6}" text-anchor="middle" fill="var(--text-secondary)">{html.escape(xlabel)}</text>')
    out.append(f'<text transform="translate({x0 + 14},{top + ph / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-secondary)">'
               f'{html.escape(ylabel)}</text>')
    pts = [(c, m) for c, m in rows.items() if m.get(xkey) and m.get(ykey) and m[xkey].get("mean") is not None]
    labels = []
    for c, m in pts:
        x, y = m[xkey]["mean"], m[ykey]["mean"]
        ci = t_interval(y, m[ykey].get("sem"), m[ykey].get("n", 0))
        col = colour[m["group"]]
        if ci:
            out.append(f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{sy(ci[0]):.1f}" y2="{sy(ci[1]):.1f}" stroke="{col}" stroke-width="2" opacity="0.5"/>')
        fill = "var(--surface-1)" if m["group"] == "privileged" else col
        out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5" fill="{fill}" stroke="{col}" stroke-width="2">'
                   f'<title>{html.escape(c)}: x {x:.3f}, y {y:.3f}</title></circle>')
        right_edge = sx(x) > x0 + left + pw - 70  # near the right edge: label to the left of the point
        labels.append([sy(y) + 4, sx(x) - 8 if right_edge else sx(x) + 8, c, "end" if right_edge else "start"])
    labels.sort()
    for i in range(1, len(labels)):  # de-collide labels that share a column
        for j in range(i):
            if abs(labels[i][1] - labels[j][1]) < 60 and labels[i][0] - labels[j][0] < 12:
                labels[i][0] = labels[j][0] + 12
    for ly, lx, c, anchor in labels:
        out.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="var(--text-primary)">{html.escape(c)}</text>')
    return out


def figure(rows: dict) -> str:
    w, h = 470, 360
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * w}" height="{h + 30}" viewBox="0 0 {2 * w} {h + 30}" role="img" '
             'aria-label="Prediction quality and decision quality versus closed-loop success at H = 8">', SVG_STYLE,
             f'<rect width="{2 * w}" height="{h + 30}" fill="var(--surface-1)"/>']
    parts += scatter_panel(rows, "pose_step8", "success_H8", "(a) Prediction quality vs success, H = 8",
                           "decoded pose accuracy at rollout step 8", "closed-loop success, H = 8", 0, w, h, (0.0, 1.0), (0.0, 1.0))
    parts += scatter_panel(rows, "optimal_H8", "success_H8", "(b) Decision quality vs success, H = 8",
                           "fixed-state first-action optimality, H = 8", "closed-loop success, H = 8", w, w, h, (0.2, 1.0), (0.0, 1.0))
    legend = [("value heads (K4 dynamics)", "var(--series-1)", False), ("dynamics changes (head A)", "var(--series-2)", False),
              ("privileged references", "var(--baseline)", True)]
    x = 52
    for name, col, hollow in legend:
        parts.append(f'<circle cx="{x}" cy="{h + 16}" r="5" fill="{"var(--surface-1)" if hollow else col}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<text x="{x + 10}" y="{h + 20}" fill="var(--text-secondary)">{name}</text>')
        x += 40 + 6.5 * len(name)
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    rows = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2))
    (OUT / "table.md").write_text(table(rows))
    (OUT / "figure.svg").write_text(figure(rows))
    print(table(rows))


if __name__ == "__main__":
    main()
