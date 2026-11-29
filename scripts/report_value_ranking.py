"""Report the local value-ranking experiment: per-seed tables, paired B - A' differences, figures.

Usage (from the repository root, after scripts.eval_value_ranking and the closed-loop
scripts.run_value_diagnostics runs for every seed):
    python -m scripts.report_value_ranking [--root outputs/value_ranking] [--weight 0.003]
Writes <root>/results.json, <root>/tables.md and <root>/figures/.
Seeds are the replications: each seed contributes one number per metric and head, and the
B - A' difference is taken within the seed before aggregation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from world_model.evaluation.figures import Chart, Series, chart_table, render_svg, t_interval

HEADS = ("A_prime", "B", "original")
HORIZONS = ("1", "4", "8")


def closed_loop(directory: Path) -> dict:
    out = {}
    for h in HORIZONS:
        eps = json.loads((directory / f"H{h}_episodes.json").read_text())
        data = np.load(directory / f"H{h}.npz")
        keys = np.stack([data["env_seed"], data["pose_index"]], 1)
        _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        visits = counts[inverse.ravel()]
        success = [e for e in eps if e["success"]]
        out[h] = {"success": float(np.mean([e["success"] for e in eps])),
                  "return": float(np.mean([e["return"] for e in eps])),
                  "length": float(np.mean([e["length"] for e in eps])),
                  "length_successful": float(np.mean([e["length"] for e in success])) if success else None,
                  "regret": float(np.mean(data["logged_regret"])),
                  "optimal": float(np.mean(data["logged_top_agreement"])),
                  "exploitation_gap": float(np.mean(data["logged_exploitation_gap"])),
                  "oscillation": float(np.mean(visits >= 5))}
    return out


def seed_metrics(root: Path, run: str, diag_root: Path, weight: float) -> dict:
    fixed = json.loads((root / run / "fixed_state" / "summary.json").read_text())["sets"]
    loops = {"A_prime": closed_loop(root / run / "closed_loop" / "w0"),
             "B": closed_loop(root / run / "closed_loop" / f"w{weight:g}"),
             "original": closed_loop(diag_root / run)}
    m: dict = {h: {} for h in HEADS}
    for h in HEADS:
        for split in ("val", "test"):
            s = fixed[f"expert_{split}"][h]
            m[h][f"value/{split}/rmse"] = s["value"]["rmse"]
            m[h][f"value/{split}/mae"] = s["value"]["mae"]
            m[h][f"value/{split}/bias"] = s["value"]["bias"]
            m[h][f"value/{split}/calibration_slope"] = s["value"]["calibration_slope"]
            m[h][f"consecutive/{split}"] = s["consecutive"]
            for b in ("d1", "d2", "d3plus", "overall"):
                m[h][f"sibling/expert_{split}/{b}"] = s["sibling"][b]
        for H in HORIZONS:
            s = fixed[f"visited_H{H}"][h]
            for b in ("d1", "overall"):
                m[h][f"sibling/visited_H{H}/{b}"] = s["sibling"][b]
            m[h][f"value/visited_H{H}/mae"] = s["value"]["mae"]
            for k in ("optimal", "regret", "seq_top1", "exploitation_gap"):
                m[h][f"decision_fixed/H{H}/{k}"] = s[k]
            for k, v in loops[h][H].items():
                m[h][f"closed_loop/H{H}/{k}"] = v
    m["checks"] = {f"visited_H{H}_logged_action_match": fixed[f"visited_H{H}"]["original_reproduces_logged_actions"]
                   for H in HORIZONS}
    return m


def across(values) -> dict:
    values = [v for v in values if v is not None and np.isfinite(v)]
    n = len(values)
    if n == 0:
        return {"mean": None, "sem": None, "n": 0}
    sem = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else None
    ci = t_interval(float(np.mean(values)), sem, n)
    p = float(stats.ttest_1samp(values, 0).pvalue) if n > 1 and np.std(values) > 0 else None
    return {"mean": float(np.mean(values)), "sem": sem, "n": n, "ci95": list(ci) if ci else None, "p_vs_0": p,
            "per_seed": values, "positive": int(sum(v > 0 for v in values)), "negative": int(sum(v < 0 for v in values))}


def aggregate(per_seed: dict) -> dict:
    keys = list(next(iter(per_seed.values()))["A_prime"])
    out = {"heads": {h: {k: across([s[h][k] for s in per_seed.values()]) for k in keys} for h in HEADS},
           "B_minus_A_prime": {k: across([s["B"][k] - s["A_prime"][k] for s in per_seed.values()
                                          if s["B"][k] is not None and s["A_prime"][k] is not None]) for k in keys}}
    d1 = out["B_minus_A_prime"]
    crit = {"visited_sibling_d1_all_H": all(d1[f"sibling/visited_H{H}/d1"]["ci95"] and
                                            d1[f"sibling/visited_H{H}/d1"]["ci95"][0] > 0 for H in HORIZONS),
            "H1_first_action_fixed_states": bool(d1["decision_fixed/H1/optimal"]["ci95"]
                                                 and d1["decision_fixed/H1/optimal"]["ci95"][0] > 0),
            "H1_first_action_closed_loop": bool(d1["closed_loop/H1/optimal"]["ci95"]
                                                and d1["closed_loop/H1/optimal"]["ci95"][0] > 0)}
    crit["success_criterion_met"] = crit["visited_sibling_d1_all_H"] and crit["H1_first_action_fixed_states"]
    out["criterion"] = crit
    return out


SECTIONS = [
    ("1. Value prediction (secondary)", [k for k in ("value/test/rmse", "value/test/mae", "value/test/bias",
                                                     "value/test/calibration_slope", "value/val/rmse",
                                                     "value/visited_H1/mae", "value/visited_H8/mae")]),
    ("2. Consecutive expert-pair ranking (secondary; val was used for lambda selection)",
     ["consecutive/test", "consecutive/val"]),
    ("3. Sibling (action-successor) ranking (PRIMARY)",
     ["sibling/expert_test/d1", "sibling/expert_test/d2", "sibling/expert_test/overall", "sibling/expert_val/d1",
      *[f"sibling/visited_H{H}/d1" for H in HORIZONS], *[f"sibling/visited_H{H}/overall" for H in HORIZONS]]),
    ("4. Decisions at fixed visited states (identical states and candidates for every head)",
     [f"decision_fixed/H{H}/{k}" for H in HORIZONS for k in ("optimal", "regret", "seq_top1", "exploitation_gap")]),
    ("5. Closed-loop performance (same 30 episodes; trajectories differ by head)",
     [f"closed_loop/H{H}/{k}" for H in HORIZONS for k in ("success", "return", "length", "regret", "optimal",
                                                          "exploitation_gap", "oscillation")]),
]


def fmt(x, digits=4):
    return "n/a" if x is None else f"{x:.{digits}f}"


def tables(per_seed: dict, agg: dict) -> str:
    seeds = list(per_seed)
    lines = ["# Local value ranking: per-seed tables (generated)", "",
             "Per metric: A' (weight 0), B (selected weight), and the within-seed difference B − A'. "
             "The last column is the mean [95% Student-t CI] over seeds; the original head is descriptive only.", ""]
    for title, keys in SECTIONS:
        lines += [f"## {title}", "", "| metric | row | " + " | ".join(f"seed {s}" for s in seeds) +
                  " | mean [95% CI] | +/− seeds |", "|---|---|" + "---|" * (len(seeds) + 2)]
        for k in keys:
            for row, getter, agg_entry in (
                    ("A'", lambda s, k=k: per_seed[s]["A_prime"][k], agg["heads"]["A_prime"][k]),
                    ("B", lambda s, k=k: per_seed[s]["B"][k], agg["heads"]["B"][k]),
                    ("**B − A'**", lambda s, k=k: (None if per_seed[s]["B"][k] is None or per_seed[s]["A_prime"][k]
                                                   is None else per_seed[s]["B"][k] - per_seed[s]["A_prime"][k]),
                     agg["B_minus_A_prime"][k]),
                    ("original (ref.)", lambda s, k=k: per_seed[s]["original"][k], agg["heads"]["original"][k])):
                ci = agg_entry.get("ci95")
                summary = (f"{fmt(agg_entry['mean'])} [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else fmt(agg_entry["mean"]))
                signs = f"{agg_entry.get('positive', '')}/{agg_entry.get('negative', '')}" if row.startswith("**") else ""
                lines.append(f"| {k} | {row} | " + " | ".join(fmt(getter(s)) for s in seeds) + f" | {summary} | {signs} |")
        lines.append("")
    lines += ["## Success criterion (docs/value_ranking_spec.md)", "", "```", json.dumps(agg["criterion"], indent=2),
              "```", ""]
    return "\n".join(lines)


def charts(agg: dict) -> list[tuple[str, Chart]]:
    heads = agg["heads"]
    colour = {"A_prime": "var(--series-1)", "B": "var(--series-2)", "original": "var(--baseline)"}
    shape = {"A_prime": "circle", "B": "square", "original": "circle"}
    label = {"A_prime": "A′ (λ = 0)", "B": "B (λ = 0.003)", "original": "original head (reference)"}

    def by_h(key, title, ylab, y_range=None):
        c = Chart(title, "planning horizon H", ylab, y_range=y_range)
        c.series = [Series(label[h], colour[h], [(float(H), heads[h][key.format(H=H)]) for H in HORIZONS],
                           dashed=h == "original", marker=shape[h]) for h in HEADS]
        return c

    out = [("sibling_visited_d1", by_h("sibling/visited_H{H}/d1", "Sibling ranking, |Δd| = 1, fixed visited states",
                                       "pairwise accuracy", (0.4, 0.9))),
           ("decision_fixed_optimal", by_h("decision_fixed/H{H}/optimal",
                                           "Fixed visited states: first action Q*-optimal", "fraction", (0, 1))),
           ("decision_fixed_regret", by_h("decision_fixed/H{H}/regret", "Fixed visited states: regret", "mean")),
           ("closed_loop_success", by_h("closed_loop/H{H}/success", "Closed loop: success", "fraction", (0, 1))),
           ("closed_loop_regret", by_h("closed_loop/H{H}/regret", "Closed loop: per-step regret", "mean")),
           ("closed_loop_gap", by_h("closed_loop/H{H}/exploitation_gap", "Closed loop: exploitation gap", "mean")),
           ("closed_loop_oscillation", by_h("closed_loop/H{H}/oscillation",
                                            "Closed loop: share of visits to states seen ≥5 times", "fraction",
                                            (0, 1)))]
    diff = agg["B_minus_A_prime"]
    c = Chart("Paired difference B − A′ (sibling and first action: fixed states; success: closed loop)",
              "planning horizon H", "B − A′", zero_line=True)
    c.series = [Series(name, col, [(float(H), diff[key.format(H=H)]) for H in HORIZONS], marker=m)
                for name, col, key, m in (("sibling |Δd|=1", "var(--series-1)", "sibling/visited_H{H}/d1", "circle"),
                                          ("first action optimal", "var(--series-2)", "decision_fixed/H{H}/optimal",
                                           "square"),
                                          ("closed-loop success", "var(--series-3)", "closed_loop/H{H}/success",
                                           "triangle"))]
    out.append(("paired_differences", c))
    c = Chart("Sibling ranking on expert test states", "|Δ steps to goal| (3 = ≥3)", "pairwise accuracy",
              y_range=(0.4, 0.9))
    c.series = [Series(label[h], colour[h], [(float(b), heads[h][f"sibling/expert_test/{k}"])
                                            for b, k in ((1, "d1"), (2, "d2"), (3, "d3plus"))],
                       dashed=h == "original", marker=shape[h]) for h in HEADS]
    out.append(("sibling_expert_test", c))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/value_ranking"))
    parser.add_argument("--diag-root", type=Path, default=Path("outputs/value_diagnostics"))
    parser.add_argument("--weight", type=float, default=0.003)
    args = parser.parse_args(argv)
    runs = sorted(p.name for p in args.root.glob("topdown_seed*") if (p / "fixed_state" / "summary.json").exists())
    per_seed = {r.rsplit("seed", 1)[1]: seed_metrics(args.root, r, args.diag_root, args.weight) for r in runs}
    agg = aggregate(per_seed)
    (args.root / "results.json").write_text(json.dumps({"per_seed": per_seed, "aggregate": agg}, indent=1))
    (args.root / "tables.md").write_text(tables(per_seed, agg))
    out = args.root / "figures"
    out.mkdir(exist_ok=True)
    blocks = []
    for stem, chart in charts(agg):
        svg = render_svg(chart)
        (out / f"{stem}.svg").write_text(svg)
        blocks.append(f"<figure>{svg}<details><summary>table</summary>{chart_table(chart)}</details></figure>")
    (out / "index.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Local value ranking</title><style>body{font:13px "
        "system-ui;padding:16px}.grid{display:flex;flex-wrap:wrap;gap:18px}table{border-collapse:collapse;font-size:12px}"
        "td,th{padding:2px 8px;border-bottom:1px solid #8884}</style></head><body><h1>Local value ranking (top-down, "
        "current_K4)</h1><p>Mean over 5 training seeds; bars are 95% Student-t intervals over seeds.</p><div class='grid'>"
        + "".join(blocks) + "</div></body></html>")
    print(json.dumps(agg["criterion"], indent=2))


if __name__ == "__main__":
    main()
