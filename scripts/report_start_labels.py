"""Report the start-state label experiment (docs/value_startlabels_spec.md) against step 1 at equal counts.

Usage (from the repository root, after scripts.eval_start_labels, the closed-loop runs, and the step-1 report):
    python -m scripts.report_start_labels
Writes <value_startlabels.output_root>/{summary.json, tables.md, figures/*.svg}.
Seeds are the replications. Coverage vs. quantity: s_k - m_k at the same number of added labels, within seed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scripts.collect_start_labels import base_labelled_poses
from scripts.collect_value_labels import num_labels
from scripts.report_value_labels import CLOSED, HORIZONS, METRICS, SETS, fmt, pick
from scripts.report_value_ranking import closed_loop
from scripts.train_value_labels import label_prefix
from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import layout_key, make_minigrid_sim
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require


def coverage_by_budget(config: dict, multipliers) -> dict[str, dict[str, float]]:
    """Share of eligible poses of the labelled training layouts that carry a label, per budget and arm.

    Computed by replay (privileged; evaluation only): base expert labels plus the first m x base-count
    added labels of each arm (step-1 expert episodes; distinct start states from the audit file).
    """
    discount = float(require(config, "task.discount"))
    sim = make_minigrid_sim(config)
    root = Path(require(config, "data.root"))
    base = load_trajectories(root / require(config, "value_labels.base_dataset_id") / "train.npz")[0]
    graphs: dict = {}
    base_poses = base_labelled_poses(sim, base, graphs, discount)
    base_count = sum(num_labels(t) for t in base)
    eligible = sum(int((np.isfinite(g.steps_to_goal) & ~g.is_terminal_pose).sum()) for g in graphs.values())
    episodes = load_trajectories(root / require(config, "value_labels.dataset_id") / "train.npz")[0]
    audit = np.load(root / require(config, "value_startlabels.dataset_id") / "train_audit.npz")
    start_keys = []
    for seed in audit["env_seed"].tolist():
        sim.reset(int(seed))
        start_keys.append(layout_key(sim))
    start_poses = [(k, graphs[k].index[tuple(p)]) for k, p in zip(start_keys, audit["pose"].tolist())]
    per_layout_total = {k: int((np.isfinite(g.steps_to_goal) & ~g.is_terminal_pose).sum()) for k, g in graphs.items()}

    def distribution(poses: set) -> dict:
        """Coverage across layouts (each layout is one value; quantiles over the labelled training layouts)."""
        counts = {k: 0 for k in per_layout_total}
        for k, _ in poses:
            counts[k] += 1
        frac = np.array([counts[k] / per_layout_total[k] for k in sorted(per_layout_total)])
        return {"overall": len(poses) / eligible, "layouts": len(frac),
                **{f"p{q}": float(np.percentile(frac, q)) for q in (0, 10, 25, 50, 75, 90, 100)},
                "share_layouts_below_25pct": float(np.mean(frac < 0.25)),
                "share_layouts_above_75pct": float(np.mean(frac > 0.75))}

    out = {}
    for m in multipliers:
        n = int(m) * base_count
        step1 = base_poses | base_labelled_poses(sim, label_prefix(episodes, n), graphs, discount)
        out[str(m)] = {"labels": base_count + n, "expert_episodes": distribution(step1),
                       "start_states": distribution(base_poses | set(start_poses[:n]))}
    return out


def summarize(config: dict) -> dict:
    sl, vl = require(config, "value_startlabels"), require(config, "value_labels")
    root, step1 = Path(sl["output_root"]), Path(vl["output_root"])
    rank_root = Path(require(config, "value_ranking.output_root"))
    rc_root = Path(require(config, "value_rootcause.output_root"))
    runs = sorted(p.name for p in root.glob("topdown_seed*") if (p / "fixed_state" / "results.json").exists())
    if not runs:
        raise FileNotFoundError(f"no fixed-state results under {root}")
    fs = {r: json.loads((root / r / "fixed_state" / "results.json").read_text())["heads"] for r in runs}
    f1 = {r: json.loads((step1 / r / "fixed_state" / "results.json").read_text())["heads"] for r in runs}
    rc = {r: json.loads((rc_root / r / "results.json").read_text())["cells"] for r in runs}
    mults = sl["multipliers"]
    if mults != vl["multipliers"]:
        raise ValueError("budgets are not matched to step 1")
    out = {"runs": runs, "fixed": {}, "start_minus_A_prime": {}, "start_minus_expert_episodes": {}}
    for m in mults:
        for name, src in ((f"s{m}", fs), (f"m{m}", f1)):
            out["fixed"][name] = {s: {k: across_seeds([pick(src[r][name][s], p) for r in runs]) for k, p in METRICS.items()}
                                  for s in SETS}
        out["start_minus_A_prime"][f"s{m}"] = {s: {k: across_seeds(
            [pick(fs[r][f"s{m}"][s], p) - pick(fs[r]["s0"][s], p) for r in runs]) for k, p in METRICS.items()} for s in SETS}
        out["start_minus_expert_episodes"][str(m)] = {s: {k: across_seeds(
            [pick(fs[r][f"s{m}"][s], p) - pick(f1[r][f"m{m}"][s], p) for r in runs]) for k, p in METRICS.items()}
            for s in SETS}
    out["fixed"]["constant"] = {s: {k: across_seeds([pick(fs[r]["constant"][s], p) for r in runs])
                                    for k, p in METRICS.items()} for s in SETS}
    out["fixed"]["rootcause:AE_DENSE"] = {s: {k: across_seeds([pick(rc[r]["AE_DENSE"][s], p) for r in runs])
                                              for k, p in METRICS.items()} for s in SETS}
    out["coverage"] = coverage_by_budget(config, mults)
    top = f"s{sl['closed_loop_multiplier']}"
    cl = {r: {"A_prime": closed_loop(rank_root / r / "closed_loop" / "w0"), top: closed_loop(root / r / "closed_loop" / top)}
          for r in runs if (root / r / "closed_loop" / top / "H8_episodes.json").exists()}
    out["closed_loop"] = {"runs": sorted(cl), "heads": {h: {H: {k: across_seeds([cl[r][h][H][k] for r in cl]) for k in CLOSED}
                                                             for H in HORIZONS} for h in ("A_prime", top)},
                          "difference": {H: {k: across_seeds([cl[r][top][H][k] - cl[r]["A_prime"][H][k] for r in cl])
                                             for k in CLOSED} for H in HORIZONS}} if cl else None
    d, c = out["start_minus_A_prime"][f"s{max(mults)}"], out["start_minus_expert_episodes"]

    def excludes_zero(x):
        return bool(x.get("ci95") and x["ci95"][0] > 0)

    out["criterion"] = {"primary_test_all": excludes_zero(d["test_all"]["greedy_optimal"]),
                        "primary_visited_H1": excludes_zero(d["visited_H1"]["greedy_optimal"]),
                        **{f"coverage_over_quantity_k{m}": excludes_zero(c[str(m)]["test_all"]["greedy_optimal"])
                           for m in mults if m}}
    out["criterion"]["primary_met"] = out["criterion"]["primary_test_all"] and out["criterion"]["primary_visited_H1"]
    return out


def tables(s: dict, mults) -> str:
    lines = [f"# Start-state labels: tables ({len(s['runs'])} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
             f"Pre-registered criteria: {s['criterion']}", "",
             "## Equal added labels: distinct start states (s) vs expert episodes (m), TestAll", "",
             "| added (× base) | coverage m | coverage s | greedy m | greedy s | s − m (within seed) | sibling s − m |",
             "|---|---|---|---|---|---|---|"]
    for m in mults:
        f, c = s["fixed"], s["start_minus_expert_episodes"][str(m)]["test_all"]
        lines.append(f"| {m} | {s['coverage'][str(m)]['expert_episodes']['overall']:.1%} | {s['coverage'][str(m)]['start_states']['overall']:.1%} "
                     f"| {fmt(f[f'm{m}']['test_all']['greedy_optimal'])} | {fmt(f[f's{m}']['test_all']['greedy_optimal'])} "
                     f"| {fmt(c['greedy_optimal'])} | {fmt(c['sibling_d1'])} |")
    lines += ["", "## Coverage across layouts (fraction of each layout's eligible poses labelled; 219 training layouts)", "",
              "| added (× base) | arm | overall | min | p10 | median | p90 | max | layouts < 25% | layouts > 75% |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for m in mults:
        for arm in ("expert_episodes", "start_states"):
            d = s["coverage"][str(m)][arm]
            lines.append(f"| {m} | {arm} | {d['overall']:.1%} | {d['p0']:.1%} | {d['p10']:.1%} | {d['p50']:.1%} | {d['p90']:.1%} "
                         f"| {d['p100']:.1%} | {d['share_layouts_below_25pct']:.1%} | {d['share_layouts_above_75pct']:.1%} |")
    lines += ["", "## Per seed, TestAll greedy optimality (held-out layouts) and train layouts (in-sample)", "",
              "| head | held-out per seed | in-sample per seed |", "|---|---|---|"]
    for h in [f"{a}{m}" for m in mults for a in ("m", "s")]:
        ho = s["fixed"][h]["test_all"]["greedy_optimal"]["per_seed"]
        ins = s["fixed"][h]["train_all"]["greedy_optimal"]["per_seed"]
        lines.append(f"| {h} | {', '.join(f'{v:.3f}' for v in ho)} | {', '.join(f'{v:.3f}' for v in ins)} |")
    lines.append("")
    for st in SETS:
        lines += [f"## {st}", "", "| head | greedy optimal | Δ vs A′ (s0) | sibling \\|Δd\\| = 1 | RMSE | calib. slope |",
                  "|---|---|---|---|---|---|"]
        for h, by in s["fixed"].items():
            m = by[st]
            diff = fmt(s["start_minus_A_prime"][h][st]["greedy_optimal"]) if h in s["start_minus_A_prime"] and h != "s0" else "–"
            lines.append(f"| {h} | {fmt(m['greedy_optimal'])} | {diff} | {fmt(m['sibling_d1'])} | {fmt(m['rmse'], 4)} "
                         f"| {fmt(m['calibration_slope'])} |")
        lines.append("")
    cl = s["closed_loop"]
    if cl:
        lines += [f"## Closed loop (learned dynamics; seeds {', '.join(cl['runs'])})", "",
                  "| H | head | success | per-step regret | executed action optimal | oscillation |", "|---|---|---|---|---|---|"]
        for H in HORIZONS:
            for h, by in cl["heads"].items():
                m = by[H]
                lines.append(f"| {H} | {h} | {fmt(m['success'])} | {fmt(m['regret'], 4)} | {fmt(m['optimal'])} | {fmt(m['oscillation'])} |")
            m = cl["difference"][H]
            lines.append(f"| {H} | **difference** | {fmt(m['success'])} | {fmt(m['regret'], 4)} | {fmt(m['optimal'])} "
                         f"| {fmt(m['oscillation'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def charts(s: dict, mults) -> dict[str, Chart]:
    c = Chart("Greedy optimality vs. pose coverage (TestAll)", "share of training-layout poses labelled",
              "one-step greedy optimality", y_range=(0.4, 1.0))
    for i, (prefix, key, label) in enumerate((("m", "expert_episodes", "expert episodes (step 1)"),
                                              ("s", "start_states", "distinct start states"))):
        c.series.append(Series(label, f"var(--series-{i + 1})",
                               [(s["coverage"][str(m)][key]["overall"], s["fixed"][f"{prefix}{m}"]["test_all"]["greedy_optimal"])
                                for m in mults], marker=("circle", "square")[i]))
    dense = s["fixed"]["rootcause:AE_DENSE"]["test_all"]["greedy_optimal"]
    c.series.append(Series("AE × DENSE (100%, privileged V*)", "var(--series-3)", [(1.0, dense)], marker="diamond"))
    n = Chart("Greedy optimality vs. number of labelled states (TestAll)", "labelled training states",
              "one-step greedy optimality", y_range=(0.4, 1.0))
    for i, (prefix, label) in enumerate((("m", "expert episodes (step 1)"), ("s", "distinct start states"))):
        n.series.append(Series(label, f"var(--series-{i + 1})",
                               [(float(s["coverage"][str(m)]["labels"]), s["fixed"][f"{prefix}{m}"]["test_all"]["greedy_optimal"])
                                for m in mults], marker=("circle", "square")[i]))
    n.series.append(Series("AE × DENSE (29,992 states)", "var(--series-3)", [(29992.0, dense)], marker="diamond"))
    return {"greedy_vs_coverage": c, "greedy_vs_label_count": n}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    mults = require(config, "value_startlabels.multipliers")
    s = summarize(config)
    root = Path(require(config, "value_startlabels.output_root"))
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s, mults))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s, mults).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps(s["criterion"], indent=2))


if __name__ == "__main__":
    main()
