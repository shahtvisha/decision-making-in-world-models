"""Report the added-label experiment (docs/value_labels_spec.md) across training seeds.

Usage (from the repository root, after scripts.eval_value_labels and the closed-loop runs for every seed):
    python -m scripts.report_value_labels
Writes <value_labels.output_root>/{summary.json, tables.md, figures/*.svg}.
Seeds are the replications; differences (m - m0, closed loop +4x - A') are taken within each seed.
The recovery fraction uses the same seed's root-cause cells: (m_max - m0) / (AE x DENSE - AE x EXP).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from scripts.report_value_ranking import closed_loop
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

SETS = ("test_all", "test_expert", "visited_H1", "visited_H4", "visited_H8", "train_all")
METRICS = {"greedy_optimal": ("greedy_optimal",), "sibling_d1": ("sibling", "d1"), "rmse": ("value", "rmse"),
           "calibration_slope": ("value", "calibration_slope")}
CLOSED = ("success", "regret", "optimal", "oscillation")
HORIZONS = ("1", "4", "8")


def pick(node, path):
    for k in path:
        node = node[k]
    return node


def fmt(x: dict, digits: int = 3) -> str:
    if x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    signs = f" ({x['positive']}/{x['negative']})" if "positive" in x and x["n"] > 1 and ci else ""
    return f"{x['mean']:.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "") + signs


def summarize(config: dict) -> dict:
    vl = require(config, "value_labels")
    root = Path(vl["output_root"])
    rc_root = Path(require(config, "value_rootcause.output_root"))
    rank_root = Path(require(config, "value_ranking.output_root"))
    runs = sorted(p.name for p in root.glob("topdown_seed*") if (p / "fixed_state" / "results.json").exists())
    if not runs:
        raise FileNotFoundError(f"no fixed-state results under {root}")
    fixed = {r: json.loads((root / r / "fixed_state" / "results.json").read_text()) for r in runs}
    rc = {r: json.loads((rc_root / r / "results.json").read_text()) for r in runs}
    heads = [f"m{m}" for m in vl["multipliers"]] + ["constant"]
    top = f"m{max(vl['multipliers'])}"
    out = {"runs": runs, "checks": {r: fixed[r]["checks"] for r in runs}, "fixed": {}, "minus_m0": {}}
    for h in heads:
        out["fixed"][h] = {s: {k: across_seeds([pick(fixed[r]["heads"][h][s], p) for r in runs])
                               for k, p in METRICS.items()} for s in SETS}
        out["minus_m0"][h] = {s: {k: across_seeds([pick(fixed[r]["heads"][h][s], p) - pick(fixed[r]["heads"]["m0"][s], p)
                                                   for r in runs]) for k, p in METRICS.items()} for s in SETS}
    for ref in ("AE_EXP", "AE_DENSE", "SYM_DENSE"):
        out["fixed"][f"rootcause:{ref}"] = {s: {k: across_seeds([pick(rc[r]["cells"][ref][s], p) for r in runs])
                                                for k, p in METRICS.items()} for s in SETS}
    # ratio of seed means (per-seed ratios are unstable: the privileged gain can be ~0 in one seed)
    out["recovery_fraction"] = {}
    for s in ("test_all", "visited_H1"):
        gain = across_seeds([fixed[r]["heads"][top][s]["greedy_optimal"] - fixed[r]["heads"]["m0"][s]["greedy_optimal"]
                             for r in runs])
        privileged = across_seeds([rc[r]["cells"]["AE_DENSE"][s]["greedy_optimal"] - rc[r]["cells"]["AE_EXP"][s]["greedy_optimal"]
                                   for r in runs])
        out["recovery_fraction"][s] = {"mean": gain["mean"] / privileged["mean"], "gain": gain, "privileged_gain": privileged}
    m = f"m{vl['closed_loop_multiplier']}"
    cl = {r: {"A_prime": closed_loop(rank_root / r / "closed_loop" / "w0"), m: closed_loop(root / r / "closed_loop" / m)}
          for r in runs if (root / r / "closed_loop" / m / "H8_episodes.json").exists()}
    out["closed_loop"] = {"runs": sorted(cl), "heads": {h: {H: {k: across_seeds([cl[r][h][H][k] for r in cl]) for k in CLOSED}
                                                             for H in HORIZONS} for h in ("A_prime", m)},
                          "difference": {H: {k: across_seeds([cl[r][m][H][k] - cl[r]["A_prime"][H][k] for r in cl])
                                             for k in CLOSED} for H in HORIZONS}} if cl else None
    d = out["minus_m0"][top]
    out["criterion"] = {f"{s}_greedy_ci_excludes_0": bool(d[s]["greedy_optimal"].get("ci95") and
                                                         d[s]["greedy_optimal"]["ci95"][0] > 0)
                        for s in ("test_all", "visited_H1")}
    out["criterion"]["met"] = all(out["criterion"].values())
    return out


def tables(s: dict, multipliers) -> str:
    lines = [f"# Added value labels: tables ({len(s['runs'])} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
             f"Pre-registered criterion: {s['criterion']}", "",
             "Recovery of the privileged AE × DENSE gain (greedy optimality): "
             + "; ".join(f"{k}: {v['mean']:.2f} (gain {fmt(v['gain'])} / privileged gain {fmt(v['privileged_gain'])})"
                         for k, v in s["recovery_fraction"].items()), ""]
    for st in SETS:
        lines += [f"## {st}", "", "| head | greedy optimal | Δ vs m0 | sibling \\|Δd\\| = 1 | RMSE | calib. slope |",
                  "|---|---|---|---|---|---|"]
        for h, by in s["fixed"].items():
            m = by[st]
            diff = fmt(s["minus_m0"][h][st]["greedy_optimal"]) if h in s["minus_m0"] and h != "m0" else "–"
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
                lines.append(f"| {H} | {h} | {fmt(m['success'])} | {fmt(m['regret'], 4)} | {fmt(m['optimal'])} "
                             f"| {fmt(m['oscillation'])} |")
            m = cl["difference"][H]
            lines.append(f"| {H} | **difference** | {fmt(m['success'])} | {fmt(m['regret'], 4)} | {fmt(m['optimal'])} "
                         f"| {fmt(m['oscillation'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def charts(s: dict, multipliers) -> dict[str, Chart]:
    out = {}
    for metric, ylab in (("greedy_optimal", "one-step greedy optimality"), ("sibling_d1", "sibling ranking |Δd| = 1")):
        c = Chart(f"{ylab} vs. added expert labels (AE input)", "added labels (× base count)", ylab, y_range=(0.0, 1.0))
        for i, st in enumerate(("test_all", "visited_H1", "visited_H8")):
            c.series.append(Series(st, f"var(--series-{i + 1})",
                                   [(float(m), s["fixed"][f"m{m}"][st][metric]) for m in multipliers],
                                   marker=("circle", "square", "triangle")[i]))
        dense = s["fixed"]["rootcause:AE_DENSE"]["test_all"][metric]
        c.series.append(Series("AE × DENSE (privileged, test_all)", "var(--series-4)",
                               [(float(min(multipliers)), dense), (float(max(multipliers)), dense)], dashed=True,
                               marker="diamond"))
        out[f"{metric}_by_budget"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    multipliers = require(config, "value_labels.multipliers")
    s = summarize(config)
    root = Path(require(config, "value_labels.output_root"))
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s, multipliers))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s, multipliers).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps({"criterion": s["criterion"], "recovery": {k: v["mean"] for k, v in s["recovery_fraction"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
