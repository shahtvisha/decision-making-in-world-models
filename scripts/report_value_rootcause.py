"""Report the value root-cause experiment (docs/value_rootcause_spec.md) across training seeds.

Usage (from the repository root, after scripts.run_value_rootcause for every seed):
    python -m scripts.report_value_rootcause [--root outputs/value_rootcause]
Writes <root>/{summary.json, tables.md, figures/*.svg}.
Seeds are the replications. Differences to AE x EXP are taken within each seed before aggregation.
The pre-registered reading is applied mechanically and printed with the numbers it used.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

SETS = ("test_all", "test_expert", "visited_H1", "visited_H4", "visited_H8", "train_all")
METRICS = {"greedy_optimal": ("greedy_optimal",), "greedy_regret": ("greedy_regret",),
           "sibling_d1": ("sibling", "d1"), "rmse": ("value", "rmse"), "calibration_slope": ("value", "calibration_slope")}
REFERENCE = "AE_EXP"


def pick(node: dict, path: tuple[str, ...]):
    for k in path:
        node = node[k]
    return node


def load(root: Path) -> dict[str, dict]:
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("topdown_seed*/results.json"))}
    if not runs:
        raise FileNotFoundError(f"no topdown_seed*/results.json under {root}")
    return runs


def summarize(runs: dict[str, dict]) -> dict:
    first = next(iter(runs.values()))
    heads = {**{f"ref:{k}": ("references", k) for k in first["references"]},
             **{k: ("cells", k) for k in first["cells"]}}
    for r in runs.values():
        if set(r["cells"]) != set(first["cells"]):
            raise ValueError("seeds ran different cells")
    out = {"num_seeds": len(runs), "heads": {}, "minus_AE_EXP": {}, "training": {}}
    for name, (kind, key) in heads.items():
        out["heads"][name] = {s: {m: across_seeds([pick(r[kind][key][s], path) for r in runs.values()])
                                  for m, path in METRICS.items()} for s in SETS}
        if kind == "cells":
            out["training"][name] = {
                "num_train": first["cells"][key]["training"]["num_train"],
                "converged": sum(bool(r["cells"][key]["training"]["converged"]) for r in runs.values()),
                **{k: across_seeds([r["cells"][key]["training"][k] for r in runs.values()])
                   for k in ("train_mse", "val_mse", "epochs_run")}}
        if REFERENCE in first["cells"]:
            out["minus_AE_EXP"][name] = {s: {m: across_seeds(
                [pick(r[kind][key][s], path) - pick(r["cells"][REFERENCE][s], path) for r in runs.values()])
                for m, path in METRICS.items()} for s in SETS}
    return out


def reading(summary: dict, threshold: float) -> dict:
    """The pre-registered decision table (spec, 'Pre-registered reading'), on TestAll greedy optimality."""
    h, d = summary["heads"], summary["minus_AE_EXP"]

    def sufficient(cell: str) -> bool | None:
        if cell not in h:
            return None
        mean = h[cell]["test_all"]["greedy_optimal"]["mean"]
        ci = d[cell]["test_all"]["greedy_optimal"].get("ci95") if cell != REFERENCE else None
        return bool(mean >= threshold and (cell == REFERENCE or (ci is not None and ci[0] > 0)))

    s = {c: sufficient(c) for c in ("SYM_EXP", "SYM_UNI", "SYM_DENSE", "AE_EXP", "AE_UNI", "AE_DENSE")}
    sanity = h.get("D_EXP", {}).get("test_all", {}).get("greedy_optimal", {}).get("mean")
    findings = []
    if sanity is None or sanity < 0.99:
        findings.append(f"SANITY FAILED: D x EXP greedy optimality {sanity}; the other cells are not interpreted")
    else:
        if s["SYM_EXP"] and not s["AE_EXP"]:
            findings.append("representation limits the head (SYM x EXP sufficient, AE x EXP not)")
        if s["SYM_EXP"] is False and s["SYM_UNI"]:
            findings.append("label distribution limits the head (SYM x UNI sufficient, SYM x EXP not)")
        if s["SYM_EXP"] is False and s["SYM_UNI"] is False and s["SYM_DENSE"]:
            findings.append("label quantity / within-layout coverage limits the head (only SYM x DENSE sufficient)")
        if s["SYM_DENSE"] is False:
            findings.append("layout generalization of the MLP limits the head (SYM fails even with DENSE labels)")
        if s["AE_DENSE"]:
            findings.append("the conv-AE features suffice when labels cover the states (AE x DENSE sufficient)")
        if not findings:
            findings.append("no pre-registered pattern matched; see the tables")
    return {"threshold": threshold, "sanity_D_EXP": sanity, "sufficient": s, "findings": findings}


def fmt(x: dict, digits: int = 3) -> str:
    if x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    return f"{x['mean']:.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "")


def tables(summary: dict, read: dict) -> str:
    lines = [f"# Value root cause: tables ({summary['num_seeds']} seeds; mean [95% t-CI over seeds])", "",
             "## Pre-registered reading", "", f"- threshold: TestAll greedy optimality ≥ {read['threshold']}",
             f"- sanity D × EXP: {read['sanity_D_EXP']:.3f}" if read["sanity_D_EXP"] is not None else "- sanity: missing",
             f"- sufficient: {read['sufficient']}", *[f"- **{f}**" for f in read["findings"]], ""]
    names = list(summary["heads"])
    for s in SETS:
        lines += [f"## {s}", "", "| head | greedy optimal | greedy regret | sibling \\|Δd\\| = 1 | RMSE | calib. slope |",
                  "|---|---|---|---|---|---|"]
        for n in names:
            m = summary["heads"][n][s]
            lines.append(f"| {n} | {fmt(m['greedy_optimal'])} | {fmt(m['greedy_regret'], 4)} | {fmt(m['sibling_d1'])} "
                         f"| {fmt(m['rmse'], 4)} | {fmt(m['calibration_slope'])} |")
        lines.append("")
    lines += ["## Difference to AE × EXP (within seed), TestAll", "",
              "| head | greedy optimal | sibling \\|Δd\\| = 1 | RMSE | signs (+/−) greedy |", "|---|---|---|---|---|"]
    for n, by_set in summary["minus_AE_EXP"].items():
        m = by_set["test_all"]
        lines.append(f"| {n} | {fmt(m['greedy_optimal'])} | {fmt(m['sibling_d1'])} | {fmt(m['rmse'], 4)} "
                     f"| {m['greedy_optimal'].get('positive', 0)}/{m['greedy_optimal'].get('negative', 0)} |")
    lines += ["", "## Training", "", "| cell | train states | converged | train MSE | val MSE | epochs |",
              "|---|---|---|---|---|---|"]
    for n, t in summary["training"].items():
        lines.append(f"| {n} | {t['num_train']} | {t['converged']}/{summary['num_seeds']} | {fmt(t['train_mse'], 5)} "
                     f"| {fmt(t['val_mse'], 5)} | {fmt(t['epochs_run'], 0)} |")
    return "\n".join(lines) + "\n"


def charts(summary: dict, runs: dict) -> dict[str, Chart]:
    h = summary["heads"]
    out = {}
    schemes = ("EXP", "UNI", "DENSE")
    for metric, title, ylab in (("greedy_optimal", "One-step greedy optimality on held-out test layouts", "share Q*-optimal"),
                                ("sibling_d1", "Sibling ranking |Δd| = 1 on held-out test layouts", "pairwise accuracy")):
        c = Chart(title, "label set (1 = EXP expert, 2 = UNI same count, 3 = DENSE all poses)", ylab, y_range=(0.0, 1.0))
        for i, inp in enumerate(("SYM", "AE")):
            pts = [(float(j + 1), h[f"{inp}_{sc}"]["test_all"][metric]) for j, sc in enumerate(schemes)
                   if f"{inp}_{sc}" in h]
            c.series.append(Series(f"{inp} input", f"var(--series-{i + 1})", pts, marker=("circle", "square")[i]))
        orig = h["ref:original_head"]["test_all"][metric]
        c.series.append(Series("original head (AE × EXP, core suite)", "var(--series-3)",
                               [(1.0, orig), (3.0, orig)], dashed=True, marker="triangle"))
        out[f"{metric}_by_labels"] = c
    # MAE by steps-to-goal: per-seed curves averaged (steps present in every seed only)
    for inp in ("SYM", "AE"):
        c = Chart(f"MAE by steps-to-goal, {inp} input (test layouts)", "steps to goal d", "MAE of V̂")
        for i, sc in enumerate(schemes):
            name = f"{inp}_{sc}"
            if name not in h:
                continue
            per = [r["cells"][name]["test_all"]["mae_by_steps"] for r in runs.values()]
            steps = sorted(set.intersection(*[set(p) for p in per]), key=int)
            c.series.append(Series(sc, f"var(--series-{i + 1})",
                                   [(float(d), across_seeds([p[d] for p in per])) for d in steps]))
        out[f"mae_by_steps_{inp}"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("outputs/value_rootcause"))
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_rootcause_topdown.yaml"),
                        help="config holding the pre-registered value_rootcause.sufficiency_threshold")
    args = parser.parse_args(argv)
    runs = load(args.root)
    summary = summarize(runs)
    threshold = float(require(load_config(args.experiment, []), "value_rootcause.sufficiency_threshold"))
    summary["reading"] = reading(summary, threshold)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.root / "tables.md").write_text(tables(summary, summary["reading"]))
    figs = args.root / "figures"
    figs.mkdir(exist_ok=True)
    for name, chart in charts(summary, runs).items():
        (figs / f"{name}.svg").write_text(render_svg(chart))
        (figs / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps(summary["reading"], indent=2))


if __name__ == "__main__":
    main()
