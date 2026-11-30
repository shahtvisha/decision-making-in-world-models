"""Report the value-representation experiment, stage 1 (docs/value_representation_spec.md).

Usage (from the repository root, after `scripts.run_value_rootcause --section value_representation` for
every seed; the root-cause results provide the AE and SYM cells, same seeds and protocol):
    python -m scripts.report_value_representation
Writes <value_representation.output_root>/{summary.json, tables.md}.
Held-out (test layouts) and in-sample (training layouts) results are kept separate. Seeds are the
replications; differences between cells are taken within seed. Poses are never replications.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from world_model.evaluation.figures import across_seeds
from world_model.utils.config import load_config, require

ROOTCAUSE_CELLS = ("AE_EXP", "AE_DENSE", "SYM_EXP", "SYM_DENSE")
SETS = {"held_out": "test_all", "in_sample": "train_all", "visited_H1": "visited_H1"}
WIDE = "AE_{}_h792x792"
CONTRASTS = {  # name: (a, b) -> a - b within seed
    "AEGRID_DENSE - AE_DENSE": ("AEGRID_DENSE", "AE_DENSE"),
    "AE-wide_DENSE - AE_DENSE (capacity alone)": (WIDE.format("DENSE"), "AE_DENSE"),
    "AEGRID_DENSE - AE-wide_DENSE (spatial info at equal capacity)": ("AEGRID_DENSE", WIDE.format("DENSE")),
    "SYM_DENSE - AEGRID_DENSE": ("SYM_DENSE", "AEGRID_DENSE"),
    "AEGRID_EXP - AE_EXP": ("AEGRID_EXP", "AE_EXP"),
    "AEGRID_EXP - AE-wide_EXP": ("AEGRID_EXP", WIDE.format("EXP")),
    "AEGRID_DENSE - AE_EXP": ("AEGRID_DENSE", "AE_EXP"),
}


def fmt(x: dict, digits: int = 3) -> str:
    if x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    return (f"{x['mean']:.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "")
            + (f" ({x['positive']}/{x['negative']})" if ci else ""))


def load(config: dict) -> tuple[list[str], dict]:
    rep = Path(require(config, "value_representation.output_root"))
    rc = Path(require(config, "value_rootcause.output_root"))
    runs = sorted(p.parent.name for p in rep.glob("topdown_seed*/results.json"))
    if not runs:
        raise FileNotFoundError(f"no results under {rep}")
    cells = {}
    for r in runs:
        own = json.loads((rep / r / "results.json").read_text())["cells"]
        base = json.loads((rc / r / "results.json").read_text())["cells"]
        cells[r] = {**{k: base[k] for k in ROOTCAUSE_CELLS}, **own}
    return runs, cells


def summarize(runs: list[str], cells: dict, threshold: float) -> dict:
    names = list(cells[runs[0]])
    params = {n: cells[runs[0]][n]["training"].get("trainable_parameters") for n in names}
    out = {"runs": runs, "trainable_parameters": params, "cells": {}, "contrasts": {}}
    for n in names:
        out["cells"][n] = {label: {"greedy_optimal": across_seeds([cells[r][n][s]["greedy_optimal"] for r in runs]),
                                   "sibling_d1": across_seeds([cells[r][n][s]["sibling"]["d1"] for r in runs]),
                                   "rmse": across_seeds([cells[r][n][s]["value"]["rmse"] for r in runs])}
                           for label, s in SETS.items()}
        out["cells"][n]["generalization_gap"] = across_seeds(
            [cells[r][n]["train_all"]["greedy_optimal"] - cells[r][n]["test_all"]["greedy_optimal"] for r in runs])
        out["cells"][n]["converged"] = sum(bool(cells[r][n]["training"]["converged"]) for r in runs)
    for label, (a, b) in CONTRASTS.items():
        if a in names and b in names:
            out["contrasts"][label] = {k: across_seeds([cells[r][a][s]["greedy_optimal"] - cells[r][b][s]["greedy_optimal"]
                                                        for r in runs]) for k, s in SETS.items()}
    g = out["cells"]["AEGRID_DENSE"]["held_out"]["greedy_optimal"]["mean"]
    vs_exp = out["contrasts"]["AEGRID_DENSE - AE_EXP"]["held_out"]
    diff_ae = out["contrasts"]["AEGRID_DENSE - AE_DENSE"]["held_out"]["mean"]
    if g >= threshold and vs_exp.get("ci95") and vs_exp["ci95"][0] > 0:
        primary = "bottleneck loses value-relevant, layout-general information (AEGRID x DENSE >= threshold)"
    elif abs(diff_ae) <= 0.03:
        primary = "the conv features themselves do not transfer (AEGRID x DENSE within 0.03 of AE x DENSE)"
    else:
        primary = "in between: both the bottleneck and the conv features contribute (reported as measured)"
    cap = out["contrasts"].get("AE-wide_DENSE - AE_DENSE (capacity alone)", {}).get("held_out", {})
    spat = out["contrasts"].get("AEGRID_DENSE - AE-wide_DENSE (spatial info at equal capacity)", {}).get("held_out", {})

    def sign(x):
        ci = x.get("ci95")
        return "positive" if ci and ci[0] > 0 else "negative" if ci and ci[1] < 0 else "inconclusive (CI includes 0)"

    out["reading"] = {"threshold": threshold, "primary": primary,
                      "capacity_alone (AE-wide - AE, DENSE, held-out)": sign(cap),
                      "spatial_at_equal_capacity (AEGRID - AE-wide, DENSE, held-out)": sign(spat)}
    return out


def tables(s: dict) -> str:
    lines = [f"# Value representation, stage 1 ({len(s['runs'])} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
             "## Reading", "", *[f"- {k}: **{v}**" for k, v in s["reading"].items()], "",
             "## Cells (one-step greedy optimality)", "",
             "| cell | trainable params | held-out (test layouts) | in-sample (train layouts) | gap in − out | visited H = 1 | converged |",
             "|---|---|---|---|---|---|---|"]
    for n, c in s["cells"].items():
        p = s["trainable_parameters"].get(n)
        lines.append(f"| {n} | {p:,} | {fmt(c['held_out']['greedy_optimal'])} | {fmt(c['in_sample']['greedy_optimal'])} "
                     f"| {fmt(c['generalization_gap'])} | {fmt(c['visited_H1']['greedy_optimal'])} | {c['converged']}/{len(s['runs'])} |"
                     if p else f"| {n} | – | {fmt(c['held_out']['greedy_optimal'])} | {fmt(c['in_sample']['greedy_optimal'])} "
                     f"| {fmt(c['generalization_gap'])} | {fmt(c['visited_H1']['greedy_optimal'])} | {c['converged']}/{len(s['runs'])} |")
    lines += ["", "## Per seed (greedy optimality)", "", "| cell | held-out per seed | in-sample per seed |", "|---|---|---|"]
    for n, c in s["cells"].items():
        lines.append(f"| {n} | {', '.join(f'{v:.3f}' for v in c['held_out']['greedy_optimal']['per_seed'])} "
                     f"| {', '.join(f'{v:.3f}' for v in c['in_sample']['greedy_optimal']['per_seed'])} |")
    lines += ["", "## Within-seed contrasts (greedy optimality)", "", "| contrast | held-out | in-sample | visited H = 1 |",
              "|---|---|---|---|"]
    for n, c in s["contrasts"].items():
        lines.append(f"| {n} | {fmt(c['held_out'])} | {fmt(c['in_sample'])} | {fmt(c['visited_H1'])} |")
    lines += ["", "## Other metrics, held-out", "", "| cell | sibling \\|Δd\\| = 1 | RMSE |", "|---|---|---|"]
    for n, c in s["cells"].items():
        lines.append(f"| {n} | {fmt(c['held_out']['sibling_d1'])} | {fmt(c['held_out']['rmse'], 4)} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_rootcause_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    runs, cells = load(config)
    s = summarize(runs, cells, float(require(config, "value_rootcause.sufficiency_threshold")))
    root = Path(require(config, "value_representation.output_root"))
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    print(json.dumps(s["reading"], indent=2))


if __name__ == "__main__":
    main()
