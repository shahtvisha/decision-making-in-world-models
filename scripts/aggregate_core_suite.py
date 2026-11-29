"""Aggregate the core suite across training seeds (outputs/core -> outputs/core/results.{json,md}).

Uncertainty is reported across *training seeds*: each seed contributes one
number per metric, its mean over the paired evaluation episodes, and the
table gives mean +/- SEM over seeds (n = number of seeds). The within-seed
episode SEM is reported separately and never treated as replication.

Usage (from the repository root):
    python -m scripts.aggregate_core_suite [--root outputs/core]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from world_model.evaluation.ranking import spearman_rho

CONDITIONS = ("current_K1", "current_K4", "history_K1", "history_K4")
CELLS = ("learned_dynamics/learned_value", "learned_dynamics/exact_value",
         "perfect_dynamics/learned_value", "perfect_dynamics/exact_value")
METRICS = ("success", "mean_regret", "cumulative_regret", "mean_top_agreement", "mean_exploitation_gap",
           "mean_spearman_sequences", "mean_model_matches_perfect_dynamics",
           "mean_regret|goal_seen=0", "mean_regret|goal_seen=1",
           "mean_regret|info_sufficient=0", "mean_regret|info_sufficient=1",
           "mean_exploitation_gap|goal_seen=0", "mean_exploitation_gap|goal_seen=1")


def mean_sem(values: list[float]) -> dict[str, float | int | None]:
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return {"mean": None, "sem": None, "n": 0}
    sem = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return {"mean": float(np.mean(values)), "sem": sem, "n": len(values)}


def _read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def collect(root: Path) -> dict:
    """seed-level numbers: data[obs][seed] = {...}."""
    data: dict = defaultdict(dict)
    for run in sorted(p for p in root.glob("*_seed*") if p.is_dir()):
        observation, seed = run.name.rsplit("_seed", 1)
        entry = {"base": _read(run / "base_summary.json"), "probes": _read(run / "probes.json"),
                 "diagnostics": _read(run / "diagnostics" / "summary.json"), "models": {}}
        for condition in CONDITIONS:
            model = run / "models" / condition
            entry["models"][condition] = {"train": _read(model / "train_summary.json"),
                                          "prediction": _read(model / "prediction.json"),
                                          "planning": _read(model / "planning" / "summary.json")}
        data[observation][int(seed)] = entry
    return data


def cell_stats(entry: dict, condition: str, cell: str) -> dict | None:
    """Horizon -> aggregate dict for one cell (perfect-dynamics cells come from the base diagnostics)."""
    source = entry["diagnostics"] if cell.startswith("perfect") else entry["models"][condition]["planning"]
    return None if source is None else source["cells"].get(cell)


def metric(stats: dict | None, horizon: str, key: str) -> float | None:
    if stats is None or horizon not in stats or key not in stats[horizon]:
        return None
    return stats[horizon][key]["mean"]


def summarize(data: dict) -> dict:
    results: dict = {}
    for observation, seeds in data.items():
        out: dict = {"seeds": sorted(seeds), "cells": {}, "attribution": {}, "history_minus_current": {},
                     "prediction": {}, "prediction_vs_decision": {}, "base": {}, "reference": None}
        any_entry = next(iter(seeds.values()))
        horizons = sorted({h for e in seeds.values() for c in CONDITIONS
                           if e["models"][c]["planning"]
                           for h in e["models"][c]["planning"]["cells"]["learned_dynamics/learned_value"]}, key=int)
        for condition in CONDITIONS:
            for cell in CELLS:
                for horizon in horizons:
                    for key in METRICS:
                        values = [metric(cell_stats(e, condition, cell), horizon, key) for e in seeds.values()]
                        out["cells"].setdefault(condition, {}).setdefault(cell, {}).setdefault(horizon, {})[key] = (
                            mean_sem(values))
            # 2x2 attribution per seed, then across seeds.
            for horizon in horizons:
                for key in ("success", "mean_regret"):
                    effects = defaultdict(list)
                    for e in seeds.values():
                        ll, le, pl, pe = (metric(cell_stats(e, condition, c), horizon, key) for c in CELLS)
                        if None in (ll, le, pl, pe):
                            continue
                        effects["value_effect"].append(((le - ll) + (pe - pl)) / 2)
                        effects["dynamics_effect"].append(((pl - ll) + (pe - le)) / 2)
                        effects["interaction"].append((pe - pl) - (le - ll))
                    out["attribution"].setdefault(condition, {}).setdefault(horizon, {})[key] = {
                        k: mean_sem(v) for k, v in effects.items()}
            out["prediction"][condition] = {
                "model_mse": [mean_sem([e["models"][condition]["prediction"]["all"]["model_mse"][i]
                                        for e in seeds.values() if e["models"][condition]["prediction"]])
                              for i in range(len(any_entry["models"][condition]["prediction"]["all"]["model_mse"]))]
                if any_entry["models"][condition]["prediction"] else None,
                # The copy baseline depends on the encoder, hence on the seed: aggregate it like the model.
                "copy_mse": [mean_sem([e["models"][condition]["prediction"]["all"]["copy_mse"][i]
                                       for e in seeds.values() if e["models"][condition]["prediction"]])
                             for i in range(len(any_entry["models"][condition]["prediction"]["all"]["copy_mse"]))]
                if any_entry["models"][condition]["prediction"] else None,
                "horizons": any_entry["models"][condition]["prediction"]["horizons"]
                if any_entry["models"][condition]["prediction"] else None,
                "converged": [bool(e["models"][condition]["train"]["dynamics"]["converged"])
                              for e in seeds.values() if e["models"][condition]["train"]],
            }
        # Paired history - current at equal K, per seed.
        for k in ("K1", "K4"):
            for horizon in horizons:
                for key in ("success", "mean_regret", "mean_exploitation_gap", "mean_top_agreement"):
                    diffs = []
                    for e in seeds.values():
                        h = metric(cell_stats(e, f"history_{k}", CELLS[0]), horizon, key)
                        c = metric(cell_stats(e, f"current_{k}", CELLS[0]), horizon, key)
                        if h is not None and c is not None:
                            diffs.append(h - c)
                    out["history_minus_current"].setdefault(k, {}).setdefault(horizon, {})[key] = mean_sem(diffs)
        # Prediction error vs decision quality across all trained models (seed x condition).
        for horizon in horizons:
            rows = []
            for e in seeds.values():
                for condition in CONDITIONS:
                    pred, plan = e["models"][condition]["prediction"], cell_stats(e, condition, CELLS[0])
                    if pred and plan:
                        mse = pred["all"]["model_mse"]
                        rows.append((mse[0], mse[-1], metric(plan, horizon, "mean_regret"),
                                     metric(plan, horizon, "success")))
            if len(rows) >= 3:
                arr = np.array(rows, dtype=float)
                out["prediction_vs_decision"][horizon] = {
                    "n_models": len(rows),
                    "spearman_mse_h1_vs_regret": spearman_rho(arr[:, 0], arr[:, 2]),
                    "spearman_mse_hmax_vs_regret": spearman_rho(arr[:, 1], arr[:, 2]),
                    "spearman_mse_h1_vs_success": spearman_rho(arr[:, 0], arr[:, 3]),
                    "note": "models within a seed share the encoder and heads, so they are not independent",
                }
        out["base"] = {
            "encoder_val_fvu": mean_sem([e["base"]["encoder"]["val_fvu"] for e in seeds.values() if e["base"]]),
            "value_val_rmse": mean_sem([math.sqrt(e["base"]["value"]["val_loss"])
                                        for e in seeds.values() if e["base"]]),
            "heads_converged": [e["base"]["value"]["converged"] and e["base"]["termination"]["converged"]
                                for e in seeds.values() if e["base"]],
        }
        out["probes"] = {target: {key: mean_sem([e["probes"][target][key] for e in seeds.values() if e["probes"]])
                                  for key in any_entry["probes"][target] if key != "l2"}
                         for target in (any_entry["probes"] or {}) if target != "num_frames"}
        reference = [e["diagnostics"]["cells"].get("reference/observation_constrained") for e in seeds.values()
                     if e["diagnostics"]]
        if reference and reference[0]:
            out["reference"] = {key: reference[0]["all_horizons"][key]
                                for key in ("success", "mean_regret", "mean_regret|goal_seen=0", "length")}
        results[observation] = out
    return results


def fmt(stat: dict) -> str:
    if stat is None or stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.3f} ± {stat['sem']:.3f}" if stat.get("sem") is not None else f"{stat['mean']:.3f}"


def to_markdown(results: dict) -> str:
    lines = ["# Core suite results", "", "Mean ± SEM across training seeds (each seed = mean over the paired "
             "evaluation episodes). Privileged cells (exact value, perfect dynamics) are diagnostic upper bounds.", ""]
    for observation, out in results.items():
        lines += [f"## {observation} (seeds {out['seeds']})", ""]
        for key in ("success", "mean_regret", "mean_exploitation_gap"):
            horizons = list(out["cells"][CONDITIONS[0]][CELLS[0]])
            lines += [f"### {key}", "", "| condition | cell | " + " | ".join(f"H={h}" for h in horizons) + " |",
                      "|---|---|" + "---|" * len(horizons)]
            for condition in CONDITIONS:
                for cell in CELLS:
                    row = out["cells"][condition][cell]
                    lines.append(f"| {condition} | {cell} | " + " | ".join(fmt(row[h][key]) for h in row) + " |")
            lines.append("")
        lines += ["### history − current (deployable cell, paired by seed)", ""]
        for k, horizons in out["history_minus_current"].items():
            for horizon, stats in horizons.items():
                lines.append(f"- {k}, H={horizon}: " + ", ".join(f"{m} {fmt(s)}" for m, s in stats.items()))
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/core"))
    args = parser.parse_args(argv)
    results = summarize(collect(args.root))
    (args.root / "results.json").write_text(json.dumps(results, indent=2))
    (args.root / "results.md").write_text(to_markdown(results))
    print(args.root / "results.md")


if __name__ == "__main__":
    main()
