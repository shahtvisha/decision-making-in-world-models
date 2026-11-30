"""Value bottleneck root cause, one training seed (docs/value_rootcause_spec.md).

Trains one value head per (input, labels) cell of `value_rootcause.cells` and evaluates every head,
plus three references (exact V*, a constant value, the original core-suite head), on the held-out test
layouts. Diagnostic: uses privileged labels and inputs. Nothing else is trained.

Usage (from the repository root):
    python -m scripts.run_value_rootcause --experiment configs/experiments/value_rootcause_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_rootcause.output_root>/<run_name>/{results.json, arrays.npz, <input>_<labels>/{value.pt,...}}.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches
from world_model.evaluation.value_rootcause import (
    LabelledInputs, all_eligible, expert_label_states, label_set, layout_tables, metrics, predict_layouts,
    standardize_input, state_arrays, train_head)
from world_model.models.heads import ValueHead
from world_model.training.run import BASE_SECTIONS, load_features, load_trained
from world_model.training.value_ranking import StateValuePairs
from world_model.utils.checkpoint import save_checkpoint
from world_model.utils.config import load_config, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def evaluation_sets(expert: dict, tables: dict, key_of: dict, visited_root: Path, run: str) -> dict:
    """Named lists of (layout key, pose index). TestAll/TrainAll: every eligible pose of the EXP layouts."""
    sets = {"test_all": all_eligible(tables, {key_of[s] for s, _ in expert["test"]}),
            "test_expert": [(key_of[s], p) for s, p in expert["test"]],
            "train_all": all_eligible(tables, {key_of[s] for s, _ in expert["train"]})}
    for h in (1, 4, 8):
        path = visited_root / run / f"H{h}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run the value diagnostics first (README)")
        visited = np.load(path)
        unique = sorted(set(zip(visited["env_seed"].tolist(), visited["pose_index"].tolist())))
        sets[f"visited_H{h}"] = [(key_of[s], p) for s, p in unique]
    return sets


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--section", default="value_rootcause",
                        help="config section with `cells` and `output_root` (value_rootcause | value_representation)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], BASE_SECTIONS)
    rc, settings = require(config, "value_rootcause"), require(config, "training.heads")
    section = require(config, args.section)  # cells and output root; shared settings stay in value_rootcause
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    out = Path(section["output_root"]) / run
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {split: expert_label_states(config, split, sim, cache) for split in ("train", "val", "test")}
    visited_seeds = [int(s) for h in (1, 4, 8)
                     for s in np.load(Path(rc["visited_root"]) / run / f"H{h}.npz")["env_seed"]]
    all_seeds = [s for states in expert.values() for s, _ in states] + visited_seeds
    use_grid = any(input_name == "AEGRID" for input_name, _ in section["cells"])
    tables, key_of = layout_tables(sim, cache, all_seeds, float(rc["d_scale"]),
                                   grid_encoder=trained["encoder"] if use_grid else None)
    if use_grid:  # statistics over the eligible poses of the labelled training layouts only
        standardize_input(tables, "AEGRID", {key_of[s] for s, _ in expert["train"]})
    for split in ("train", "val", "test"):
        # EXP targets are V* of the replayed states; they must equal the dataset's own MC-return labels
        mc = StateValuePairs(load_features(config, split), discount).g.double().numpy()
        v_star = np.array([tables[key_of[s]].graph.value[p] for s, p in expert[split]])
        if len(mc) != len(v_star) or np.abs(mc - v_star).max() > 1e-6:
            raise AssertionError(f"{split}: expert MC labels differ from V* of the replayed states")
    sets = evaluation_sets(expert, tables, key_of, Path(rc["visited_root"]), run)

    results: dict = {"seed": seed, "sets": {k: len(v) for k, v in sets.items()}, "cells": {}, "references": {}}
    arrays: dict[str, np.ndarray] = {}

    def evaluate(name: str, v_hat: dict) -> dict:
        res = {}
        for set_name, states in sets.items():
            a = state_arrays(states, tables, v_hat, discount)
            res[set_name] = metrics(a)
            if set_name == "test_all":
                arrays[f"{name}/test_all/v_hat"] = a["v_hat"]
        return res

    results["references"]["exact_V*"] = evaluate("exact_V*", {k: t.graph.value for k, t in tables.items()})
    results["references"]["constant"] = evaluate("constant", {k: np.zeros(len(t.graph.poses)) for k, t in tables.items()})
    results["references"]["original_head"] = evaluate("original_head", predict_layouts(trained["value"].eval(), tables, "AE"))
    if results["references"]["exact_V*"]["test_all"]["greedy_optimal"] != 1.0:
        raise AssertionError("greedy one-step backup with exact V* is not always optimal: metric is broken")

    for cell in section["cells"]:
        input_name, scheme = cell[0], cell[1]
        hidden = list(cell[2]) if len(cell) > 2 else list(require(config, "heads.hidden_dims"))
        name = f"{input_name}_{scheme}" + (f"_h{'x'.join(map(str, hidden))}" if len(cell) > 2 else "")
        cell_dir = out / name
        cell_dir.mkdir(exist_ok=True)
        train_items = label_set(scheme, expert["train"], tables, key_of,
                                np.random.default_rng(int(rc["uniform_sample_seed"])))
        val_items = label_set(scheme, expert["val"], tables, key_of,
                              np.random.default_rng(int(rc["uniform_sample_seed"]) + 1))
        train_set = LabelledInputs(train_items, tables, input_name)
        val_set = LabelledInputs(val_items, tables, input_name)
        seed_everything(seed)  # identical initialization within an input type, and the same batch order
        head = ValueHead(train_set.z.shape[1], hidden)
        summary = train_head(head, train_set, val_set, settings, seed, MetricsWriter(cell_dir / "train_metrics.jsonl"),
                             tag=name)
        summary["trainable_parameters"] = sum(p.numel() for p in head.parameters() if p.requires_grad)
        summary["hidden_dims"] = hidden
        save_checkpoint(cell_dir / "value.pt", head, step=summary["epochs_run"], config=config,
                        metadata=collect_run_metadata())
        (cell_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        results["cells"][name] = {"training": summary, **evaluate(name, predict_layouts(head, tables, input_name))}
        r = results["cells"][name]["test_all"]
        print(f"{name}: n_train {summary['num_train']}, epochs {summary['epochs_run']} conv={summary['converged']}, "
              f"test greedy {r['greedy_optimal']:.3f}, sibling d1 {r['sibling']['d1']:.3f}, "
              f"RMSE {r['value']['rmse']:.4f}", flush=True)

    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "arrays.npz", **arrays)
    print(json.dumps({k: results["references"][k]["test_all"]["greedy_optimal"] for k in results["references"]}))


if __name__ == "__main__":
    main()
