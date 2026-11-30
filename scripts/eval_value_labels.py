"""Fixed-state evaluation of the value heads trained with added labels, one seed (docs/value_labels_spec.md).

Also checks, by simulator replay, that the added episodes' Monte Carlo labels equal V* and that their
layouts are labelled base layouts of the same split (and never test layouts).

Usage (from the repository root, after scripts.train_value_labels):
    python -m scripts.eval_value_labels --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_labels.output_root>/<run_name>/fixed_state/{results.json, arrays.npz}.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.collect_value_labels import num_labels
from scripts.run_value_rootcause import evaluation_sets
from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches
from world_model.evaluation.value_rootcause import (
    expert_label_states, label_states, layout_tables, metrics, predict_layouts, state_arrays)
from world_model.models.heads import ValueHead
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.training.train_heads import discounted_returns
from world_model.utils.checkpoint import load_checkpoint
from world_model.utils.config import load_config, require


def score_heads(config: dict, trained: dict, paths: dict[str, Path], tables: dict, sets: dict,
                discount: float) -> tuple[dict, dict]:
    """Fixed-state metrics of saved value heads (AE input) and the constant-value reference on every set.

    Returns ({head: {set: metrics}}, {"<head>/test_all/v_hat": array}).
    """
    heads = {}
    for name, path in paths.items():
        head = ValueHead(trained["encoder"].feature_shape[0], require(config, "heads.hidden_dims"))
        head.load_state_dict(load_checkpoint(path)["model"])
        heads[name] = predict_layouts(head.eval(), tables, "AE")
    heads["constant"] = {k: np.zeros(len(t.graph.poses)) for k, t in tables.items()}
    results, arrays = {}, {}
    for name, v_hat in heads.items():
        results[name] = {}
        for set_name, states in sets.items():
            a = state_arrays(states, tables, v_hat, discount)
            results[name][set_name] = metrics(a)
            if set_name == "test_all":
                arrays[f"{name}/test_all/v_hat"] = a["v_hat"]
    return results, arrays


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], BASE_SECTIONS)
    vl, run = require(config, "value_labels"), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    root = Path(vl["output_root"]) / run
    out = root / "fixed_state"
    out.mkdir(parents=True, exist_ok=True)

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    added_raw = {s: load_trajectories(Path(require(config, "data.root")) / vl["dataset_id"] / f"{s}.npz")[0]
                 for s in ("train", "val")}
    added = {s: label_states(added_raw[s], sim, cache) for s in added_raw}
    visited_root = Path(require(config, "value_rootcause.visited_root"))
    visited_seeds = [int(x) for h in (1, 4, 8) for x in np.load(visited_root / run / f"H{h}.npz")["env_seed"]]
    seeds = [s for st in (*expert.values(), *added.values()) for s, _ in st] + visited_seeds
    tables, key_of = layout_tables(sim, cache, seeds, float(require(config, "value_rootcause.d_scale")))

    # data checks: labels are V*, and the added layouts are the base labelled layouts of the same split
    checks = {}
    for s in ("train", "val"):
        # MC returns from recorded rewards, in StateValues order (no need to stack the raw images)
        mc = np.concatenate([discounted_returns(t.rewards, discount)[t.value_label_start:] for t in added_raw[s]
                             if num_labels(t)])
        v_star = np.array([tables[key_of[e]].graph.value[p] for e, p in added[s]])
        checks[f"{s}_labels_max_abs_diff"] = float(np.abs(mc - v_star).max())
        checks[f"{s}_layouts_subset_of_base"] = {key_of[e] for e, _ in added[s]} <= {key_of[e] for e, _ in expert[s]}
    test_keys = {key_of[e] for e, _ in expert["test"]}
    checks["no_test_layouts"] = not (test_keys & {key_of[e] for st in added.values() for e, _ in st})
    if not (checks["no_test_layouts"] and checks["train_layouts_subset_of_base"] and checks["val_layouts_subset_of_base"]
            and max(checks["train_labels_max_abs_diff"], checks["val_labels_max_abs_diff"]) <= 1e-6):
        raise AssertionError(f"added-label data checks failed: {checks}")

    sets = evaluation_sets(expert, tables, key_of, visited_root, run)
    paths = {f"m{m}": root / f"m{m}" / "value.pt" for m in vl["multipliers"]}
    results = {"seed": int(require(config, "reproducibility.seed")), "checks": checks,
               "sets": {k: len(v) for k, v in sets.items()}}
    results["heads"], arrays = score_heads(config, trained, paths, tables, sets, discount)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "arrays.npz", **arrays)
    print(json.dumps({"checks": checks, **{n: round(r["test_all"]["greedy_optimal"], 4)
                                           for n, r in results["heads"].items()}}))


if __name__ == "__main__":
    main()
