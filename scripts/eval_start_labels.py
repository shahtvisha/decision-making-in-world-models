"""Fixed-state evaluation of the value heads trained with start-state labels, one seed
(docs/value_startlabels_spec.md).

Re-checks the start-state data independently of the collection script, using its audit file
(evaluation only): every stored observation equals the rendering of its audited pose, every label
equals V* of that pose, poses are distinct, and every layout is a labelled base layout of the split
(never a test layout).

Usage (from the repository root, after scripts.train_start_labels):
    python -m scripts.eval_start_labels --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_startlabels.output_root>/<run_name>/fixed_state/{results.json, arrays.npz}.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.eval_value_labels import score_heads
from scripts.run_value_rootcause import evaluation_sets
from world_model.envs.minigrid import MiniGridSim, PoseGraph, layout_key, make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches
from world_model.evaluation.value_rootcause import expert_label_states, layout_tables
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.config import load_config, require


def check_split(sim: MiniGridSim, data_dir: Path, split: str, base_keys: set[str], test_keys: set[str],
                discount: float) -> dict:
    """Independent audit of one split of the start-state data. Raises on any failure."""
    with np.load(data_dir / f"{split}.npz") as d:
        frames, returns = d["observations"], d["returns"]
    audit = dict(np.load(data_dir / f"{split}_audit.npz"))
    graphs, keys, render_diff, label_diff = {}, set(), 0, 0.0
    for i, (seed, pose) in enumerate(zip(audit["env_seed"].tolist(), audit["pose"].tolist())):
        sim.reset(int(seed))
        key = layout_key(sim)
        keys.add(key)
        if key not in graphs:
            graphs[key] = PoseGraph(sim, discount)
        graph = graphs[key]
        render_diff += int(not np.array_equal(sim.render_pose(tuple(pose)), frames[i]))
        label_diff = max(label_diff, abs(float(returns[i]) - float(graph.value[graph.index[tuple(pose)]])))
    distinct = len({(int(s), tuple(p)) for s, p in zip(audit["env_seed"].tolist(), audit["pose"].tolist())})
    checks = {"states": len(returns), "renders_differing": render_diff, "label_max_abs_diff": label_diff,
              "distinct_poses": distinct == len(returns), "layouts_subset_of_base": keys <= base_keys,
              "no_test_layouts": not (keys & test_keys)}
    if render_diff or label_diff > 1e-9 or not (checks["distinct_poses"] and checks["layouts_subset_of_base"]
                                                and checks["no_test_layouts"]):
        raise AssertionError(f"start-state data check failed for {split}: {checks}")
    return checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], BASE_SECTIONS)
    sl, run = require(config, "value_startlabels"), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    root = Path(sl["output_root"]) / run
    out = root / "fixed_state"
    out.mkdir(parents=True, exist_ok=True)

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    visited_root = Path(require(config, "value_rootcause.visited_root"))
    visited_seeds = [int(x) for h in (1, 4, 8) for x in np.load(visited_root / run / f"H{h}.npz")["env_seed"]]
    seeds = [s for st in expert.values() for s, _ in st] + visited_seeds
    tables, key_of = layout_tables(sim, cache, seeds, float(require(config, "value_rootcause.d_scale")))
    keys = {s: {key_of[e] for e, _ in expert[s]} for s in expert}
    data_dir = Path(require(config, "data.root")) / sl["dataset_id"]
    checks = {s: check_split(sim, data_dir, s, keys[s], keys["test"], discount) for s in ("train", "val")}

    sets = evaluation_sets(expert, tables, key_of, visited_root, run)
    paths = {f"s{m}": root / f"s{m}" / "value.pt" for m in sl["multipliers"]}
    results = {"seed": int(require(config, "reproducibility.seed")), "checks": checks,
               "sets": {k: len(v) for k, v in sets.items()}}
    results["heads"], arrays = score_heads(config, trained, paths, tables, sets, discount)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "arrays.npz", **arrays)
    print(json.dumps({"checks": checks, **{n: round(r["test_all"]["greedy_optimal"], 4)
                                           for n, r in results["heads"].items()}}))


if __name__ == "__main__":
    main()
