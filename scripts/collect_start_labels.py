"""Collect one value label per distinct start state (docs/value_startlabels_spec.md).

For every sampled (layout, position, orientation) of a labelled base layout of the split:
reset the layout, place the agent there, store the rendered observation (agent-visible input),
follow the shortest-path expert to the goal, and store the discounted return of the recorded
rewards as the label. The label is verified against the exact V*(s); any mismatch aborts.
States are drawn without replacement from one seeded permutation of all eligible poses, so
budgets are nested prefixes and no start pose repeats. Coverage relative to the base expert
labels is tracked per batch.

Privileged information (pose, layout, V*) is written only to an audit file that training never reads.

Usage (from the repository root):
    python -m scripts.collect_start_labels --experiment configs/experiments/value_labels_topdown.yaml
Writes data/<value_startlabels.dataset_id>/{train,val}.npz (observations, returns),
{train,val}_audit.npz and coverage.json.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scripts.collect_value_labels import labelled_layouts, num_labels
from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import MiniGridSim, PoseGraph, layout_key, make_minigrid_sim
from world_model.utils.config import config_from_cli, require
from world_model.utils.reproducibility import collect_run_metadata

SPLITS = ("train", "val")
LABEL_ATOL = 1e-9


def base_labelled_poses(sim: MiniGridSim, trajectories, graphs: dict, discount: float) -> set[tuple[str, int]]:
    """(layout key, pose index) of every base expert label, by replay. Fills `graphs` (key -> PoseGraph)."""
    poses = set()
    for t in trajectories:
        if not num_labels(t):
            continue
        sim.reset(t.env_seed)
        key = layout_key(sim)
        if key not in graphs:
            graphs[key] = PoseGraph(sim, discount)
        graph = graphs[key]
        for k in range(t.num_steps):
            if k >= t.value_label_start:
                poses.add((key, graph.index[sim.pose()]))
            sim.step(int(t.actions[k]))
    return poses


def expert_return(sim: MiniGridSim, graph: PoseGraph, discount: float, max_steps: int) -> tuple[float, int]:
    """Follow the expert from the current pose to the goal; discounted return of the recorded rewards."""
    total, steps, terminated = 0.0, 0, False
    while not terminated:
        if steps >= max_steps:
            raise RuntimeError(f"expert did not reach the goal within {max_steps} steps")
        reward, terminated, truncated = sim.step(graph.expert_action(graph.index[sim.pose()]))
        if truncated and not terminated:
            raise RuntimeError("episode truncated before the goal")
        total += discount ** steps * reward
        steps += 1
    return total, steps


def collect_split(sim: MiniGridSim, layout_seed: dict[str, int], graphs: dict, base_poses: set, count: int,
                  batch_size: int, discount: float, max_steps: int, rng: np.random.Generator) -> tuple[dict, dict, list]:
    """Sample `count` distinct eligible poses (seeded permutation), label them, and track coverage."""
    pool = [(k, int(p)) for k in sorted(layout_seed)
            for p in np.flatnonzero(np.isfinite(graphs[k].steps_to_goal) & ~graphs[k].is_terminal_pose)]
    if count > len(pool):
        raise ValueError(f"{count} start states requested, only {len(pool)} eligible poses")
    order = rng.permutation(len(pool))[:count]
    keys = sorted(layout_seed)
    key_index = {k: i for i, k in enumerate(keys)}
    obs, returns, audit = [], [], {k: [] for k in ("layout_index", "env_seed", "pose", "v_star", "steps_to_goal",
                                                  "expert_steps", "new_vs_base")}
    coverage, seen, batch_start = [], set(base_poses), 0
    far_total = sum(int(((graphs[k].steps_to_goal >= 10) & np.isfinite(graphs[k].steps_to_goal)
                         & ~graphs[k].is_terminal_pose).sum()) for k in keys)
    for i, j in enumerate(order):
        key, p = pool[j]
        graph = graphs[key]
        sim.reset(layout_seed[key])
        sim.place_agent(graph.poses[p])
        obs.append(sim.observe())
        g, steps = expert_return(sim, graph, discount, max_steps)
        if abs(g - graph.value[p]) > LABEL_ATOL:
            raise AssertionError(f"label {g} != V* {graph.value[p]} at pose {graph.poses[p]} of layout {key[:24]}")
        returns.append(g)
        for name, value in (("layout_index", key_index[key]), ("env_seed", layout_seed[key]), ("pose", graph.poses[p]),
                            ("v_star", graph.value[p]), ("steps_to_goal", graph.steps_to_goal[p]),
                            ("expert_steps", steps), ("new_vs_base", (key, p) not in base_poses)):
            audit[name].append(value)
        seen.add((key, p))
        if (i + 1) % batch_size == 0 or i + 1 == count:
            batch, batch_start = audit["new_vs_base"][batch_start:i + 1], i + 1
            far = sum(1 for k, q in seen if graphs[k].steps_to_goal[q] >= 10)
            coverage.append({"states": i + 1, "batch_new_poses": int(sum(batch)), "batch_size": len(batch),
                             "unique_poses_labelled": len(seen), "coverage": len(seen) / len(pool),
                             "far_coverage": far / far_total})
    data = {"observations": np.stack(obs), "returns": np.asarray(returns, dtype=np.float64)}
    return data, {k: np.asarray(v) for k, v in audit.items()}, coverage


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    sl = require(config, "value_startlabels")
    discount = float(require(config, "task.discount"))
    sim = make_minigrid_sim(config)
    base_root = Path(require(config, "data.root")) / require(config, "value_labels.base_dataset_id")
    out = Path(require(config, "data.root")) / sl["dataset_id"]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(sl["sample_seed"]))
    test = load_trajectories(base_root / "test.npz")[0]
    test_keys = set()
    for t in test:
        sim.reset(t.env_seed)
        test_keys.add(layout_key(sim))
    report = {}
    for split in SPLITS:
        base = load_trajectories(base_root / f"{split}.npz")[0]
        keys, base_count = labelled_layouts(sim, base)
        if keys & test_keys:
            raise AssertionError(f"{split} layouts overlap the test split")
        layout_seed = {}
        for t in base:  # one representative seed per labelled layout (the layout, not the start, matters)
            sim.reset(t.env_seed)
            layout_seed.setdefault(layout_key(sim), t.env_seed)
        layout_seed = {k: s for k, s in layout_seed.items() if k in keys}
        graphs: dict = {}
        base_poses = base_labelled_poses(sim, base, graphs, discount)
        for k, s in layout_seed.items():
            if k not in graphs:
                sim.reset(s)
                graphs[k] = PoseGraph(sim, discount)
        count = int(sl["max_multiplier"]) * base_count
        data, audit, coverage = collect_split(sim, layout_seed, graphs, base_poses, count, base_count // 5, discount,
                                              int(require(config, "data.max_episode_steps")), rng)
        np.savez(out / f"{split}.npz", **data)
        np.savez(out / f"{split}_audit.npz", **audit)
        report[split] = {"base_label_count": base_count, "base_unique_poses": len(base_poses), "layouts": len(keys),
                         "states": count, "coverage": coverage}
        print(f"{split}: {count} start states over {len(keys)} layouts; final coverage {coverage[-1]['coverage']:.1%} "
              f"(base alone {len(base_poses)} poses); all labels equal V*")
    (out / "coverage.json").write_text(json.dumps({**report, "metadata": collect_run_metadata(argv),
                                                   "config": config}, indent=2, default=str))


if __name__ == "__main__":
    main()
