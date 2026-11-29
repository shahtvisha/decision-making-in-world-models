"""Collect additional goal-directed episodes on the labelled base layouts (docs/value_labels_spec.md).

Each episode uses the core-suite behavior policy (random start, U{0..max_prefix} random actions,
then the shortest-path expert), so its value labels are the same agent-visible Monte Carlo returns.
Fresh env seeds come from `value_labels.seed_range`; a seed is used only if its layout content is a
labelled base layout of the split, so the layout set is unchanged and test layouts cannot enter.
Episodes are assigned round-robin over layouts. Collection stops once the added labelled states reach
`max_multiplier` x the base label count. Smaller budgets are prefixes of this list (episode order).

Usage (from the repository root):
    python -m scripts.collect_value_labels --experiment configs/experiments/value_labels_topdown.yaml
Writes data/<value_labels.dataset_id>/{train,val}.npz.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.data.collection import collect_trajectory
from world_model.data.trajectory import Trajectory, load_trajectories, save_trajectories
from world_model.envs.interface import AgentEnv
from world_model.envs.minigrid import MiniGridSim, PoseGraph, PrefixedExpertPolicy, layout_key, make_minigrid_sim
from world_model.utils.config import config_from_cli, require
from world_model.utils.reproducibility import collect_run_metadata

SPLITS = ("train", "val")


def num_labels(t: Trajectory) -> int:
    """Labelled states of a trajectory, exactly as `StateValues` counts them."""
    start = t.value_label_start
    return t.num_steps - start if t.terminated and 0 <= start < t.num_steps else 0


def labelled_layouts(sim: MiniGridSim, trajectories: Sequence[Trajectory]) -> tuple[set[str], int]:
    """Layout keys that carry at least one label, and the total label count."""
    keys = set()
    for t in trajectories:
        if num_labels(t):
            sim.reset(t.env_seed)
            keys.add(layout_key(sim))
    return keys, sum(num_labels(t) for t in trajectories)


def seed_pools(sim: MiniGridSim, seed_range: tuple[int, int], targets: dict[str, set[str]],
               excluded: set[int]) -> dict[str, dict[str, list[int]]]:
    """split -> layout key -> fresh seeds (ascending) whose layout is a target layout of that split."""
    pools: dict[str, dict[str, list[int]]] = {s: {k: [] for k in keys} for s, keys in targets.items()}
    owner = {k: s for s, keys in targets.items() for k in keys}
    if len(owner) != sum(len(k) for k in targets.values()):
        raise AssertionError("a layout is a target of two splits")
    for seed in range(*seed_range):
        if seed in excluded:
            continue
        sim.reset(seed)
        key = layout_key(sim)
        if key in owner:
            pools[owner[key]][key].append(seed)
    return pools


def round_robin(pool: dict[str, list[int]]):
    """Seeds in round-robin order over layouts (sorted by key), each seed used once."""
    queues = [list(pool[k]) for k in sorted(pool)]
    while any(queues):
        for q in queues:
            if q:
                yield q.pop(0)


def collect_split(env: AgentEnv, sim: MiniGridSim, pool: dict[str, list[int]], target_labels: int, discount: float,
                  max_prefix: int, max_steps: int, rng: np.random.Generator) -> list[Trajectory]:
    """Episodes in round-robin order until the added labels reach `target_labels`."""
    factory = lambda: PrefixedExpertPolicy(sim, PoseGraph(sim, discount), int(rng.integers(max_prefix + 1)), rng)  # noqa: E731
    out, labels = [], 0
    for seed in round_robin(pool):
        if labels >= target_labels:
            break
        t = collect_trajectory(env, factory, seed, len(out), max_steps, "expert")
        out.append(t)
        labels += num_labels(t)
    if labels < target_labels:
        raise ValueError(f"seed pool exhausted at {labels}/{target_labels} labels; enlarge value_labels.seed_range")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    vl = require(config, "value_labels")
    sim = make_minigrid_sim(config)
    base_root = Path(require(config, "data.root")) / vl["base_dataset_id"]
    base = {s: load_trajectories(base_root / f"{s}.npz")[0] for s in (*SPLITS, "test")}
    lo, hi = vl["seed_range"]
    if lo < int(require(config, "data.layout_seed_range")[1]):
        raise ValueError("value_labels.seed_range must lie above the core-suite layout_seed_range (fresh seeds)")
    targets, base_counts = {}, {}
    for s in SPLITS:
        targets[s], base_counts[s] = labelled_layouts(sim, base[s])
    test_keys = set()
    for t in base["test"]:
        sim.reset(t.env_seed)
        test_keys.add(layout_key(sim))
    if test_keys & (targets["train"] | targets["val"]):
        raise AssertionError("base splits share a layout with the test split")
    used = {t.env_seed for ts in base.values() for t in ts}
    pools = seed_pools(sim, (lo, hi), targets, used)
    rng = np.random.default_rng(int(vl["collection_seed"]))
    env = AgentEnv(sim)
    out_root = Path(require(config, "data.root")) / vl["dataset_id"]
    for s in SPLITS:
        empty = [k for k, seeds in pools[s].items() if not seeds]
        if empty:
            raise ValueError(f"{s}: {len(empty)} labelled layouts have no fresh seed in {vl['seed_range']}")
        target = int(vl["max_multiplier"]) * base_counts[s]
        trajectories = collect_split(env, sim, pools[s], target, float(require(config, "task.discount")),
                                     int(require(config, "data.expert_random_prefix_max")),
                                     int(require(config, "data.max_episode_steps")), rng)
        save_trajectories(out_root / f"{s}.npz", trajectories, metadata={
            **collect_run_metadata(argv), "split": s, "config": config, "base_label_count": base_counts[s],
            "num_layouts": len(targets[s]), "added_labels": sum(num_labels(t) for t in trajectories),
            "seeds_available": sum(len(v) for v in pools[s].values())})
        print(f"{s}: {len(trajectories)} episodes, {sum(t.num_steps for t in trajectories)} transitions, "
              f"{sum(num_labels(t) for t in trajectories)} labels (base {base_counts[s]}), layouts {len(targets[s])}")


if __name__ == "__main__":
    main()
