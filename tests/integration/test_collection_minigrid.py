"""Data collection on MiniGrid: layout-disjoint splits, budgets, agent-only content."""

import numpy as np
import pytest

pytest.importorskip("minigrid")

from scripts.collect_data import main as collect_main  # noqa: E402
from world_model.data.trajectory import load_trajectories  # noqa: E402
from world_model.envs.minigrid import (  # noqa: E402
    MiniGridSim,
    TaskReward,
    allocate_layout_seeds,
    layout_key,
    replay_poses,
)


def test_layout_allocation_is_disjoint_by_content():
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N1-v0", "egocentric", 8, TaskReward(1.0, 0.01))
    splits = allocate_layout_seeds(sim, (0, 400), {"train": 0.7, "val": 0.15, "test": 0.15}, split_seed=0)
    layouts = {}
    for name, seeds in splits.items():
        keys = set()
        for seed in seeds:
            sim.reset(seed)
            keys.add(layout_key(sim))
        layouts[name] = keys
    assert not (layouts["train"] & layouts["test"]) and not (layouts["train"] & layouts["val"])
    assert sum(len(s) for s in splits.values()) == 400


def test_collect_script_writes_budgeted_agent_only_splits(tmp_path):
    overrides = [
        f"data.root={tmp_path}", "data.dataset_id=tiny", "data.layout_seed_range=[0, 300]",
        "data.transitions={train: 300, val: 100, test: 100}", "data.max_episode_steps=20",
    ]
    collect_main(overrides)
    train, metadata = load_trajectories(tmp_path / "tiny" / "train.npz")
    counts = metadata["transitions_by_behavior"]
    assert counts["expert"] >= 150 and counts["random"] >= 150
    assert {t.behavior for t in train} == {"expert", "random"}
    assert all(t.observations.shape[1:] == (56, 56, 3) for t in train)
    expert = [t for t in train if t.behavior == "expert"]
    # The expert reaches the goal unless the 20-step collection cap cuts the episode first.
    assert all((t.terminated and t.rewards[-1] == 1.0) or (t.truncated and t.num_steps == 20) for t in expert)
    assert any(t.terminated for t in expert)
    assert all(0 <= t.value_label_start <= 16 for t in expert) and all(t.value_label_start == -1 for t in train
                                                                      if t.behavior == "random")
    assert len({t.value_label_start for t in expert}) > 1  # prefixes actually vary
    assert len({t.env_seed for t in train}) == len(train)  # every episode has a fresh seed
    assert metadata["git"]["commit"] is not None or "error" in metadata["git"]

    # Privileged poses are recoverable by deterministic replay, and reproduce the stored images.
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "egocentric", 8, TaskReward(1.0, 0.01), randomize_start=True)
    trajectory = train[0]
    poses = replay_poses(sim, trajectory.env_seed, trajectory.actions)
    assert len(poses) == trajectory.num_steps + 1
    sim.reset(trajectory.env_seed)
    np.testing.assert_array_equal(sim.observe(), trajectory.observations[0])
