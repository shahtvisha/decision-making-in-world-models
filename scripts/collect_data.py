"""Collect agent-visible MiniGrid trajectories for every split.

Usage (from the repository root):
    python -m scripts.collect_data --experiment configs/experiments/<name>.yaml [key.path=value ...]

Wiring only. Layout-disjoint seed allocation and the shortest-path expert
are privileged and come from `world_model.envs.minigrid`. The collection
loop (`world_model.data.collection`) sees only the agent interface.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from world_model.data.collection import collect_dataset, uniform_random_policy
from world_model.envs.interface import AgentEnv
from world_model.envs.minigrid import PoseGraph, PrefixedExpertPolicy, allocate_layout_seeds, make_minigrid_sim
from world_model.utils.config import config_from_cli, require
from world_model.utils.reproducibility import collect_run_metadata


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    sim = make_minigrid_sim(config)
    split_seeds = allocate_layout_seeds(
        sim,
        tuple(require(config, "data.layout_seed_range")),
        require(config, "data.split_fractions"),
        int(require(config, "data.split_seed")),
    )
    action_ids = require(config, "environment.action_ids")
    discount = float(require(config, "task.discount"))
    rng = np.random.default_rng(int(require(config, "data.collection_seed")) + 1)
    max_prefix = int(require(config, "data.expert_random_prefix_max"))
    factories = {
        "random": lambda: uniform_random_policy(action_ids, rng),
        "expert": lambda: PrefixedExpertPolicy(sim, PoseGraph(sim, discount), int(rng.integers(max_prefix + 1)), rng),
    }
    paths = collect_dataset(config, AgentEnv(sim), factories, split_seeds, collect_run_metadata(argv))
    for split, path in paths.items():
        print(f"{split}: {path}")


if __name__ == "__main__":
    main()
