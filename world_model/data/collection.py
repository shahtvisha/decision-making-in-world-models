"""Trajectory collection through the agent-facing interface.

Collection goes through `AgentEnv`, so stored data cannot contain privileged
information.

Behavior policies are injected as factories, so this module never touches
privileged code. A goal-directed expert reads simulator state, but it is
built by the caller (scripts/collect_data.py with envs.minigrid). The stored
data still contains only agent-visible information.

Random walks cover mazes poorly: states far from the start are rarely
visited, so the dynamics model may be untrained exactly where planning needs
it. Expert trajectories cover goal-directed states. Data conditions are
random, expert, or mixed, at equal transition budgets.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from world_model.data.trajectory import Trajectory, save_trajectories
from world_model.envs.interface import AgentEnv
from world_model.utils.config import get, require

BehaviorPolicy = Callable[[np.ndarray], int]
# Called after env.reset(), so per-episode policies (e.g. an expert built for
# the freshly generated layout) can be constructed. A policy may expose an int
# attribute `value_label_start`: the step from which an optimal expert acts to
# the end of the episode. It is recorded in the trajectory.
PolicyFactory = Callable[[], BehaviorPolicy]


def uniform_random_policy(action_ids: Sequence[int], rng: np.random.Generator) -> BehaviorPolicy:
    """Policy that ignores the observation and samples uniformly from `action_ids`."""
    ids = np.asarray(action_ids, dtype=np.int64)
    if ids.size == 0:
        raise ValueError("action_ids is empty")
    return lambda _observation: int(rng.choice(ids))


def collect_trajectory(
    env: AgentEnv,
    policy_factory: PolicyFactory,
    env_seed: int,
    episode_id: int,
    max_steps: int,
    behavior: str = "unknown",
) -> Trajectory:
    """Run one episode until termination, truncation, or `max_steps`.

    An episode stopped by `max_steps` is recorded as truncated.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    observations = [env.reset(env_seed)]
    policy = policy_factory()
    actions: list[int] = []
    rewards: list[float] = []
    terminated = truncated = False
    while len(actions) < max_steps:
        action = policy(observations[-1])
        step = env.step(action)
        actions.append(action)
        rewards.append(step.reward)
        observations.append(step.observation)
        terminated, truncated = step.terminated, step.truncated
        if terminated or truncated:
            break
    else:
        truncated = True
    return Trajectory(
        observations=np.stack(observations),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float64),
        episode_id=episode_id,
        env_seed=env_seed,
        terminated=terminated,
        truncated=truncated,
        behavior=behavior,
        value_label_start=int(getattr(policy, "value_label_start", -1)),
    )


def collect_with_budget(
    env: AgentEnv,
    seeds: Iterator[int],
    policy_factory: PolicyFactory,
    behavior: str,
    transition_budget: int,
    max_steps: int,
    first_episode_id: int,
) -> list[Trajectory]:
    """Collect episodes (one fresh seed each) until `transition_budget` transitions.

    Budgets are in transitions, not episodes, so that data conditions with
    different episode lengths (short expert paths vs. long random walks) are
    compared at equal data size. The last episode may overshoot the budget.

    Raises:
        ValueError: if `seeds` runs out before the budget is met.
    """
    trajectories: list[Trajectory] = []
    total = 0
    while total < transition_budget:
        try:
            seed = next(seeds)
        except StopIteration:
            raise ValueError(
                f"ran out of layout seeds after {total}/{transition_budget} transitions; enlarge the seed range"
            ) from None
        trajectory = collect_trajectory(
            env, policy_factory, seed, first_episode_id + len(trajectories), max_steps, behavior
        )
        trajectories.append(trajectory)
        total += trajectory.num_steps
    return trajectories


def behavior_budgets(condition: str, total: int, expert_fraction: float) -> dict[str, int]:
    """Transition budget per behavior policy for a data condition."""
    if condition == "random":
        return {"random": total}
    if condition == "expert":
        return {"expert": total}
    if condition == "mixed":
        if not 0.0 < expert_fraction < 1.0:
            raise ValueError(f"mixed_expert_fraction must be in (0, 1), got {expert_fraction}")
        expert = round(total * expert_fraction)
        return {"expert": expert, "random": total - expert}
    raise ValueError(f"unknown data condition {condition!r} (random | expert | mixed)")


def collect_dataset(
    config: dict[str, Any],
    env: AgentEnv,
    policy_factories: dict[str, PolicyFactory],
    split_seeds: dict[str, list[int]],
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """Collect every split defined by `data.transitions` and save them.

    Writes data/<dataset_id>/<split>.npz. Seeds within a split are shuffled
    (seeded) and never reused across behaviors, so every episode is a
    distinct (layout, start) pair. `split_seeds` must already be
    layout-disjoint (see `envs.minigrid.allocate_layout_seeds`).
    """
    root = Path(require(config, "data.root")) / require(config, "data.dataset_id")
    condition = require(config, "data.condition")
    expert_fraction = float(get(config, "data.mixed_expert_fraction") or 0.0)
    max_steps = int(require(config, "data.max_episode_steps"))
    rng = np.random.default_rng(int(require(config, "data.collection_seed")))
    paths = {}
    for split, budget in require(config, "data.transitions").items():
        seeds = iter(rng.permutation(split_seeds[split]).tolist())
        trajectories: list[Trajectory] = []
        for behavior, behavior_budget in behavior_budgets(condition, int(budget), expert_fraction).items():
            if behavior not in policy_factories:
                raise KeyError(f"no policy factory for behavior {behavior!r}")
            trajectories += collect_with_budget(
                env, seeds, policy_factories[behavior], behavior, behavior_budget, max_steps, len(trajectories)
            )
        paths[split] = root / f"{split}.npz"
        counts = {b: sum(t.num_steps for t in trajectories if t.behavior == b) for b in policy_factories}
        save_trajectories(
            paths[split],
            trajectories,
            metadata={**metadata, "split": split, "transitions_by_behavior": counts, "config": config},
        )
    return paths
