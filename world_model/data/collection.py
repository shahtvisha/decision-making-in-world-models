"""Trajectory collection through the agent-facing interface.

Collection goes through `AgentEnv`, so stored data cannot contain privileged
information.

The behavior policy is an open methodological decision. A uniform random
policy is provided for testing and as a candidate, but random walks cover
mazes poorly: states far from the start are rarely visited, so the dynamics
model may be untrained exactly where planning needs it. That changes what
the prediction error means.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from world_model.data.trajectory import Trajectory
from world_model.envs.interface import AgentEnv

BehaviorPolicy = Callable[[np.ndarray], int]


def uniform_random_policy(action_ids: Sequence[int], rng: np.random.Generator) -> BehaviorPolicy:
    """Policy that ignores the observation and samples uniformly from `action_ids`."""
    ids = np.asarray(action_ids, dtype=np.int64)
    if ids.size == 0:
        raise ValueError("action_ids is empty")
    return lambda _observation: int(rng.choice(ids))


def collect_trajectory(
    env: AgentEnv, policy: BehaviorPolicy, env_seed: int, episode_id: int, max_steps: int
) -> Trajectory:
    """Run one episode until termination, truncation, or `max_steps`.

    An episode stopped by `max_steps` is recorded as truncated.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    observations = [env.reset(env_seed)]
    actions: list[int] = []
    terminated = truncated = False
    while len(actions) < max_steps:
        action = policy(observations[-1])
        step = env.step(action)
        actions.append(action)
        observations.append(step.observation)
        terminated, truncated = step.terminated, step.truncated
        if terminated or truncated:
            break
    else:
        truncated = True
    return Trajectory(
        observations=np.stack(observations),
        actions=np.asarray(actions, dtype=np.int64),
        episode_id=episode_id,
        env_seed=env_seed,
        terminated=terminated,
        truncated=truncated,
    )


def collect_dataset(config: dict[str, Any]) -> None:
    """Config-driven collection entry point (scripts/collect_data.py).

    Not implemented: it needs an environment adapter, a behavior policy, and
    a seed allocation across splits. None of these is decided yet.
    """
    raise NotImplementedError(
        "Data collection is not implemented yet: environment adapter, behavior policy, "
        "and seed/split allocation are undecided. See research_log.md."
    )
