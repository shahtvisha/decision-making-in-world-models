"""Closed-loop evaluation harness.

The harness owns the privileged simulator. The agent receives only copies of
the goal image and the current observation, and returns an action. Rewards,
success, and per-step regret are computed by the harness from simulator
state the agent never sees.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from world_model.envs.privileged import Simulator


class Agent(Protocol):
    def reset(self, goal_observation: np.ndarray | None) -> None: ...

    def act(self, observation: np.ndarray) -> int: ...


# (simulator at the current state, agent after choosing, chosen action) ->
# named per-step metrics, e.g. {"regret": ..., "kendall_tau": ...}. Called
# before the action is executed. The harness snapshots and restores the
# simulator around the call, so the function may roll it out freely. The
# agent is passed so that planner internals (e.g. `MPCAgent.last_plan.scores`)
# can be compared with oracle values. Information flows agent -> evaluation
# only.
StepMetricsFn = Callable[[Simulator, Agent, int], dict[str, float]]


@dataclass
class EpisodeRecord:
    env_seed: int
    success: bool
    episode_return: float  # undiscounted sum of simulator rewards
    length: int
    terminated: bool
    truncated: bool  # includes being cut off by the harness's max_steps
    step_metrics: list[dict[str, float]] | None  # one dict per step; None when no metrics function was given
    metadata: dict[str, Any] = field(default_factory=dict)  # e.g. horizon, difficulty, model id

    @property
    def cumulative_regret(self) -> float:
        """Sum of the per-step "regret" metric over visited states (NaN if not recorded).

        Note: this is measured along the agent's *own* trajectory, so two
        agents' cumulative regrets are sums over different state
        distributions.
        """
        if self.step_metrics is None or any("regret" not in m for m in self.step_metrics):
            return math.nan
        return float(sum(m["regret"] for m in self.step_metrics))


def run_episode(
    sim: Simulator,
    agent: Agent,
    env_seed: int,
    max_steps: int,
    step_metrics: StepMetricsFn | None = None,
    metadata: dict[str, Any] | None = None,
    goal_image: bool = False,
    observation_fn: Callable[[Simulator], np.ndarray] | None = None,
) -> EpisodeRecord:
    """Run one closed-loop episode and record outcome metrics.

    `goal_image=True` hands the agent `sim.goal_observation()`. That is needed
    only for goal-image objectives; task-reward agents receive None.
    `observation_fn` replaces `sim.observe` as the agent's input (e.g. the
    symbolic egocentric view for the reference agent).
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    sim.reset(env_seed)
    agent.reset(np.array(sim.goal_observation(), copy=True) if goal_image else None)
    total_reward = 0.0
    records: list[dict[str, float]] | None = [] if step_metrics is not None else None
    terminated = truncated = False
    length = 0
    while length < max_steps:
        observation = sim.observe() if observation_fn is None else observation_fn(sim)
        action = int(agent.act(np.array(observation, copy=True)))
        if not 0 <= action < sim.num_actions:
            raise ValueError(f"agent returned invalid action {action}")
        if step_metrics is not None:
            snapshot = sim.snapshot()
            records.append(dict(step_metrics(sim, agent, action)))
            sim.restore(snapshot)
        reward, terminated, truncated = sim.step(action)
        total_reward += reward
        length += 1
        if terminated or truncated:
            break
    else:
        truncated = True
    return EpisodeRecord(
        env_seed=env_seed,
        success=bool(sim.is_success()),
        episode_return=total_reward,
        length=length,
        terminated=bool(terminated),
        truncated=bool(truncated),
        step_metrics=records,
        metadata=dict(metadata or {}),
    )

