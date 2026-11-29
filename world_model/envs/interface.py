"""Agent-facing environment interface.

The agent receives images, the task reward, termination flags, and the size
of the action space. It never receives simulator state (pose, layout),
success flags, or oracle values. `AgentEnv` enforces this by wrapping a
privileged simulator and exposing nothing else.

The reward is agent-visible on purpose. It is ordinary RL feedback, which the
agent needs to learn reward/termination and value models for the shared
task objective. (Decision of 2026-11-28; see research_log.md.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # type-only import: no runtime dependency on privileged code
    from world_model.envs.privileged import Simulator


@dataclass(frozen=True)
class AgentStep:
    """What the agent observes after one action."""

    observation: np.ndarray  # (H, W, C) uint8
    reward: float
    terminated: bool
    truncated: bool


class AgentEnv:
    """Restricted view of a simulator for agents and data collection."""

    def __init__(self, simulator: Simulator) -> None:
        self._simulator = simulator

    @property
    def num_actions(self) -> int:
        return self._simulator.num_actions

    def reset(self, seed: int) -> np.ndarray:
        """Start an episode; returns the first observation (H, W, C) uint8."""
        self._simulator.reset(seed)
        # Copy so the agent cannot alias or mutate simulator buffers.
        return np.array(self._simulator.observe(), copy=True)

    def step(self, action: int) -> AgentStep:
        """Apply `action`."""
        if not 0 <= action < self.num_actions:
            raise ValueError(f"action {action} outside [0, {self.num_actions})")
        reward, terminated, truncated = self._simulator.step(action)
        return AgentStep(
            observation=np.array(self._simulator.observe(), copy=True),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
