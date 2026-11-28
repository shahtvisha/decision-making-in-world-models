"""Agent-facing environment interface.

The agent receives only images, termination flags, and the size of the
action space. It never receives rewards, simulator state, or success flags.
`AgentEnv` enforces this by wrapping a privileged simulator and exposing
nothing else.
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
        """Apply `action`. The reward is deliberately discarded."""
        if not 0 <= action < self.num_actions:
            raise ValueError(f"action {action} outside [0, {self.num_actions})")
        _reward, terminated, truncated = self._simulator.step(action)
        return AgentStep(
            observation=np.array(self._simulator.observe(), copy=True),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
