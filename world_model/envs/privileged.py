"""Privileged simulator contract. Evaluation and oracle code only.

Everything here exposes information the agent must never see: the simulator
state, rewards, task success, and the ability to rewind and branch. The agent
pipeline (`world_model.models`, `.planning`, `.data`, `.training`) must not
import this module; `tests/unit/test_separation.py` enforces that.

A simulator adapter (e.g. for MiniGrid) implements `Simulator` structurally;
no inheritance is required.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Simulator(Protocol):
    """Full-access simulator used by the evaluation harness and oracles.

    Observations are images of shape (H, W, C), dtype uint8. Actions are
    integers in [0, num_actions).
    """

    @property
    def num_actions(self) -> int:
        """Size of the discrete action space."""
        ...

    def reset(self, seed: int) -> None:
        """Start a new episode. `seed` determines the layout, start, and goal,
        and seeds the simulator's internal RNG."""
        ...

    def observe(self) -> np.ndarray:
        """Current visual observation, (H, W, C) uint8."""
        ...

    def step(self, action: int) -> tuple[float, bool, bool]:
        """Apply `action`. Returns (reward, terminated, truncated).

        `terminated` marks a true terminal state (e.g. goal reached).
        `truncated` marks a time-limit cut-off. Stepping after either is an
        error.
        """
        ...

    def snapshot(self) -> Any:
        """Opaque copy of the full simulator state, including step count and
        internal RNG state, sufficient for `restore` to resume exactly."""
        ...

    def restore(self, snapshot: Any, seed: int | None = None) -> None:
        """Return to `snapshot`.

        If `seed` is None, the RNG state stored in the snapshot is restored
        too, so the continuation is bit-identical. If `seed` is given, the
        internal RNG is reseeded instead. Oracles use this to draw
        independent stochastic continuations from the same state; without it,
        repeated rollouts from a snapshot would all be identical copies.
        """
        ...

    def is_success(self) -> bool:
        """Whether the task is currently solved."""
        ...

    def goal_observation(self) -> np.ndarray:
        """Image of the goal configuration, (H, W, C) uint8.

        This is the task specification handed to the agent (as in DINO-WM's
        goal image). How it is rendered is environment-specific and is an
        open design decision; e.g. agent orientation at the goal changes the
        image and therefore the latent goal.
        """
        ...
