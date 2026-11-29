"""Trajectory container and .npz serialization.

A trajectory of T steps stores T+1 observations o_0..o_T, T actions
a_0..a_{T-1}, and T rewards r_0..r_{T-1}, so the transition at step t is
(o_t, a_t, r_t, o_{t+1}). Rewards are agent-visible task feedback;
privileged annotations (poses, oracle values) are never stored here. Storing
whole episodes, rather than independent transition pairs, keeps multi-step
windows available for multi-step training and evaluation.

`observations` may be raw images (T+1, H, W, C) uint8 or precomputed encoder
features (T+1, *F) float. The container does not care which.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, eq=False)  # array fields: generated __eq__ would be ambiguous
class Trajectory:
    """One episode.

    `terminated`/`truncated` describe how the episode ended. `truncated` is
    also set when collection stopped the episode early. `env_seed` identifies
    the layout/task instance and is the unit used to split data
    (see `dataset.split_by_group`).
    """

    observations: np.ndarray  # (T+1, *obs_shape)
    actions: np.ndarray  # (T,) int64
    rewards: np.ndarray  # (T,) float64
    episode_id: int
    env_seed: int
    terminated: bool
    truncated: bool
    behavior: str = "unknown"  # behavior policy that generated the episode, e.g. "random", "expert"
    # First step from which an optimal expert acted until the end of the episode;
    # -1 if never. Monte Carlo returns from here on are V* labels.
    value_label_start: int = -1

    def __post_init__(self) -> None:
        if self.actions.ndim != 1 or not np.issubdtype(self.actions.dtype, np.integer):
            raise ValueError(f"actions must be a 1-D integer array, got {self.actions.dtype} {self.actions.shape}")
        if self.rewards.shape != self.actions.shape:
            raise ValueError(f"need one reward per action, got {self.rewards.shape} and {self.actions.shape}")
        if self.observations.shape[0] != self.actions.shape[0] + 1:
            raise ValueError(
                f"need T+1 observations for T actions, got {self.observations.shape[0]} and {self.actions.shape[0]}"
            )

    @property
    def num_steps(self) -> int:
        return int(self.actions.shape[0])


def save_trajectories(
    path: str | Path, trajectories: Sequence[Trajectory], metadata: dict[str, Any] | None = None
) -> None:
    """Write trajectories (all with the same observation shape and dtype) to one .npz file.

    `metadata` (JSON-serializable) should identify how the data was produced:
    environment, behavior policy, seeds, and the resolved config.
    """
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"trajectory files must end in .npz, got {path}")
    if not trajectories:
        raise ValueError("no trajectories to save")
    obs_shape, obs_dtype = trajectories[0].observations.shape[1:], trajectories[0].observations.dtype
    for traj in trajectories:
        if traj.observations.shape[1:] != obs_shape or traj.observations.dtype != obs_dtype:
            raise ValueError(f"episode {traj.episode_id}: observation shape/dtype differs from the first trajectory")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        observations=np.concatenate([t.observations for t in trajectories]),
        actions=np.concatenate([t.actions.astype(np.int64) for t in trajectories]),
        rewards=np.concatenate([t.rewards.astype(np.float64) for t in trajectories]),
        behaviors=np.array([t.behavior for t in trajectories]),
        value_label_starts=np.array([t.value_label_start for t in trajectories], dtype=np.int64),
        num_steps=np.array([t.num_steps for t in trajectories], dtype=np.int64),
        episode_ids=np.array([t.episode_id for t in trajectories], dtype=np.int64),
        env_seeds=np.array([t.env_seed for t in trajectories], dtype=np.int64),
        terminated=np.array([t.terminated for t in trajectories], dtype=bool),
        truncated=np.array([t.truncated for t in trajectories], dtype=bool),
        metadata_json=np.array(json.dumps(metadata or {})),
    )


def load_trajectories(path: str | Path) -> tuple[list[Trajectory], dict[str, Any]]:
    """Inverse of `save_trajectories`. Returns (trajectories, metadata)."""
    with np.load(path, allow_pickle=False) as data:
        observations, actions, rewards = data["observations"], data["actions"], data["rewards"]
        if "value_label_starts" in data:
            label_starts = data["value_label_starts"]
        else:  # files written before 2026-11-28 (milestone 6): expert episodes had no random prefix
            label_starts = np.where(data["behaviors"] == "expert", 0, -1)
        num_steps = data["num_steps"]
        trajectories = []
        obs_start = act_start = 0
        for i, steps in enumerate(num_steps):
            steps = int(steps)
            trajectories.append(
                Trajectory(
                    observations=observations[obs_start : obs_start + steps + 1],
                    actions=actions[act_start : act_start + steps],
                    rewards=rewards[act_start : act_start + steps],
                    episode_id=int(data["episode_ids"][i]),
                    env_seed=int(data["env_seeds"][i]),
                    terminated=bool(data["terminated"][i]),
                    truncated=bool(data["truncated"][i]),
                    behavior=str(data["behaviors"][i]),
                    value_label_start=int(label_starts[i]),
                )
            )
            obs_start += steps + 1
            act_start += steps
        if obs_start != observations.shape[0] or act_start != actions.shape[0]:
            raise ValueError(f"{path}: array lengths inconsistent with num_steps (corrupt file?)")
        metadata = json.loads(str(data["metadata_json"]))
    return trajectories, metadata
