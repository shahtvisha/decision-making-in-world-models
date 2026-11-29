"""Leakage-aware splits and multi-step training windows.

Splits are made over *groups* (by default the environment seed, i.e. the
layout/task instance), not over individual transitions. Transitions from the
same episode or layout are highly correlated, so splitting them across train
and test would inflate held-out performance.

Caveat: a seed only identifies a distinct layout if the environment
randomizes layouts. In a fixed-layout environment (e.g. MiniGrid Empty) every
seed has the same map, and a seed split only separates start positions. The
split unit must be chosen per environment; it is an open decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model.data.trajectory import Trajectory


def split_by_group(group_ids: Sequence[int], fractions: Mapping[str, float], seed: int) -> dict[str, np.ndarray]:
    """Assign items to named splits so that every group lands in exactly one split.

    Args:
        group_ids: group of each item (e.g. env_seed of each trajectory).
        fractions: split name -> fraction of *groups* (must sum to 1).
        seed: seed for the group permutation.

    Returns:
        split name -> sorted item indices.

    Raises:
        ValueError: if fractions are invalid or some split would receive no groups.
    """
    if not fractions or any(f <= 0 for f in fractions.values()):
        raise ValueError(f"fractions must be positive, got {dict(fractions)}")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")
    group_ids = np.asarray(group_ids)
    groups = np.random.default_rng(seed).permutation(np.unique(group_ids))
    # Cumulative rounding makes the split sizes add up to len(groups) exactly.
    bounds = np.round(np.cumsum(list(fractions.values())) * len(groups)).astype(int)
    splits: dict[str, np.ndarray] = {}
    start = 0
    for name, end in zip(fractions, bounds, strict=True):
        if end <= start:
            raise ValueError(f"split {name!r} would get no groups ({len(groups)} groups total)")
        splits[name] = np.flatnonzero(np.isin(group_ids, groups[start:end]))
        start = end
    return splits


class WindowDataset(Dataset):
    """Contiguous windows of `window` steps that never cross episode boundaries.

    Item: {"observations": (window+1, *obs_shape), "actions": (window,) int64}.
    window=1 gives plain (o_t, a_t, o_{t+1}) transitions.
    """

    def __init__(self, trajectories: Sequence[Trajectory], window: int) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.trajectories = list(trajectories)
        self.window = window
        self._index = [
            (episode, start)
            for episode, traj in enumerate(self.trajectories)
            for start in range(traj.num_steps - window + 1)
        ]
        if not self._index:
            raise ValueError(f"no trajectory has at least {window} steps")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        episode, start = self._index[i]
        traj = self.trajectories[episode]
        return {
            "observations": torch.from_numpy(np.ascontiguousarray(traj.observations[start : start + self.window + 1])),
            "actions": torch.from_numpy(traj.actions[start : start + self.window].astype(np.int64)),
        }


class ContextWindowDataset(Dataset):
    """Windows with a history context, used for *all* dynamics models.

    Item for start time t (t = 0..T-K):
        context:      (k, *F)  observations o_{t-k+1..t}; indices before 0 repeat o_0
        past_actions: (k-1,)   a_{t-k+1..t-1}; -1 for positions before the episode start
        actions:      (K,)     a_t..a_{t+K-1}
        targets:      (K, *F)  o_{t+1..t+K}
    The set of (episode, t) windows depends only on K, not on k. Current-frame
    (k = 1) and history models are therefore trained and evaluated on exactly
    the same samples.
    """

    def __init__(self, trajectories: Sequence[Trajectory], history_length: int, rollout_steps: int) -> None:
        if history_length < 1 or rollout_steps < 1:
            raise ValueError(f"history_length and rollout_steps must be >= 1, got {history_length}, {rollout_steps}")
        self.trajectories = list(trajectories)
        self.k, self.horizon = history_length, rollout_steps
        self._index = [
            (e, t) for e, traj in enumerate(self.trajectories) for t in range(traj.num_steps - rollout_steps + 1)
        ]
        if not self._index:
            raise ValueError(f"no trajectory has at least {rollout_steps} steps")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        episode, t = self._index[i]
        traj = self.trajectories[episode]
        context_idx = np.maximum(np.arange(t - self.k + 1, t + 1), 0)
        past_idx = np.arange(t - self.k + 1, t)
        past = np.where(past_idx >= 0, traj.actions[np.maximum(past_idx, 0)], -1) if self.k > 1 else np.zeros(0)
        return {
            "context": torch.from_numpy(np.ascontiguousarray(traj.observations[context_idx])),
            "past_actions": torch.from_numpy(past.astype(np.int64)),
            "actions": torch.from_numpy(traj.actions[t : t + self.horizon].astype(np.int64)),
            "targets": torch.from_numpy(np.ascontiguousarray(traj.observations[t + 1 : t + 1 + self.horizon])),
        }
