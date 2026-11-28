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
