"""Dynamics training on cached (frozen-encoder) features.

Loss: the mean over k = 1..K of the MSE between the autoregressive prediction
z_hat_k = rollout(z_0, a_{0:K})[k] and the encoded true observation z_k.
K = `training.dynamics.rollout_steps`. K = 1 is one-step teacher forcing,
the DINO-WM-style squared-L2 latent loss (Zhou et al. 2025, Eq. 1). K > 1
trains through the model's own predictions, which changes multi-step error
(see the planning-horizon experiment). The loss choice is a controlled
variable, not a detail.

Must not import `world_model.evaluation` or `world_model.envs.privileged`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from world_model.data.dataset import ContextWindowDataset
from world_model.data.trajectory import Trajectory
from world_model.models.dynamics import rollout_with_context
from world_model.training.loop import FixedLengthLoader, fit, make_loader
from world_model.utils.logging import MetricsWriter


def rollout_loss(dynamics: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """ContextWindowDataset batch -> mean squared error over the K predicted steps."""
    predicted = rollout_with_context(dynamics, batch["context"].float(), batch["past_actions"], batch["actions"])
    return torch.nn.functional.mse_loss(predicted, batch["targets"].float())


def blocked_forward_steps(trajectory: Trajectory, forward_action: int) -> np.ndarray:
    """(T,) bool: forward actions after which the observation is unchanged (a move blocked by a wall).

    Agent-visible: uses only the stored actions and observations. For a deterministic encoder an unchanged
    frame gives an identical feature vector, so this works on cached features as on raw frames.
    """
    same = np.all(trajectory.observations[1:] == trajectory.observations[:-1],
                  axis=tuple(range(1, trajectory.observations.ndim)))
    return (trajectory.actions == forward_action) & same


class BlockedFlagWindows(ContextWindowDataset):
    """`ContextWindowDataset` whose items also carry `blocked` (K,) bool for the K predicted steps."""

    def __init__(self, trajectories: Sequence[Trajectory], history_length: int, rollout_steps: int,
                 forward_action: int) -> None:
        super().__init__(trajectories, history_length, rollout_steps)
        self._blocked = [blocked_forward_steps(t, forward_action) for t in self.trajectories]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = super().__getitem__(i)
        episode, t = self._index[i]
        item["blocked"] = torch.from_numpy(self._blocked[episode][t : t + self.horizon].copy())
        return item

    def window_has_blocked(self) -> np.ndarray:
        return np.array([self._blocked[e][t : t + self.horizon].any() for e, t in self._index])


def weighted_rollout_loss(dynamics: nn.Module, batch: dict[str, torch.Tensor], step_weight: float) -> torch.Tensor:
    """mean(w * squared error) over (B, K, D), with w = step_weight on blocked-forward steps and 1 elsewhere.

    With step_weight == 1 this equals `rollout_loss`. The target of a blocked step is z_{t+1} = z_t, so the
    weight adds pressure on the self-transition without changing any target.
    """
    predicted = rollout_with_context(dynamics, batch["context"].float(), batch["past_actions"], batch["actions"])
    w = torch.where(batch["blocked"], step_weight, 1.0).to(predicted.dtype).unsqueeze(-1)
    return torch.mean(w * (predicted - batch["targets"].float()) ** 2)


def train_dynamics(
    dynamics: nn.Module,
    train: Sequence[Trajectory],
    val: Sequence[Trajectory],
    rollout_steps: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    writer: MetricsWriter,
    patience: int | None = None,
    blocked_window_weight: float = 1.0,
    blocked_step_weight: float = 1.0,
    forward_action: int | None = None,
    batches_per_epoch: int | None = None,
) -> dict[str, float]:
    """Train on K-step rollouts. With both blocked weights 1 this is exactly the core-suite training.

    blocked_window_weight: sampling weight of windows that contain a blocked-forward step (with replacement,
        epoch size unchanged). blocked_step_weight: loss weight of blocked-forward steps. Validation and early
        stopping always use the unweighted `rollout_loss` on uniformly ordered validation windows.
    batches_per_epoch: if set, every epoch is exactly this many optimizer updates (cycling through reshuffled
        passes), so the update budget, validation schedule and patience can be matched across rollout horizons
        whose window counts differ (docs/dynamics_k8_spec.md). None keeps one pass per epoch.
    """
    k = getattr(dynamics, "history_length", 1)
    if blocked_window_weight == 1.0 and blocked_step_weight == 1.0:
        train_loader = make_loader(ContextWindowDataset(train, k, rollout_steps), batch_size, shuffle=True, seed=seed)
        return fit(
            dynamics,
            lambda batch: rollout_loss(dynamics, batch),
            train_loader if batches_per_epoch is None else FixedLengthLoader(train_loader, batches_per_epoch),
            make_loader(ContextWindowDataset(val, k, rollout_steps), batch_size, shuffle=False, seed=seed),
            epochs, learning_rate, writer, tag="dynamics", weight_decay=weight_decay, patience=patience,
        )
    if batches_per_epoch is not None:
        raise NotImplementedError("batches_per_epoch is only supported for unweighted training")
    if forward_action is None:
        raise ValueError("forward_action is required for blocked-transition weighting")
    if blocked_window_weight <= 0 or blocked_step_weight <= 0:
        raise ValueError(f"weights must be positive, got {blocked_window_weight}, {blocked_step_weight}")
    train_set = BlockedFlagWindows(train, k, rollout_steps, forward_action)
    generator = torch.Generator().manual_seed(seed)
    if blocked_window_weight != 1.0:
        weights = np.where(train_set.window_has_blocked(), blocked_window_weight, 1.0)
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(train_set),
                                                         replacement=True, generator=generator)
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = make_loader(train_set, batch_size, shuffle=True, seed=seed)
    return fit(
        dynamics,
        lambda batch: weighted_rollout_loss(dynamics, batch, blocked_step_weight),
        train_loader,
        make_loader(ContextWindowDataset(val, k, rollout_steps), batch_size, shuffle=False, seed=seed),
        epochs, learning_rate, writer, tag="dynamics", weight_decay=weight_decay, patience=patience,
        val_loss_fn=lambda batch: rollout_loss(dynamics, batch),
    )
