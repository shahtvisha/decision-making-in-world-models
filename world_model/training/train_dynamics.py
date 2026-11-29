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

import torch
from torch import nn

from world_model.data.dataset import ContextWindowDataset
from world_model.data.trajectory import Trajectory
from world_model.models.dynamics import rollout_with_context
from world_model.training.loop import fit, make_loader
from world_model.utils.logging import MetricsWriter


def rollout_loss(dynamics: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """ContextWindowDataset batch -> mean squared error over the K predicted steps."""
    predicted = rollout_with_context(dynamics, batch["context"].float(), batch["past_actions"], batch["actions"])
    return torch.nn.functional.mse_loss(predicted, batch["targets"].float())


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
) -> dict[str, float]:
    k = getattr(dynamics, "history_length", 1)
    return fit(
        dynamics,
        lambda batch: rollout_loss(dynamics, batch),
        make_loader(ContextWindowDataset(train, k, rollout_steps), batch_size, shuffle=True, seed=seed),
        make_loader(ContextWindowDataset(val, k, rollout_steps), batch_size, shuffle=False, seed=seed),
        epochs, learning_rate, writer, tag="dynamics", weight_decay=weight_decay, patience=patience,
    )
