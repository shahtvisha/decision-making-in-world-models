"""Action-conditioned latent dynamics: z_hat_{t+1} = f_theta(z_t, a_t).

Contract for every dynamics module
----------------------------------
`forward(z, actions)` with z: (B, *feature_shape) float and actions: (B,)
int64 action indices returns z_hat_next: (B, *feature_shape). Single-step
and batched prediction are the same call. Multi-step prediction is
`rollout`, which applies the module autoregressively and therefore works for
any module that satisfies this contract.

`MLPDynamics` is a *provisional* baseline. It is the simplest predictor that
exercises the interfaces, not a final choice. It only supports vector
features (B, D): flattening patch tokens (e.g. 256 x 384 features) into an
MLP would be very large and would throw away spatial structure. If we adopt
patch tokens, the predictor must change (DINO-WM uses a ViT predictor with
frame-level causal attention). See research_log.md.

Deviation from DINO-WM: f_theta conditions on a single latent z_t, whereas
DINO-WM conditions on a history of frames. A single-frame predictor is well
posed only if one observation determines the state (e.g. a fully observed
top-down view, including agent orientation). Under partial observability it
would conflate irreducible uncertainty with prediction error.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from world_model.utils.config import require


def _check_actions(actions: torch.Tensor, batch_size: int, num_actions: int) -> None:
    if actions.dtype != torch.int64:
        raise TypeError(f"actions must be int64 indices, got {actions.dtype}")
    if actions.shape != (batch_size,):
        raise ValueError(f"actions must have shape ({batch_size},), got {tuple(actions.shape)}")
    if batch_size and (int(actions.min()) < 0 or int(actions.max()) >= num_actions):
        raise ValueError(f"action indices must lie in [0, {num_actions})")


class MLPDynamics(nn.Module):
    """Provisional MLP predictor on [z_t, onehot(a_t)].

    Actions are one-hot encoded over the full environment action space. This
    is an exact, parameter-free encoding for a small discrete set, so no
    action embedding has to be learned.

    If `predict_residual`, the network outputs delta and the prediction is
    z_t + delta. Otherwise it outputs z_hat_{t+1} directly. Which is better
    is an empirical question and is left to the config.
    """

    def __init__(self, feature_dim: int, num_actions: int, hidden_dims: Sequence[int], predict_residual: bool):
        super().__init__()
        if feature_dim < 1 or num_actions < 1:
            raise ValueError(f"feature_dim and num_actions must be positive, got {feature_dim}, {num_actions}")
        self.feature_dim = feature_dim
        self.num_actions = num_actions
        self.predict_residual = predict_residual
        layers: list[nn.Module] = []
        in_dim = feature_dim + num_actions
        for width in hidden_dims:
            layers += [nn.Linear(in_dim, width), nn.ReLU()]
            in_dim = width
        layers.append(nn.Linear(in_dim, feature_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z: (B, D) float, actions: (B,) int64 -> (B, D)."""
        if z.ndim != 2 or z.shape[1] != self.feature_dim:
            raise ValueError(f"expected z of shape (B, {self.feature_dim}), got {tuple(z.shape)}")
        _check_actions(actions, z.shape[0], self.num_actions)
        action_onehot = F.one_hot(actions, self.num_actions).to(z.dtype)
        out = self.net(torch.cat([z, action_onehot], dim=-1))
        return z + out if self.predict_residual else out


def rollout(dynamics: nn.Module, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Autoregressive multi-step prediction.

    Implements z_hat_1 = f(z_0, a_0) and z_hat_{k+1} = f(z_hat_k, a_k): the
    model's own predictions are fed back, with no ground-truth observations
    after z_0. Errors therefore compound with k, which is the quantity the
    per-horizon prediction metrics measure.

    Args:
        z0: (B, *feature_shape) encoded current observation.
        actions: (B, H) int64 action sequence, H >= 1.

    Returns:
        (B, H, *feature_shape): predictions for steps 1..H (z0 not included).
    """
    if actions.ndim != 2 or actions.shape[0] != z0.shape[0]:
        raise ValueError(f"actions must be (B={z0.shape[0]}, H), got {tuple(actions.shape)}")
    if actions.shape[1] < 1:
        raise ValueError("rollout needs at least one action")
    predictions = []
    z = z0
    for k in range(actions.shape[1]):
        z = dynamics(z, actions[:, k])
        predictions.append(z)
    return torch.stack(predictions, dim=1)


def build_dynamics(config: dict[str, Any], feature_dim: int, num_actions: int) -> nn.Module:
    """Construct the dynamics model named by `dynamics.name`."""
    name = require(config, "dynamics.name")
    if name == "mlp":
        return MLPDynamics(
            feature_dim=feature_dim,
            num_actions=num_actions,
            hidden_dims=require(config, "dynamics.hidden_dims"),
            predict_residual=require(config, "dynamics.predict_residual"),
        )
    raise ValueError(f"unknown dynamics.name {name!r}")
