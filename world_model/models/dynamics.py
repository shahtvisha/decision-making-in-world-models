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

from world_model.models.mlp import build_mlp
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
        self.net = build_mlp(feature_dim + num_actions, hidden_dims, feature_dim)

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


def onehot_with_padding(actions: torch.Tensor, num_actions: int, dtype: torch.dtype) -> torch.Tensor:
    """One-hot encode int64 actions; index -1 (padding before the episode start) maps to all zeros."""
    valid = (actions >= 0).unsqueeze(-1)
    return F.one_hot(actions.clamp_min(0), num_actions).to(dtype) * valid


class HistoryMLPDynamics(nn.Module):
    """Provisional history model: z_hat_{t+1} = f(z_{t-k+1..t}, a_{t-k+1..t-1}, a_t).

    The input is the concatenation of the last k latents, the k-1 previous
    actions (one-hot, zeros for padding before the episode start), and the
    current action. Missing frames before the episode start are filled by
    repeating the first frame. With `predict_residual` the output is z_t + delta.
    """

    def __init__(self, feature_dim: int, num_actions: int, history_length: int, hidden_dims: Sequence[int],
                 predict_residual: bool) -> None:
        super().__init__()
        if history_length < 2:
            raise ValueError("use MLPDynamics for history_length 1")
        self.feature_dim, self.num_actions, self.history_length = feature_dim, num_actions, history_length
        self.predict_residual = predict_residual
        in_dim = history_length * feature_dim + history_length * num_actions
        self.net = build_mlp(in_dim, hidden_dims, feature_dim)

    def forward(self, context: torch.Tensor, past_actions: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """context: (B, k, D), past_actions: (B, k-1) int64 (-1 = padding), actions: (B,) -> (B, D)."""
        batch, k = context.shape[0], self.history_length
        if context.shape[1:] != (k, self.feature_dim) or past_actions.shape != (batch, k - 1):
            raise ValueError(f"bad context shapes {tuple(context.shape)}, {tuple(past_actions.shape)}")
        _check_actions(actions, batch, self.num_actions)
        all_actions = torch.cat([past_actions, actions.unsqueeze(1)], dim=1)
        inputs = torch.cat([context.flatten(1), onehot_with_padding(all_actions, self.num_actions, context.dtype)
                            .flatten(1)], dim=-1)
        out = self.net(inputs)
        return context[:, -1] + out if self.predict_residual else out


def rollout_with_context(
    dynamics: nn.Module, context: torch.Tensor, past_actions: torch.Tensor, actions: torch.Tensor
) -> torch.Tensor:
    """Autoregressive rollout for current-frame (k = 1) and history (k > 1) models.

    Args:
        context: (B, k, D) the last k latents (z_t last); past_actions: (B, k-1) int64.
        actions: (B, H) actions a_t..a_{t+H-1}.

    Returns:
        (B, H, D) predictions for steps t+1..t+H. Predicted latents and the
        planned actions are shifted into the context, so no ground truth is
        used after time t.
    """
    k = getattr(dynamics, "history_length", 1)
    if context.ndim != 3 or context.shape[1] != k:
        raise ValueError(f"context must be (B, {k}, D), got {tuple(context.shape)}")
    if k == 1:
        return rollout(dynamics, context[:, -1], actions)
    if actions.ndim != 2 or actions.shape[1] < 1:
        raise ValueError(f"actions must be (B, H>=1), got {tuple(actions.shape)}")
    predictions = []
    for step in range(actions.shape[1]):
        z = dynamics(context, past_actions, actions[:, step])
        predictions.append(z)
        context = torch.cat([context[:, 1:], z.unsqueeze(1)], dim=1)
        past_actions = torch.cat([past_actions[:, 1:], actions[:, step : step + 1]], dim=1)
    return torch.stack(predictions, dim=1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def matched_hidden_width(target: int, in_dim: int, out_dim: int, depth: int) -> int:
    """Width w of a depth-`depth` MLP (in -> w x depth -> out) whose parameter count is closest to `target`."""
    def params(w: int) -> int:
        return in_dim * w + w + (depth - 1) * (w * w + w) + w * out_dim + out_dim
    return min(range(1, 4097), key=lambda w: abs(params(w) - target))


def build_dynamics(config: dict[str, Any], feature_dim: int, num_actions: int) -> nn.Module:
    """Construct the dynamics model named by `dynamics.name`.

    With `dynamics.history_length` k > 1 and `dynamics.match_capacity`, the
    history model's hidden widths are chosen so that its parameter count
    matches the k = 1 model with `dynamics.hidden_dims` (closest width,
    uniform across layers). The comparison then isolates the input, not
    capacity.
    """
    name = require(config, "dynamics.name")
    if name != "mlp":
        raise ValueError(f"unknown dynamics.name {name!r}")
    hidden = list(require(config, "dynamics.hidden_dims"))
    residual = require(config, "dynamics.predict_residual")
    k = int(require(config, "dynamics.history_length"))
    if k == 1:
        return MLPDynamics(feature_dim, num_actions, hidden, residual)
    if require(config, "dynamics.match_capacity"):
        target = count_parameters(MLPDynamics(feature_dim, num_actions, hidden, residual))
        width = matched_hidden_width(target, k * (feature_dim + num_actions), feature_dim, len(hidden))
        hidden = [width] * len(hidden)
    return HistoryMLPDynamics(feature_dim, num_actions, k, hidden, residual)
