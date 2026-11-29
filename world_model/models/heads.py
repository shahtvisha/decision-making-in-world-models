"""Termination and value heads on latent features.

Together with the task reward spec, these define the planner's task
objective (`planning.objectives.TaskObjective`). They are trained once per
encoder, on encoded *true* observations, and shared by every dynamics model.
Differences between dynamics models are then not confounded with
differences in what the planner optimizes.

* TerminationHead: logit of P(the transition (z_t, a_t) ends the episode at the goal).
  In SimpleCrossing the only termination is reaching the goal.
* ValueHead: V_hat(z) approximating the expected discounted return-to-go.
  It is trained on Monte Carlo returns of terminated expert episodes. For
  an optimal expert in a deterministic environment these equal V*(s), and
  under partial observability the regression learns E[V*(s) | o].
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from world_model.models.mlp import build_mlp


class TerminationHead(nn.Module):
    def __init__(self, feature_dim: int, num_actions: int, hidden_dims: Sequence[int]) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.net = build_mlp(feature_dim + num_actions, hidden_dims, 1)

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z: (B, D), actions: (B,) int64 -> logits (B,)."""
        onehot = F.one_hot(actions, self.num_actions).to(z.dtype)
        return self.net(torch.cat([z, onehot], dim=-1)).squeeze(-1)


class ValueHead(nn.Module):
    def __init__(self, feature_dim: int, hidden_dims: Sequence[int]) -> None:
        super().__init__()
        self.net = build_mlp(feature_dim, hidden_dims, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, D) -> (B,)."""
        return self.net(z).squeeze(-1)
