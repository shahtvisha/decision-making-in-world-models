"""World model = encoder phi + dynamics f_theta.

A thin composition. The encoder and dynamics remain separate modules that
can be tested on their own, and multi-step prediction reuses
`dynamics.rollout` rather than reimplementing it.
"""

from __future__ import annotations

import torch
from torch import nn

from world_model.models.dynamics import rollout
from world_model.models.encoder import freeze_module


class WorldModel(nn.Module):
    """Encode observations and predict future representations.

    If `freeze_encoder`, the encoder's parameters receive no gradients and
    the encoder stays in eval mode even when `.train()` is called on the
    world model. Without that override, `.train()` would silently put a
    frozen encoder back into training-mode behavior (dropout, normalization
    statistics).
    """

    def __init__(self, encoder: nn.Module, dynamics: nn.Module, freeze_encoder: bool) -> None:
        super().__init__()
        self.encoder = freeze_module(encoder) if freeze_encoder else encoder
        self.dynamics = dynamics
        self.freeze_encoder = freeze_encoder

    def train(self, mode: bool = True) -> WorldModel:
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        """(B, H, W, C) uint8 -> (B, *feature_shape)."""
        if self.freeze_encoder:
            with torch.no_grad():
                return self.encoder(observations)
        return self.encoder(observations)

    def predict(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z0: (B, *F), actions: (B, H) int64 -> (B, H, *F). See `dynamics.rollout`."""
        return rollout(self.dynamics, z0, actions)
