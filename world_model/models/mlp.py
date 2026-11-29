"""Plain MLP builder shared by the dynamics model and the heads."""

from __future__ import annotations

from collections.abc import Sequence

from torch import nn


def build_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int) -> nn.Sequential:
    """Linear-ReLU blocks followed by a final Linear (no output activation)."""
    layers: list[nn.Module] = []
    for width in hidden_dims:
        layers += [nn.Linear(in_dim, width), nn.ReLU()]
        in_dim = width
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)
