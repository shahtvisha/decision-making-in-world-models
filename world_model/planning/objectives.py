"""Goal-conditioned objectives that score predicted latent trajectories.

Convention: an objective maps
    predicted: (N, H, *F)  latent predictions for steps 1..H of N candidates
    goal:      (*F)        encoded goal image
to scores (N,), where **higher is better**.

Only one candidate objective exists so far. It is *not* the project's chosen
objective. Latent distance to a goal image is not guaranteed to track task
progress: in a maze, two positions can be close in feature space but far
apart along the path, and agent orientation changes the image without
changing progress. Whether this objective is adequate is exactly what the
simulator-latent oracle (`evaluation.oracle.simulate_observations`) can
measure, separately from dynamics error.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from world_model.utils.config import require

Objective = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def negative_terminal_squared_distance(predicted: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Score = -||z_hat_H - z_g||^2 (sum over all feature dims).

    This is the negated DINO-WM planning cost C = ||z_hat_T - z_g||^2
    (Zhou et al. 2025, Eq. 4): only the final predicted step counts.
    Consequence: the objective cannot tell apart sequences that end in the
    same latent, e.g. one that reaches the goal early and stays there and
    one that wanders off and comes back by step H.
    """
    if predicted.ndim < 3:
        raise ValueError(f"predicted must be (N, H, *F), got {tuple(predicted.shape)}")
    if predicted.shape[2:] != goal.shape:
        raise ValueError(f"feature shapes differ: predicted {tuple(predicted.shape[2:])}, goal {tuple(goal.shape)}")
    diff = predicted[:, -1] - goal
    return -diff.pow(2).flatten(start_dim=1).sum(dim=1)


def build_objective(config: dict[str, Any]) -> Objective:
    name = require(config, "planning.objective")
    if name == "neg_terminal_sq_l2":
        return negative_terminal_squared_distance
    raise ValueError(f"unknown planning.objective {name!r}")
