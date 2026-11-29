"""Goal-conditioned objectives that score predicted latent trajectories.

Convention: an objective maps
    z_start:   (*F)        latent of the current observation (the state before action 0)
    predicted: (N, H, *F)  latent predictions for steps 1..H of N candidates
    actions:   (N, H)      the candidate action sequences
    goal:      (*F) | None encoded goal image, if the objective uses one
to scores (N,), where **higher is better**.

* `TaskObjective` (primary, shared across models): the expected discounted
  task return under the model's own termination predictions, plus a learned
  terminal value. It uses the same reward, step cost, and discount as the
  oracles (config section `task`).
* `negative_terminal_squared_distance`: DINO-WM-style goal-image distance.
  It is kept for the objective-sensitivity study only. Latent distance is not
  guaranteed to track task progress, and terminal-only scoring is indifferent
  to delay (see research_log.md).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from world_model.models.heads import TerminationHead, ValueHead
from world_model.utils.config import require

Objective = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, "torch.Tensor | None"], torch.Tensor]


class TaskObjective:
    """J(c) = sum_{k<H} gamma^k A_k [p_k R + (1 - p_k)(-c)] + gamma^H A_H V_hat(z_hat_H).

    p_k = sigmoid(termination(z_k, a_k)) with z_0 = z_start and z_k = z_hat_k,
    and A_0 = 1, A_{k+1} = A_k (1 - p_k) is the predicted probability that the
    episode is still running. With p in {0, 1} and V_hat = V*, this is exactly
    the planning-aligned oracle G_sim (`envs.minigrid.PoseGraph.sequence_values`)
    evaluated on true states. Tests check this equivalence.
    """

    def __init__(
        self,
        termination: TerminationHead,
        value: ValueHead,
        goal_reward: float,
        step_cost: float,
        discount: float,
    ) -> None:
        self.termination = termination.eval()
        self.value = value.eval()
        self.goal_reward = goal_reward
        self.step_cost = step_cost
        self.discount = discount

    def __call__(
        self, z_start: torch.Tensor, predicted: torch.Tensor, actions: torch.Tensor, goal: torch.Tensor | None = None
    ) -> torch.Tensor:
        num, horizon = actions.shape
        if predicted.shape[:2] != (num, horizon) or predicted.shape[2:] != z_start.shape:
            raise ValueError(f"shape mismatch: predicted {tuple(predicted.shape)}, z_start {tuple(z_start.shape)}")
        # Latent *before* each action: z_0 = z_start, then the model's predictions.
        before = torch.cat([z_start.expand(num, *z_start.shape).unsqueeze(1), predicted[:, :-1]], dim=1)
        p_end = torch.sigmoid(self.termination(before.flatten(0, 1), actions.flatten())).view(num, horizon)
        alive = torch.cumprod(torch.cat([torch.ones_like(p_end[:, :1]), 1.0 - p_end[:, :-1]], dim=1), dim=1)
        step_reward = p_end * self.goal_reward - (1.0 - p_end) * self.step_cost
        weights = self.discount ** torch.arange(horizon, dtype=predicted.dtype, device=predicted.device)
        alive_end = alive[:, -1] * (1.0 - p_end[:, -1])
        terminal = self.discount**horizon * alive_end * self.value(predicted[:, -1])
        return (weights * alive * step_reward).sum(dim=1) + terminal


def negative_terminal_squared_distance(
    z_start: torch.Tensor | None, predicted: torch.Tensor, actions: torch.Tensor | None, goal: torch.Tensor | None
) -> torch.Tensor:
    """Score = -||z_hat_H - z_g||^2 (sum over all feature dims).

    This is the negated DINO-WM planning cost C = ||z_hat_T - z_g||^2
    (Zhou et al. 2025, Eq. 4): only the final predicted step counts.
    Consequence: the objective cannot tell apart sequences that end in the
    same latent, e.g. one that reaches the goal early and stays there and
    one that wanders off and comes back by step H.
    """
    if goal is None:
        raise ValueError("the goal-distance objective needs a goal image (top-down observations only)")
    if predicted.ndim < 3:
        raise ValueError(f"predicted must be (N, H, *F), got {tuple(predicted.shape)}")
    if predicted.shape[2:] != goal.shape:
        raise ValueError(f"feature shapes differ: predicted {tuple(predicted.shape[2:])}, goal {tuple(goal.shape)}")
    diff = predicted[:, -1] - goal
    return -diff.pow(2).flatten(start_dim=1).sum(dim=1)


def build_objective(
    config: dict[str, Any], termination: TerminationHead | None = None, value: ValueHead | None = None
) -> Objective:
    name = require(config, "planning.objective")
    if name == "neg_terminal_sq_l2":
        return negative_terminal_squared_distance
    if name == "task":
        if termination is None or value is None:
            raise ValueError("the task objective needs trained termination and value heads")
        return TaskObjective(
            termination,
            value,
            goal_reward=float(require(config, "task.goal_reward")),
            step_cost=float(require(config, "task.step_cost")),
            discount=float(require(config, "task.discount")),
        )
    raise ValueError(f"unknown planning.objective {name!r}")
