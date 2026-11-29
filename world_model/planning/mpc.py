"""Receding-horizon MPC over discrete action sequences.

At every environment step:
  1. encode the current observation: z_t = phi(o_t);
  2. generate a candidate set C of action sequences of length H;
  3. predict z_hat_{t+1..t+H} for every candidate with the learned dynamics;
  4. score each candidate with a goal-conditioned objective J_model(c);
  5. pick c* = argmax_c J_model(c) and execute only its first action;
  6. observe again and replan.

Candidate generation (`enumerate_action_sequences`) and scoring
(`objectives`) are separate, so either can change without touching the
other.

Search method. With |A| planning actions, exhaustive enumeration costs
|A|^H model rollouts. MiniGrid navigation uses 3 actions, so H = 8 gives
6561 candidates, which is cheap for a small latent model. Exhaustive search
returns the *exact* argmax over C. That removes optimizer error (CEM or
random shooting can miss the best sequence) as a confounder when we
attribute bad decisions to prediction error. Sampling-based search is
deferred until horizons make enumeration infeasible; `max_candidates`
makes that point explicit instead of silently slow.

Tie-breaking. `torch.argmax` returns the first maximal index, and
candidates are in lexicographic order of `action_ids`, so ties favour
earlier actions. This is deterministic but not neutral. Ties are common
when the objective is flat (e.g. no candidate reaches the goal region), so
evaluation should report how often they occur.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from world_model.models.dynamics import rollout_with_context
from world_model.models.world_model import WorldModel
from world_model.planning.objectives import Objective

PredictFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def enumerate_action_sequences(action_ids: Sequence[int], horizon: int, max_candidates: int) -> torch.Tensor:
    """All |A|^H sequences over `action_ids`, in lexicographic order.

    Returns:
        (|A|^H, H) int64.

    Raises:
        ValueError: if the count exceeds `max_candidates`, or inputs are invalid.
    """
    ids = list(action_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"action_ids must be non-empty and unique, got {ids}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    count = len(ids) ** horizon
    if count > max_candidates:
        raise ValueError(
            f"{len(ids)}^{horizon} = {count} candidates exceeds max_candidates={max_candidates}; "
            "exhaustive search is not appropriate at this horizon"
        )
    return torch.tensor(list(itertools.product(ids, repeat=horizon)), dtype=torch.int64)


@dataclass(frozen=True)
class PlanResult:
    """Everything evaluation needs to analyse a planning decision."""

    first_action: int
    best_index: int
    candidates: torch.Tensor  # (N, H) int64
    scores: torch.Tensor  # (N,) objective value of each candidate (higher is better)


def plan(
    z0: torch.Tensor,
    z_goal: torch.Tensor | None,
    predict: PredictFn,
    candidates: torch.Tensor,
    objective: Objective,
) -> PlanResult:
    """Score every candidate under the learned model and pick the best.

    Args:
        z0: (*F) current latent. z_goal: (*F) goal latent, or None for goal-free objectives.
        predict: (N, *F), (N, H) -> (N, H, *F), e.g. `WorldModel.predict`.
        candidates: (N, H) int64.
        objective: see `planning.objectives`.

    Raises:
        ValueError: if any score is NaN or infinite. A NaN would make the
        argmax meaningless without any visible error.
    """
    if z_goal is not None and z0.shape != z_goal.shape:
        raise ValueError(f"z0 {tuple(z0.shape)} and z_goal {tuple(z_goal.shape)} differ")
    num_candidates = candidates.shape[0]
    z_batch = z0.unsqueeze(0).expand(num_candidates, *z0.shape)
    with torch.no_grad():  # exhaustive search needs no gradients
        predicted = predict(z_batch, candidates.to(z0.device))
        scores = objective(z0, predicted, candidates.to(z0.device), z_goal)
    if scores.shape != (num_candidates,):
        raise ValueError(f"objective returned shape {tuple(scores.shape)}, expected ({num_candidates},)")
    if not torch.isfinite(scores).all():
        raise ValueError("objective produced non-finite scores")
    best = int(torch.argmax(scores))
    return PlanResult(int(candidates[best, 0]), best, candidates, scores)


def first_action_values(candidates: torch.Tensor, scores: torch.Tensor, action_ids: Sequence[int]) -> torch.Tensor:
    """Reduce sequence scores to first-action values.

    V(a) = max over c in C with c_0 = a of J(c).

    This is the explicit link between ranking *sequences* and ranking *first
    actions*. With exhaustive candidates, argmax_a V(a) is exactly the first
    action MPC executes (ties broken identically, by `action_ids` order).

    Returns:
        (len(action_ids),) in the order of `action_ids`.
    """
    values = []
    for action in action_ids:
        mask = candidates[:, 0] == action
        if not bool(mask.any()):
            raise ValueError(f"no candidate starts with action {action}")
        values.append(scores[mask].max())
    return torch.stack(values)


class MPCAgent:
    """Receding-horizon agent. Its only inputs are observation and goal images,
    plus its own memory of past encoded observations and executed actions.

    For a dynamics model with `history_length` k, the agent keeps its last k
    latents and k-1 actions as rollout context. Before the episode start, the
    context is padded like training windows (first frame repeated, action -1).
    `last_plan` keeps the most recent `PlanResult`, so that the evaluation
    harness can compare the planner's candidate scores with oracle values.
    Subclasses (evaluation diagnostics) may override `_predictor`.

    Note: the constructor moves `world_model` to `device` and puts it in eval
    mode *in place*. Do not share the instance with a training loop.
    """

    def __init__(
        self,
        world_model: WorldModel,
        objective: Objective,
        candidates: torch.Tensor,
        device: str | torch.device = "cpu",
    ) -> None:
        self.world_model = world_model.to(device).eval()
        self.objective = objective
        self.candidates = candidates.to(device)
        self.device = torch.device(device)
        self._z_goal: torch.Tensor | None = None
        self._started = False
        self.last_plan: PlanResult | None = None
        self.history_length = int(getattr(world_model.dynamics, "history_length", 1))
        self._latents: list[torch.Tensor] = []
        self._actions: list[int] = []

    def _encode(self, observation: np.ndarray) -> torch.Tensor:
        batch = torch.as_tensor(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.world_model.encode(batch)[0]

    def reset(self, goal_observation: np.ndarray | None = None) -> None:
        """Start an episode. `goal_observation` is only needed by goal-image objectives."""
        self._z_goal = None if goal_observation is None else self._encode(goal_observation)
        self.last_plan = None
        self._started = True
        self._latents, self._actions = [], []

    def act(self, observation: np.ndarray) -> int:
        if not self._started:
            raise RuntimeError("call reset() before act()")
        z = self._encode(observation)
        self._latents = (self._latents + [z])[-self.history_length :]
        self.last_plan = plan(z, self._z_goal, self._predictor(), self.candidates, self.objective)
        self._actions = (self._actions + [self.last_plan.first_action])[-max(self.history_length - 1, 1) :]
        return self.last_plan.first_action

    def context(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(1, k, D) latents and (1, k-1) past actions, padded as in ContextWindowDataset."""
        k = self.history_length
        latents = [self._latents[0]] * (k - len(self._latents)) + self._latents
        past = self._actions[-(k - 1) :] if k > 1 and self._actions else []
        past = [-1] * (k - 1 - len(past)) + past
        return (torch.stack(latents).unsqueeze(0),
                torch.tensor(past, dtype=torch.int64, device=self.device).view(1, k - 1))

    def _predictor(self) -> PredictFn:
        context, past = self.context()
        dynamics = self.world_model.dynamics

        def predict(_z_batch: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
            n = candidates.shape[0]
            return rollout_with_context(dynamics, context.expand(n, *context.shape[1:]),
                                        past.expand(n, past.shape[1]), candidates)

        return predict
