"""Multi-step rollout error attribution (docs/rollout_attribution_spec.md). Evaluation only; privileged.

The simulator (PoseGraph) supplies ground truth only: the true pose after each action, the class of each
true transition, and Q*/V*. The learned models never see it.

Transition classes of step k (from the true pose before and after a_k):
    BLOCKED  forward that leaves the pose unchanged         VALID_FWD  forward that moves (incl. onto the goal)
    TURN     left or right                                  FROZEN     after true termination (no transition)

Rollout variants. A corrected step replaces the model's predicted displacement by the TRUE latent
displacement, and the rollout continues from that corrected latent:
    z_hat_{k+1} = z_hat_k + (z_{k+1} - z_k)          for steps whose class is in the corrected set
    z_hat_{k+1} = f(z_hat_k, a_k)                     otherwise
Earlier accumulated error is kept, so a single-class correction isolates that class's own transition
errors. Exact identities (tested): correcting BLOCKED only equals `closed_loop_eval.blocked_oracle_rollout`
(the true displacement of a blocked move is 0); correcting every class gives z_hat_k = z_k exactly (the
perfect-dynamics reference). For valid moves the correction is an approximation of "the transition done
right from where the model already is": a true displacement added to a drifted latent.
`teacher_forced` instead predicts every step from the TRUE latent, z_hat_{k+1} = f(z_k, a_k): one-step
errors without accumulation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world_model.envs.minigrid import PoseGraph
from world_model.evaluation.value_diagnostics import objective_parts
from world_model.evaluation.value_rootcause import all_eligible
from world_model.planning.mpc import first_action_values

BLOCKED, VALID_FWD, TURN, FROZEN = 0, 1, 2, 3
CLASS_NAMES = {BLOCKED: "blocked_forward", VALID_FWD: "valid_forward", TURN: "turn"}
VARIANTS = {"model": (), "fix_blocked": (BLOCKED,), "fix_valid_forward": (VALID_FWD,), "fix_turn": (TURN,),
            "fix_all": (BLOCKED, VALID_FWD, TURN, FROZEN), "teacher_forced": None}
ATOL = 1e-9


def true_rollout(graph: PoseGraph, start: int, candidates: np.ndarray, forward_action: int) -> dict[str, np.ndarray]:
    """True poses after each step (N, H), and the class of each step's true transition (N, H)."""
    poses, _, valid, _ = graph.rollout(start, candidates)
    before = np.concatenate([np.full((len(candidates), 1), start), poses[:, :-1]], axis=1)
    cls = np.full(candidates.shape, FROZEN, dtype=np.int64)
    fwd = candidates == forward_action
    cls[valid & fwd & (poses == before)] = BLOCKED
    cls[valid & fwd & (poses != before)] = VALID_FWD
    cls[valid & ~fwd] = TURN
    return {"poses": poses, "before": before, "cls": cls}


def corrected_rollout(dynamics, z0: torch.Tensor, candidates: torch.Tensor, true_latents: torch.Tensor,
                      cls: np.ndarray, variant: str) -> torch.Tensor:
    """(N, H, D) rollout for one variant of VARIANTS. true_latents: (N, H, D) latents of the true poses."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {list(VARIANTS)}")
    n, horizon = candidates.shape
    z_prev_true = z0.expand(n, z0.shape[0])
    z = z_prev_true
    fix = VARIANTS[variant]
    mask = torch.as_tensor(np.isin(cls, fix)) if fix else torch.zeros(n, horizon, dtype=torch.bool)
    out = []
    with torch.no_grad():
        for k in range(horizon):
            if variant == "teacher_forced":
                z = dynamics(z_prev_true, candidates[:, k])
            else:
                predicted = dynamics(z, candidates[:, k])
                z = torch.where(mask[:, k:k + 1], z + (true_latents[:, k] - z_prev_true), predicted)
            z_prev_true = true_latents[:, k]
            out.append(z)
    return torch.stack(out, dim=1)


def nearest_poses(z: torch.Tensor, latents: torch.Tensor) -> np.ndarray:
    """Nearest pose index for each row of z, via float64 squared distances ||a||^2 + ||b||^2 - 2ab.

    Float64 keeps the matmul shortcut exact enough for argmin here (checked against exact cdist in tests).
    """
    a, b = z.double(), latents.double()
    d = (a * a).sum(1, keepdim=True) + (b * b).sum(1)[None] - 2.0 * a @ b.T
    return d.argmin(dim=1).numpy()


def step_semantics(z_hat: torch.Tensor, true_poses: np.ndarray, latents: torch.Tensor, graph: PoseGraph) -> dict[str, np.ndarray]:
    """Per (sequence, step): latent error is computed by the caller; here pose, position and orientation errors."""
    n, horizon, dim = z_hat.shape
    decoded = nearest_poses(z_hat.reshape(-1, dim), latents).reshape(n, horizon)
    poses = np.asarray(graph.poses)
    dp, tp = poses[decoded], poses[true_poses]
    return {"pose_correct": decoded == true_poses, "position_error": np.abs(dp[..., 0] - tp[..., 0]) + np.abs(dp[..., 1] - tp[..., 1]),
            "orientation_error": dp[..., 2] != tp[..., 2]}


def persistence(wrong: np.ndarray, cls: np.ndarray) -> dict[str, Any]:
    """Error propagation along rollouts. wrong, cls: (N, H). Uses only steps before true termination."""
    live = cls != FROZEN
    prev_w, cur_w, both_live = wrong[:, :-1], wrong[:, 1:], live[:, :-1] & live[:, 1:]
    after_wrong = cur_w[prev_w & both_live]
    after_right = cur_w[~prev_w & both_live]
    first = np.where((wrong & live).any(1), np.argmax(wrong & live, axis=1), -1)
    has = first >= 0
    first_cls = cls[np.arange(len(first))[has], first[has]]
    return {"p_wrong_given_prev_wrong": float(after_wrong.mean()) if after_wrong.size else None,
            "p_wrong_given_prev_right": float(after_right.mean()) if after_right.size else None,
            "share_sequences_with_error": float(has.mean()),
            "first_error_step_mean": float(first[has].mean() + 1) if has.any() else None,
            "first_error_class_share": {name: float(np.mean(first_cls == c)) if has.any() else None for c, name in CLASS_NAMES.items()}}


def score_variant(objective, head, z0: torch.Tensor, latents_seq: torch.Tensor, candidates: torch.Tensor,
                  action_ids) -> tuple[np.ndarray, np.ndarray]:
    """Sequence scores J (N,) and first-action values (3,) of one rollout variant, with learned reward/termination."""
    with torch.no_grad():
        reward, alive, _ = objective_parts(objective, z0, latents_seq, candidates)
        j = reward + objective.discount ** candidates.shape[1] * alive * head(latents_seq[:, -1])
    return j.double().numpy(), first_action_values(candidates, j, action_ids).double().numpy()


def decision_metrics(fav: np.ndarray, fav_ref: np.ndarray, j: np.ndarray, j_ref: np.ndarray, q: np.ndarray,
                     v: float) -> dict[str, float]:
    """Agreement with the perfect-dynamics reference and oracle quality of the argmax first action."""
    a, a_ref = int(np.argmax(fav)), int(np.argmax(fav_ref))
    pairs = [(0, 1), (0, 2), (1, 2)]
    pair_agree = np.mean([np.sign(fav[i] - fav[k]) == np.sign(fav_ref[i] - fav_ref[k]) for i, k in pairs])
    return {"agrees_with_fix_all": float(a == a_ref), "optimal": float(q[a] >= v - ATOL), "regret": float(v - q[a]),
            "pairwise_rank_agreement": float(pair_agree), "sequence_top1_agrees": float(int(np.argmax(j)) == int(np.argmax(j_ref))),
            "action": a}


def run_lengths(cls: np.ndarray) -> np.ndarray:
    """(N, H) number of consecutive steps up to and including step k whose true class equals step k's class."""
    out = np.ones(cls.shape, dtype=np.int64)
    for k in range(1, cls.shape[1]):
        out[:, k] = np.where(cls[:, k] == cls[:, k - 1], out[:, k - 1] + 1, 1)
    return out


def heldout_sample(tables: dict, test_keys, num: int, sample_seed: int) -> list[tuple[str, int]]:
    """The fixed sample of eligible held-out start states (layout key, pose), identical for every training seed.

    Depends only on the held-out layouts' tables and `sample_seed` (not on the training seed).
    """
    pool = all_eligible(tables, set(test_keys))
    rng = np.random.default_rng(sample_seed)
    return [pool[i] for i in sorted(rng.choice(len(pool), size=min(num, len(pool)), replace=False))]
