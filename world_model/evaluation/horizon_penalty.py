"""Horizon-dependent planning penalty relative to a privileged perfect-dynamics reference.

Spec: outputs/research_prep/observability_horizon/spec.md (Experiment D, approved 2026-12-01). Evaluation only; privileged.

At a fixed state s, the planner scores every candidate c in A^H with the unchanged task objective
    J(c) = sum_{k<H} gamma^k A_k [p_k R - (1 - p_k) c_step] + gamma^H A_H V_hat(z_H)        (TaskObjective)
on a latent rollout z_1..z_H, takes the first-action value as the max of J over candidates sharing a first
action, and acts with its argmax a(s). Rollouts:
    learned   z_{k+1} = f(z_k, a_k) from z_0 = enc(o(s))                     (deployable)
    perfect   z_k = enc(o(s_k)), the encoder's latent of the TRUE future view   (privileged: it sees future views)
    teacher   z_{k+1} = f(enc(o(s_k)), a_k): one-step predictions from the true latent (diagnostic)
Termination and value heads are the same learned heads in all three.

Regret is evaluated with exact optimal values (one-step, optimal continuation):
    regret(s, a) = V*(s) - Q*(s, a) >= 0.
Uniform random first-action baseline (exact expectation, no sampling):
    regret_random(s) = V*(s) - mean_a Q*(s, a).
Per seed i: P(i, H) = mean_s [regret_learned(s, H) - regret_perfect(s, H)] (paired at the state level), and the
primary outcome Delta(i) = P(i, 8) - P(i, 1).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

ATOL = 1e-9


def regret_of(q: np.ndarray, v: float, action_index: int) -> float:
    """V*(s) - Q*(s, a). `q` holds Q* in the planner's action order."""
    r = float(v - q[action_index])
    if r < -ATOL:
        raise ValueError(f"negative regret {r}: V* must be the max of Q*")
    return max(r, 0.0)


def random_regret(q: np.ndarray, v: float) -> float:
    """Exact expected regret of a uniformly random first action: V* - mean_a Q*(s, a)."""
    return float(v - np.mean(q))


def seed_interval(values, level: float = 0.95) -> dict:
    """Mean and Student-t interval over independent units (training seeds)."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or np.isnan(x).any():
        raise ValueError(f"need >= 2 finite values, got {x}")
    mean, sem = float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))
    half = float(stats.t.ppf(0.5 + level / 2, x.size - 1)) * sem
    return {"mean": mean, "ci95": [mean - half, mean + half], "per_seed": x.tolist(), "n": int(x.size),
            "positive": int((x > 0).sum()), "negative": int((x < 0).sum())}


def classify(ci: tuple[float, float], margin: float = 0.005) -> str:
    """Pre-specified reading of the primary interval against the practical-equivalence margin."""
    lo, hi = ci
    if lo > margin:
        return "meaningful positive penalty"
    if lo >= -margin and hi <= margin:
        return "practically negligible at this resolution"
    if hi < -margin:
        return "meaningful effect in the opposite direction"
    return "inconclusive"


def penalty(regret_learned: np.ndarray, regret_perfect: np.ndarray) -> float:
    """P = mean over states of the state-paired difference."""
    a, b = np.asarray(regret_learned, float), np.asarray(regret_perfect, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"paired arrays must have equal 1-D shapes, got {a.shape} and {b.shape}")
    return float(np.mean(a - b))


def random_success_probability(next_pose: np.ndarray, terminal: np.ndarray, goal_reached: np.ndarray,
                               budget: int) -> np.ndarray:
    """Exact probability that a uniformly random policy reaches the goal within `budget` actions, per pose.

    next_pose, terminal, goal_reached: (P, A) arrays of a deterministic pose graph. Dynamic programming:
        p_0(s) = 0,  p_t(s) = mean_a [ goal_reached(s, a) or (not terminal(s, a) and p_{t-1}(next(s, a))) ].
    """
    p = np.zeros(next_pose.shape[0])
    for _ in range(budget):
        p = np.mean(np.where(goal_reached, 1.0, np.where(terminal, 0.0, p[next_pose])), axis=1)
    return p
