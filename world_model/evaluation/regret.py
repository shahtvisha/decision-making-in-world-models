"""Decision regret R_H(s) = V(a*(s)) - V(a_hat(s)), where a* = argmax_a V(a).

V is an *oracle* value (Q_H^pi, or the planning-aligned V_G). Regret is
always computed under one named oracle; results under different oracles are
reported separately.

Estimation caveat (winner's curse): when the values are Monte Carlo
estimates and the same rollouts both choose a* and evaluate it,
E[max_a Q_hat(a)] >= max_a Q(a), so the plug-in regret is biased upward.
The bias vanishes when the rollouts are deterministic (simulator and
continuation policy both deterministic, so every rollout is identical). If
the final setup is stochastic, select a* on an independent rollout batch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from world_model.evaluation.oracle import ValueEstimate


def _check_index(index: int, size: int) -> None:
    if not 0 <= index < size:
        raise IndexError(f"chosen index {index} out of range for {size} candidates")


def regret(oracle_values: np.ndarray, chosen_index: int) -> float:
    """max(V) - V[chosen] >= 0. Ties with the best value give exactly 0.

    `chosen_index` is a position in `oracle_values` (i.e. in the `action_ids`
    list the values were computed for), not an environment action id. The two
    coincide only when action_ids == [0, ..., n-1].
    """
    values = np.asarray(oracle_values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"oracle_values must be a non-empty 1-D array, got shape {values.shape}")
    _check_index(chosen_index, values.size)
    return float(values.max() - values[chosen_index])


@dataclass(frozen=True)
class RegretEstimate:
    mean: float
    sem: float  # NaN if only one rollout
    oracle_index: int
    chosen_index: int
    num_rollouts: int


def regret_from_estimate(estimate: ValueEstimate, chosen_index: int) -> RegretEstimate:
    """Regret with a standard error from paired per-rollout differences.

    a* = argmax of the mean returns. Because rollout r shares seeds across
    candidates (common random numbers), the per-rollout difference
    G_r(a*) - G_r(a_hat) is the right unit for the standard error. Treating
    the two means as independent would ignore their correlation. The mean of
    the differences equals `regret(estimate.mean, chosen_index)`.
    """
    _check_index(chosen_index, estimate.returns.shape[0])
    best = int(np.argmax(estimate.mean))
    differences = estimate.returns[best] - estimate.returns[chosen_index]
    sem = float(differences.std(ddof=1) / np.sqrt(differences.size)) if differences.size > 1 else float("nan")
    return RegretEstimate(float(differences.mean()), sem, best, chosen_index, estimate.num_rollouts)


@dataclass(frozen=True)
class Summary:
    mean: float
    sem: float  # NaN if n < 2
    n: int


def summarize(values: Sequence[float]) -> Summary:
    """Mean and standard error over independent units (e.g. episodes or seeds).

    NaNs are rejected rather than skipped: dropping undefined values must be
    an explicit, reported choice by the caller. Averaging per-step values from
    one episode treats correlated steps as independent; aggregate per episode
    first, then over episodes or seeds.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("need a non-empty 1-D sequence")
    if np.isnan(array).any():
        raise ValueError("values contain NaN; filter and report them explicitly before summarizing")
    sem = float(array.std(ddof=1) / np.sqrt(array.size)) if array.size > 1 else float("nan")
    return Summary(float(array.mean()), sem, int(array.size))
