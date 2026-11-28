"""Agreement between model-based and oracle values over the same items.

The functions compare two value vectors x (model) and y (oracle) over the
*same* list of items. The caller must decide what the items are and pair
quantities that are actually comparable:

  * first-action ranking: items are planning actions. Model V_model(a)
    (`planning.mpc.first_action_values` of J_model) against an oracle
    first-action value: Q_H^pi(s, a) or V_G(a) = max over c with c_0 = a
    of G_sim(c);
  * sequence ranking: items are candidate sequences. J_model(c) against
    G_sim(c) or J_sim_latent(c).

Ties are expected (sparse rewards give many equal oracle values), so both
correlations are tie-aware. They return NaN when undefined (a constant
vector) instead of a misleading 0 or 1. Callers must report how often NaN
occurs.

Ties in the correlations use exact float equality. Values that are equal in
principle but computed along different arithmetic paths can differ by
rounding and create a spurious strict order. If that becomes relevant,
round oracle values to a stated resolution before ranking.
"""

from __future__ import annotations

import numpy as np


def _as_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"expected two 1-D arrays of equal length, got {x.shape} and {y.shape}")
    if x.size < 2:
        raise ValueError("need at least 2 items to compare rankings")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("values must be finite")
    return x, y


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, with tied values given the mean of their ranks."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of average ranks. NaN if either input is constant."""
    x, y = _as_pair(x, y)
    rx, ry = average_ranks(x), average_ranks(y)
    if rx.std() == 0.0 or ry.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall's tau-b, which adjusts for ties.

    tau_b = (n_c - n_d) / sqrt((n_0 - n_x)(n_0 - n_y)), where n_0 = n(n-1)/2
    and n_x, n_y count the pairs tied in x and in y. O(n^2), fine for the
    small item counts here. NaN if the denominator is 0.
    """
    x, y = _as_pair(x, y)
    i, j = np.triu_indices(x.size, k=1)
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    n0 = i.size
    denominator = np.sqrt(float(n0 - np.sum(dx == 0)) * float(n0 - np.sum(dy == 0)))
    if denominator == 0.0:
        return float("nan")
    return float(np.sum(dx * dy) / denominator)


def top_action_agreement(model_values: np.ndarray, oracle_values: np.ndarray, atol: float = 0.0) -> bool:
    """Whether the model's argmax item is oracle-optimal (within `atol`).

    Uses the oracle's argmax *set*, so a model choice tied for the best
    oracle value counts as agreement. The model argmax uses the same
    first-index tie-breaking as `planning.mpc.plan`. `atol` should reflect
    the oracle's estimation uncertainty when values are Monte Carlo estimates.
    """
    model_values, oracle_values = _as_pair(model_values, oracle_values)
    chosen = int(np.argmax(model_values))
    return bool(oracle_values[chosen] >= oracle_values.max() - atol)


def is_degenerate(oracle_values: np.ndarray, atol: float = 0.0) -> bool:
    """True if all oracle values are equal (within `atol`). The ranking is then
    uninformative and the state should be reported separately, not averaged in."""
    values = np.asarray(oracle_values, dtype=np.float64)
    return bool(values.max() - values.min() <= atol)
