"""Value-head training with an added pairwise ranking term on consecutive expert states.

Spec: docs/value_ranking_spec.md. The regression term is the existing value objective
(MSE to the discounted Monte Carlo return of expert segments, which equals V* here).
The ranking term is the RankNet pairwise cost (Burges et al., ICML 2005, Eq. 1-3) on
pairs (s_t, s_{t+1}) of consecutive labelled states of the same expert segment:

    L = MSE(V_hat(z_t), G_t) + lambda * BCEWithLogits((V_hat(z_{t+1}) - V_hat(z_t)) / sigma, p_t)
    p_t = 1 if G_{t+1} - G_t > tie_tol, 0 if < -tie_tol, 1/2 otherwise (tie)

Inputs are encoder features only; labels come from stored, agent-visible rewards.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model.data.trajectory import Trajectory
from world_model.models.heads import ValueHead
from world_model.training.loop import fit, make_loader
from world_model.training.train_heads import discounted_returns
from world_model.utils.logging import MetricsWriter


class StateValuePairs(Dataset):
    """The baseline's labelled states (same items, same order as `train_heads.StateValues`), each
    with its consecutive successor in the same expert segment when that successor is labelled.

    Item: z (D,), returns (), z_next (D,), returns_next (), has_next () bool.
    The last labelled state of a segment has no labelled successor (the next observation is
    terminal), so has_next is False there and z_next is a copy of z.
    """

    def __init__(self, trajectories: Sequence[Trajectory], discount: float) -> None:
        z, g, nxt = [], [], []
        offset = 0
        for t in trajectories:
            start = t.value_label_start
            if t.terminated and 0 <= start < t.num_steps:
                n = t.num_steps - start
                z.append(t.observations[start:-1])
                g.append(discounted_returns(t.rewards, discount)[start:])
                # successor index within the concatenated arrays; -1 for the segment's last state
                nxt.append(np.where(np.arange(n) < n - 1, offset + np.arange(n) + 1, -1))
                offset += n
        if not z:
            raise ValueError("no labelled expert segments: value labels unavailable")
        self.z = torch.as_tensor(np.concatenate(z), dtype=torch.float32)
        self.g = torch.as_tensor(np.concatenate(g), dtype=torch.float32)
        self.next_index = torch.as_tensor(np.concatenate(nxt), dtype=torch.int64)

    @property
    def num_pairs(self) -> int:
        return int((self.next_index >= 0).sum())

    def __len__(self) -> int:
        return len(self.g)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        j = int(self.next_index[i])
        has = j >= 0
        return {"z": self.z[i], "returns": self.g[i], "z_next": self.z[j if has else i],
                "returns_next": self.g[j if has else i], "has_next": torch.tensor(has)}


def ranking_targets(delta_true: torch.Tensor, tie_tolerance: float) -> torch.Tensor:
    """p = 1 (later better), 0 (earlier better), or 1/2 (tie within tolerance)."""
    target = torch.full_like(delta_true, 0.5)
    target[delta_true > tie_tolerance] = 1.0
    target[delta_true < -tie_tolerance] = 0.0
    return target


def ranknet_loss(delta_pred: torch.Tensor, delta_true: torch.Tensor, temperature: float,
                 tie_tolerance: float) -> torch.Tensor:
    """Mean RankNet cost over pairs. delta_*: (P,). Empty input gives 0 (with gradient support)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if delta_pred.numel() == 0:
        return delta_pred.sum()
    return torch.nn.functional.binary_cross_entropy_with_logits(
        delta_pred / temperature, ranking_targets(delta_true, tie_tolerance))


def combined_loss(value: ValueHead, batch: dict[str, torch.Tensor], weight: float, temperature: float,
                  tie_tolerance: float) -> torch.Tensor:
    """MSE on the batch's states, plus weight x RankNet on the pairs present in the batch.

    With weight == 0 the ranking branch is skipped entirely, so the computation (and its
    gradients) is exactly the baseline's.
    """
    mse = torch.nn.functional.mse_loss(value(batch["z"]), batch["returns"])
    if weight == 0.0:
        return mse
    has = batch["has_next"]
    delta_pred = value(batch["z_next"][has]) - value(batch["z"][has])
    delta_true = batch["returns_next"][has] - batch["returns"][has]
    return mse + weight * ranknet_loss(delta_pred, delta_true, temperature, tie_tolerance)


def pair_accuracy(value: ValueHead, dataset: StateValuePairs) -> float:
    """Share of consecutive pairs ordered like the labels (no ties occur in expert segments)."""
    i = torch.nonzero(dataset.next_index >= 0).squeeze(1)
    j = dataset.next_index[i]
    with torch.no_grad():
        dp = value(dataset.z[j]) - value(dataset.z[i])
    dt = dataset.g[j] - dataset.g[i]
    return float(torch.mean((torch.sign(dp) == torch.sign(dt)).float()))


def train_value_head(value: ValueHead, train: Sequence[Trajectory], val: Sequence[Trajectory], discount: float,
                     weight: float, temperature: float, tie_tolerance: float, epochs: int, batch_size: int,
                     learning_rate: float, seed: int, writer: MetricsWriter, patience: int | None) -> dict:
    """Fit `value` with the combined objective; returns fit stats plus validation MSE and pair accuracy."""
    train_set, val_set = StateValuePairs(train, discount), StateValuePairs(val, discount)
    loss = lambda batch: combined_loss(value, batch, weight, temperature, tie_tolerance)  # noqa: E731
    best = fit(value, loss, make_loader(train_set, batch_size, True, seed), make_loader(val_set, batch_size, False, seed),
               epochs, learning_rate, writer, tag=f"value_rank_w{weight:g}", patience=patience)
    with torch.no_grad():
        val_mse = float(torch.nn.functional.mse_loss(value(val_set.z), val_set.g))
        train_mse = float(torch.nn.functional.mse_loss(value(train_set.z), train_set.g))
    return {**best, "weight": weight, "val_mse": val_mse, "train_mse": train_mse,
            "val_pair_accuracy": pair_accuracy(value, val_set), "train_pair_accuracy": pair_accuracy(value, train_set),
            "num_train_pairs": train_set.num_pairs, "num_val_pairs": val_set.num_pairs}


def select_weight(summaries: dict[float, list[dict]], max_val_mse_ratio: float) -> dict:
    """Pre-registered rule (docs/value_ranking_spec.md): one weight for all seeds, maximizing the mean
    validation pair accuracy among weights with mean validation MSE <= ratio x the weight-0 baseline.

    summaries: weight -> per-seed `train_value_head` summaries (validation data only).
    """
    if 0.0 not in summaries:
        raise ValueError("the grid must contain the baseline weight 0.0")
    table = {w: {"val_pair_accuracy": float(np.mean([s["val_pair_accuracy"] for s in runs])),
                 "val_mse": float(np.mean([s["val_mse"] for s in runs])), "seeds": len(runs)}
             for w, runs in sorted(summaries.items())}
    limit = max_val_mse_ratio * table[0.0]["val_mse"]
    eligible = [w for w in table if w > 0 and table[w]["val_mse"] <= limit]
    if not eligible:
        raise ValueError(f"no ranking weight satisfies val MSE <= {limit:.5f}; table: {table}")
    chosen = max(eligible, key=lambda w: (table[w]["val_pair_accuracy"], -w))
    return {"selected_weight": chosen, "val_mse_limit": limit, "table": table, "eligible": eligible}
