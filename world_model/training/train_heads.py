"""Training of the shared objective heads (termination, value) on true features.

Labels come only from agent-visible data:
* termination: 1 for the last transition of an episode that *terminated*,
  0 for every other transition (time-limit truncation is not termination);
* value: discounted Monte Carlo return-to-go, from the stored rewards, of
  every state from `value_label_start` onward in *terminated* episodes, i.e.
  states from which an optimal expert acted to the goal. For an optimal
  expert in a deterministic environment these returns equal V*(s). Random
  prefixes, random-walk episodes, and truncated episodes are excluded,
  because their returns are censored or reflect a different policy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model.data.trajectory import Trajectory
from world_model.models.heads import TerminationHead, ValueHead
from world_model.training.loop import fit, make_loader
from world_model.utils.logging import MetricsWriter


def discounted_returns(rewards: np.ndarray, discount: float) -> np.ndarray:
    """G_t = sum_{k >= t} gamma^(k - t) r_k for t = 0..T-1. Returns (T,); G for the terminal state is 0."""
    returns = np.zeros(len(rewards))
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + discount * running
        returns[t] = running
    return returns


class TransitionTermination(Dataset):
    def __init__(self, trajectories: Sequence[Trajectory]) -> None:
        z, a, y = [], [], []
        for t in trajectories:
            z.append(t.observations[:-1])
            a.append(t.actions)
            labels = np.zeros(t.num_steps, dtype=np.float32)
            if t.terminated and t.num_steps > 0:
                labels[-1] = 1.0
            y.append(labels)
        self.z = torch.as_tensor(np.concatenate(z), dtype=torch.float32)
        self.a = torch.as_tensor(np.concatenate(a), dtype=torch.int64)
        self.y = torch.as_tensor(np.concatenate(y))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"z": self.z[i], "actions": self.a[i], "labels": self.y[i]}


class StateValues(Dataset):
    def __init__(self, trajectories: Sequence[Trajectory], discount: float) -> None:
        z, g = [], []
        for t in trajectories:
            start = t.value_label_start
            if t.terminated and 0 <= start < t.num_steps:
                # Exclude the terminal observation (value 0 by definition).
                z.append(t.observations[start:-1])
                g.append(discounted_returns(t.rewards, discount)[start:])
        if not z:
            raise ValueError("no labelled expert segments: value labels unavailable (data condition 'random'?)")
        self.z = torch.as_tensor(np.concatenate(z), dtype=torch.float32)
        self.g = torch.as_tensor(np.concatenate(g), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.g)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"z": self.z[i], "returns": self.g[i]}


def train_heads(
    termination: TerminationHead,
    value: ValueHead,
    train: Sequence[Trajectory],
    val: Sequence[Trajectory],
    discount: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    writer: MetricsWriter,
    patience: int | None = None,
) -> dict[str, dict[str, float]]:
    term_train, term_val = TransitionTermination(train), TransitionTermination(val)
    positives = float(term_train.y.sum())
    if positives == 0:
        raise ValueError("no terminating transitions in training data")
    # Terminations are rare (about one per episode); reweight positives to balance the classes.
    pos_weight = torch.tensor((len(term_train) - positives) / positives)

    def termination_loss(batch):
        logits = termination(batch["z"], batch["actions"])
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, batch["labels"], pos_weight=pos_weight)

    def value_loss(batch):
        return torch.nn.functional.mse_loss(value(batch["z"]), batch["returns"])

    term_best = fit(termination, termination_loss,
                    make_loader(term_train, batch_size, True, seed), make_loader(term_val, batch_size, False, seed),
                    epochs, learning_rate, writer, tag="termination", patience=patience)
    value_best = fit(value, value_loss,
                     make_loader(StateValues(train, discount), batch_size, True, seed),
                     make_loader(StateValues(val, discount), batch_size, False, seed),
                     epochs, learning_rate, writer, tag="value", patience=patience)
    return {"termination": term_best, "value": value_best}
