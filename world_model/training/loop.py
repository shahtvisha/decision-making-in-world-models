"""Generic supervised fitting loop with validation-based model selection."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from world_model.utils.logging import MetricsWriter

LossFn = Callable[[dict[str, torch.Tensor]], torch.Tensor]


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    """Single-process loader with an explicit generator, so shuffling is seeded."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


class FixedLengthLoader:
    """Yields exactly `batches` batches per iteration, cycling through successive passes of `loader`.

    Used to match the number of optimizer updates per epoch across datasets of different sizes (e.g.
    K = 8 vs K = 4 rollout windows). Each restart of the wrapped loader draws the next permutation of
    its seeded generator, exactly as successive epochs over the plain loader do; with
    `batches == len(loader)` iteration is identical to the plain loader.
    """

    def __init__(self, loader: DataLoader, batches: int) -> None:
        if batches <= 0:
            raise ValueError(f"batches must be positive, got {batches}")
        self.loader, self.batches = loader, batches
        self._it = None

    def __len__(self) -> int:
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            if self._it is None:
                self._it = iter(self.loader)
            try:
                batch = next(self._it)
            except StopIteration:  # pass exhausted: start the next reshuffled pass
                self._it = iter(self.loader)
                batch = next(self._it)
            yield batch


def evaluate_loss(model: nn.Module, loader: DataLoader, loss_fn: LossFn) -> float:
    """Mean loss over a loader, weighted by batch size, in eval mode without gradients."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            size = next(iter(batch.values())).shape[0]
            total += float(loss_fn(batch)) * size
            count += size
    if count == 0:
        raise ValueError("empty evaluation loader")
    return total / count


def fit(
    model: nn.Module,
    loss_fn: LossFn,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    writer: MetricsWriter,
    tag: str,
    weight_decay: float = 0.0,
    patience: int | None = None,
    min_relative_improvement: float = 1e-3,
    val_loss_fn: LossFn | None = None,
) -> dict[str, float]:
    """Train with Adam. Restores the parameters with the lowest validation loss.

    `val_loss_fn` (default: `loss_fn`) is the validation objective used for early stopping and model
    selection; a weighted training loss can thus be selected on the unweighted validation loss.

    Early stopping: with `patience`, training stops once the validation loss
    has not improved by more than `min_relative_improvement` (relative) for
    `patience` consecutive epochs. `epochs` is then a cap. The returned
    `converged` flag is True only if early stopping triggered. A run that hits
    the cap is reported as not converged rather than silently accepted.

    Model selection uses validation data only; the test split is never touched
    here. Raises if the training loss becomes non-finite.
    """
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=learning_rate,
                                 weight_decay=weight_decay)
    best = {"val_loss": float("inf"), "epoch": -1}
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    converged = False
    for epoch in range(epochs):
        model.train()
        running, count = 0.0, 0
        for batch in train_loader:
            loss = loss_fn(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{tag}: non-finite training loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            size = next(iter(batch.values())).shape[0]
            running += loss.detach().item() * size
            count += size
        val_loss = evaluate_loss(model, val_loader, val_loss_fn or loss_fn)
        writer.write({"stage": tag, "epoch": epoch, "train_loss": running / count, "val_loss": val_loss})
        improved = val_loss < best["val_loss"] * (1.0 - min_relative_improvement)
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "train_loss": running / count}
            best_state = copy.deepcopy(model.state_dict())
        stale = 0 if improved else stale + 1
        if patience is not None and stale >= patience:
            converged = True
            break
    model.load_state_dict(best_state)
    model.eval()
    return {**best, "epochs_run": epoch + 1, "converged": converged}
