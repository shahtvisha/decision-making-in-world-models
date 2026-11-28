"""Checkpoint save/load.

A checkpoint carries the model, optimizer, and (optional) scheduler state,
the training step, the resolved config, and run metadata, so that it can be
evaluated or resumed without guessing settings.

`config` and `metadata` must contain only plain Python types (dict, list,
str, int, float, bool, None). numpy scalars save fine but are rejected when
loading, because `weights_only=True` refuses them.

Known gap: RNG states are not saved yet, so a resumed run is not
bit-identical to an uninterrupted one. Add this when the training loop
exists and resuming is actually needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    step: int,
    config: dict[str, Any],
    metadata: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> None:
    payload = {
        "format_version": FORMAT_VERSION,
        "model": model.state_dict(),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "step": step,
        "config": config,
        "metadata": metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so an interrupted save never leaves a
    # truncated checkpoint under the final name.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint dict. `weights_only=True` refuses arbitrary pickled objects."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"{path}: checkpoint format {version}, expected {FORMAT_VERSION}")
    return payload
