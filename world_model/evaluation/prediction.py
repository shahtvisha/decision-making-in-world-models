"""Feature-prediction error per horizon.

Inputs are tensors predicted (N, H, *F) and target (N, H, *F), where index k
holds the prediction for step k+1 (as returned by `dynamics.rollout`) and the
target is phi of the true observation at that step. The metrics depend only
on tensors, not on any model.

Comparability caveat: errors computed in different representation spaces
(different encoders or layers) have different scales and are not directly
comparable. The hypothesis "comparable feature-prediction error" is only
well defined within one fixed representation, or after a normalization we
agree on.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _check(predicted: torch.Tensor, target: torch.Tensor) -> None:
    if predicted.shape != target.shape:
        raise ValueError(f"shape mismatch: predicted {tuple(predicted.shape)} vs target {tuple(target.shape)}")
    if predicted.ndim < 3:
        raise ValueError(f"expected (N, H, *F), got {tuple(predicted.shape)}")


def per_horizon_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error per step: (H,), averaged over samples and feature dims.

    Averaging (rather than summing) over feature dims keeps the scale
    independent of feature dimensionality.
    """
    _check(predicted, target)
    return (predicted - target).pow(2).flatten(start_dim=2).mean(dim=(0, 2))


def per_horizon_cosine_distance(predicted: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean of 1 - cos(pred, target) per step: (H,).

    Features are flattened per sample, so patch tokens are compared as one
    vector, not token by token. `eps` guards the norm in the denominator of
    `F.cosine_similarity`, so a zero vector gives similarity 0 (distance 1)
    rather than NaN.
    """
    _check(predicted, target)
    cos = F.cosine_similarity(predicted.flatten(start_dim=2), target.flatten(start_dim=2), dim=2, eps=eps)
    return (1.0 - cos).mean(dim=0)


def run_prediction_evaluation(config: dict[str, Any]) -> None:
    """Entry point for scripts/evaluate_prediction.py. Not implemented yet:
    it needs a trained checkpoint, a held-out split, and an encoder."""
    raise NotImplementedError(
        "Prediction evaluation is not implemented yet: requires a trained model, "
        "an encoder, and a held-out split. See research_log.md."
    )
