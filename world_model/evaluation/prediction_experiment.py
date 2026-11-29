"""Experiment 1: feature-prediction error over the rollout horizon (held-out layouts).

For every test-split window (context, a_t..a_{t+K-1}, z_{t+1..t+K}) with
K = max(evaluation.prediction_horizons), the dynamics model rolls out
autoregressively from its context. Current-frame and history models are
scored on exactly the same windows (`ContextWindowDataset`). MSE and cosine
distance are reported at each horizon for:
  * the model;
  * the copy baseline z_hat_{t+k} = z_t ("nothing changes"). A model that does
    not beat it has learned little about the action effects.
Features are standardized with train statistics, so MSE is in units of
per-dimension variance. Results are also broken down by behavior policy,
because expert and random windows come from different state distributions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from world_model.data.dataset import ContextWindowDataset
from world_model.data.trajectory import Trajectory
from world_model.evaluation.prediction import per_horizon_cosine_distance, per_horizon_mse
from world_model.models.dynamics import rollout_with_context
from world_model.training.run import load_features, load_trained, model_dir
from world_model.utils.config import require


def _batch(dataset: ContextWindowDataset) -> dict[str, torch.Tensor]:
    items = [dataset[i] for i in range(len(dataset))]
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


def prediction_errors(dynamics: torch.nn.Module, trajectories: list[Trajectory], horizon: int) -> dict[str, Any]:
    k = int(getattr(dynamics, "history_length", 1))
    batch = _batch(ContextWindowDataset(trajectories, k, horizon))
    context, target = batch["context"].float(), batch["targets"].float()
    with torch.no_grad():
        predicted = rollout_with_context(dynamics, context, batch["past_actions"], batch["actions"])
    copy = context[:, -1:].expand_as(target)
    return {
        "num_windows": int(target.shape[0]),
        "model_mse": per_horizon_mse(predicted, target).tolist(),
        "model_cosine": per_horizon_cosine_distance(predicted, target).tolist(),
        "copy_mse": per_horizon_mse(copy, target).tolist(),
        "copy_cosine": per_horizon_cosine_distance(copy, target).tolist(),
    }


def run_prediction_evaluation(config: dict[str, Any]) -> Path:
    trained = load_trained(config)
    dynamics = trained["world_model"].dynamics.eval()
    horizons = sorted(require(config, "evaluation.prediction_horizons"))
    test = load_features(config, "test")
    results: dict[str, Any] = {"horizons": horizons, "split": "test"}
    groups = {"all": test, **{b: [t for t in test if t.behavior == b] for b in sorted({t.behavior for t in test})}}
    for name, trajectories in groups.items():
        errors = prediction_errors(dynamics, trajectories, max(horizons))
        # Keep only the requested horizons (index k-1 holds horizon k).
        results[name] = {
            key: [value[h - 1] for h in horizons] if isinstance(value, list) else value for key, value in errors.items()
        }
    path = model_dir(config) / "prediction.json"
    path.write_text(json.dumps(results, indent=2))
    return path
