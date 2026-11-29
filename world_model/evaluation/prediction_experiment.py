"""Experiment 1: feature-prediction error over the rollout horizon (held-out layouts).

For every test-split window (z_0, a_0..a_{K-1}, z_1..z_K) with
K = max(evaluation.prediction_horizons), the dynamics model rolls out
autoregressively from z_0. MSE and cosine distance are reported at each
horizon for:
  * the model;
  * the copy baseline z_hat_k = z_0 ("nothing changes"). A model that does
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

from world_model.data.dataset import WindowDataset
from world_model.data.trajectory import Trajectory, load_trajectories
from world_model.evaluation.prediction import per_horizon_cosine_distance, per_horizon_mse
from world_model.models.dynamics import rollout
from world_model.training.run import load_trained, run_dir
from world_model.utils.config import require


def _windows(trajectories: list[Trajectory], horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = WindowDataset(trajectories, horizon)
    items = [dataset[i] for i in range(len(dataset))]
    return torch.stack([x["observations"] for x in items]).float(), torch.stack([x["actions"] for x in items])


def prediction_errors(dynamics: torch.nn.Module, trajectories: list[Trajectory], horizon: int) -> dict[str, list]:
    features, actions = _windows(trajectories, horizon)
    with torch.no_grad():
        predicted = rollout(dynamics, features[:, 0], actions)
    target = features[:, 1:]
    copy = features[:, :1].expand_as(target)
    return {
        "num_windows": int(features.shape[0]),
        "model_mse": per_horizon_mse(predicted, target).tolist(),
        "model_cosine": per_horizon_cosine_distance(predicted, target).tolist(),
        "copy_mse": per_horizon_mse(copy, target).tolist(),
        "copy_cosine": per_horizon_cosine_distance(copy, target).tolist(),
    }


def run_prediction_evaluation(config: dict[str, Any]) -> Path:
    directory = run_dir(config)
    trained = load_trained(directory)
    dynamics = trained["world_model"].dynamics.eval()
    horizons = sorted(require(config, "evaluation.prediction_horizons"))
    test, _ = load_trajectories(directory / "features" / "test.npz")
    results: dict[str, Any] = {"horizons": horizons, "split": "test"}
    groups = {"all": test, **{b: [t for t in test if t.behavior == b] for b in sorted({t.behavior for t in test})}}
    for name, trajectories in groups.items():
        errors = prediction_errors(dynamics, trajectories, max(horizons))
        # Keep only the requested horizons (index k-1 holds horizon k).
        results[name] = {
            key: [value[h - 1] for h in horizons] if isinstance(value, list) else value for key, value in errors.items()
        }
    path = directory / "prediction.json"
    path.write_text(json.dumps(results, indent=2))
    return path
