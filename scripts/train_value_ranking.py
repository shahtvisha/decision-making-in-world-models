"""Retrain the value head for every ranking weight in `value_ranking.weight_grid` (one seed).

Everything except the value head is reused from the core-suite base (encoder, cached features,
termination head). Each weight starts from the same initialization and batch order.

Usage (from the repository root):
    python -m scripts.train_value_ranking --experiment configs/experiments/value_ranking_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_ranking.output_root>/<run_name>/w<weight>/{value.pt,summary.json,train_metrics.jsonl,config.yaml}.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch

from world_model.training.run import build_heads, load_features
from world_model.training.value_ranking import train_value_head
from world_model.utils.checkpoint import save_checkpoint
from world_model.utils.config import config_from_cli, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def weight_dir(config: dict, weight: float) -> Path:
    return Path(require(config, "value_ranking.output_root")) / require(config, "logging.run_name") / f"w{weight:g}"


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    torch.set_num_threads(1)
    seed = int(require(config, "reproducibility.seed"))
    rank, heads = require(config, "value_ranking"), require(config, "training.heads")
    train, val = load_features(config, "train"), load_features(config, "val")
    for weight in rank["weight_grid"]:
        out = weight_dir(config, float(weight))
        if (out / "summary.json").exists():
            print(f"skip {out} (exists)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        seed_everything(seed)  # identical initialization and batch order for every weight
        _, value = build_heads(config, train[0].observations.shape[1], len(require(config, "environment.action_ids")))
        summary = train_value_head(value, train, val, float(require(config, "task.discount")), float(weight),
                                   float(rank["temperature"]), float(rank["tie_tolerance"]), heads["epochs"],
                                   heads["batch_size"], heads["learning_rate"], seed,
                                   MetricsWriter(out / "train_metrics.jsonl"), heads.get("patience"))
        save_config(config, out / "config.yaml")
        save_checkpoint(out / "value.pt", value, step=summary["epochs_run"], config=config,
                        metadata=collect_run_metadata())
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"w={weight:g}: val MSE {summary['val_mse']:.5f}, val pair acc {summary['val_pair_accuracy']:.3f}, "
              f"epochs {summary['epochs_run']} converged={summary['converged']}")


if __name__ == "__main__":
    main()
