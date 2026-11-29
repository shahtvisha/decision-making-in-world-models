"""Retrain the value head with added expert-episode labels, one seed (docs/value_labels_spec.md).

The added episodes (scripts.collect_value_labels) are encoded with the seed's frozen encoder. For each
multiplier m in `value_labels.multipliers`, the head is trained on the base labelled states plus the
first added episodes that reach m x the base label count (validation likewise), with the existing
objective (`train_value_head`, ranking weight 0) and `seed_everything(seed)` before building.
m = 0 is the baseline A'; it is checked to equal the ranking experiment's A' head bit for bit.

Usage (from the repository root):
    python -m scripts.train_value_labels --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_labels.output_root>/<run_name>/{features/,m<m>/{value.pt,summary.json,...}}.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch

from scripts.collect_value_labels import num_labels
from world_model.data.trajectory import Trajectory, load_trajectories, save_trajectories
from world_model.training.run import build_heads, load_base, load_features, run_dir
from world_model.training.train_encoder import encode_trajectories
from world_model.training.value_ranking import train_value_head
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import config_from_cli, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def label_prefix(trajectories: Sequence[Trajectory], target: int) -> list[Trajectory]:
    """The first episodes (collection order) whose labels reach `target`; [] for target 0."""
    out, labels = [], 0
    for t in trajectories:
        if labels >= target:
            break
        out.append(t)
        labels += num_labels(t)
    if labels < target:
        raise ValueError(f"only {labels} added labels available, {target} requested")
    return out


def added_features(config: dict, out: Path, split: str) -> list[Trajectory]:
    """Added episodes as standardized features of this seed's encoder (cached)."""
    path = out / "features" / f"{split}.npz"
    if not path.exists():
        vl = require(config, "value_labels")
        raw = load_trajectories(Path(require(config, "data.root")) / vl["dataset_id"] / f"{split}.npz")[0]
        encoder = load_base(run_dir(config))["encoder"]
        save_trajectories(path, encode_trajectories(encoder, raw, int(require(config, "training.encoder.batch_size"))),
                          {"split": split, "source": vl["dataset_id"]})
    return load_trajectories(path)[0]


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    torch.set_num_threads(1)
    vl, heads = require(config, "value_labels"), require(config, "training.heads")
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    out = Path(vl["output_root"]) / run
    base = {s: load_features(config, s) for s in ("train", "val")}
    added = {s: added_features(config, out, s) for s in ("train", "val")}
    base_count = {s: sum(num_labels(t) for t in base[s]) for s in base}
    discount = float(require(config, "task.discount"))
    for m in vl["multipliers"]:
        cell = out / f"m{m}"
        if (cell / "summary.json").exists():
            print(f"skip {cell} (exists)")
            continue
        cell.mkdir(parents=True, exist_ok=True)
        train = base["train"] + label_prefix(added["train"], int(m) * base_count["train"])
        val = base["val"] + label_prefix(added["val"], int(m) * base_count["val"])
        seed_everything(seed)  # identical initialization and batch-order seed for every multiplier
        _, value = build_heads(config, train[0].observations.shape[1], len(require(config, "environment.action_ids")))
        rank = require(config, "value_ranking")  # weight 0: the ranking constants are unused (MSE only)
        summary = train_value_head(value, train, val, discount, 0.0, float(rank["temperature"]),
                                   float(rank["tie_tolerance"]), heads["epochs"], heads["batch_size"],
                                   heads["learning_rate"], seed, MetricsWriter(cell / "train_metrics.jsonl"),
                                   heads.get("patience"))
        summary.update({"multiplier": m, "train_labels": sum(num_labels(t) for t in train),
                        "val_labels": sum(num_labels(t) for t in val)})
        if m == 0:  # must be the ranking experiment's A' (same data, initialization and order)
            ref = load_checkpoint(Path(require(config, "value_ranking.output_root")) / run / "w0" / "value.pt")["model"]
            summary["equals_A_prime"] = all(torch.equal(ref[k], v) for k, v in value.state_dict().items())
            if not summary["equals_A_prime"]:
                raise AssertionError("m = 0 does not reproduce A': the baseline pipeline has changed")
        save_config(config, cell / "config.yaml")
        save_checkpoint(cell / "value.pt", value, step=summary["epochs_run"], config=config,
                        metadata=collect_run_metadata())
        (cell / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"m={m}: train labels {summary['train_labels']}, val MSE {summary['val_mse']:.5f}, "
              f"epochs {summary['epochs_run']} converged={summary['converged']}", flush=True)


if __name__ == "__main__":
    main()
