"""Retrain the value head with added start-state labels, one seed (docs/value_startlabels_spec.md).

The start-state observations are encoded with the seed's frozen encoder. Only `observations` and
`returns` are read: the audit file (pose, layout, V*) is never opened here. For each multiplier m,
the head is trained on the base labelled states followed by the first m x (base count) start states
(validation likewise), with the existing MSE objective and settings and `seed_everything(seed)`
before building. m = 0 must reproduce the ranking experiment's A' head bit for bit.

Usage (from the repository root):
    python -m scripts.train_start_labels --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_startlabels.output_root>/<run_name>/{features/,s<m>/{value.pt,summary.json,...}}.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model.training.loop import fit, make_loader
from world_model.training.run import build_heads, load_base, load_features, run_dir
from world_model.training.train_encoder import encode_frames
from world_model.training.train_heads import StateValues
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import config_from_cli, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


class ValueExamples(Dataset):
    """Items {"z": (D,), "returns": ()}, the same item format as `StateValues`."""

    def __init__(self, z: torch.Tensor, g: torch.Tensor) -> None:
        if len(z) != len(g):
            raise ValueError(f"{len(z)} inputs vs {len(g)} labels")
        self.z, self.g = z, g

    def __len__(self) -> int:
        return len(self.g)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"z": self.z[i], "returns": self.g[i]}


def start_features(config: dict, out: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(features, labels) of the start states in collection order; features cached per seed."""
    sl = require(config, "value_startlabels")
    source = Path(require(config, "data.root")) / sl["dataset_id"] / f"{split}.npz"
    path = out / "features" / f"{split}.npz"
    if not path.exists():
        with np.load(source) as data:  # only the agent-visible fields
            frames, returns = data["observations"], data["returns"]
        encoder = load_base(run_dir(config))["encoder"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, z=encode_frames(encoder, frames, int(require(config, "training.encoder.batch_size"))),
                 returns=returns)
    with np.load(path) as data:
        return torch.as_tensor(data["z"]), torch.as_tensor(data["returns"], dtype=torch.float32)


def build(base: StateValues, start: tuple[torch.Tensor, torch.Tensor], n: int) -> ValueExamples:
    """Base labelled states first (in their order), then the first n start states."""
    z, g = start
    if n > len(g):
        raise ValueError(f"only {len(g)} start states available, {n} requested")
    return ValueExamples(torch.cat([base.z, z[:n]]), torch.cat([base.g, g[:n]]))


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    torch.set_num_threads(1)
    sl, heads = require(config, "value_startlabels"), require(config, "training.heads")
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    out = Path(sl["output_root"]) / run
    base = {s: StateValues(load_features(config, s), discount) for s in ("train", "val")}
    start = {s: start_features(config, out, s) for s in ("train", "val")}
    for m in sl["multipliers"]:
        cell = out / f"s{m}"
        if (cell / "summary.json").exists():
            print(f"skip {cell} (exists)")
            continue
        cell.mkdir(parents=True, exist_ok=True)
        train = build(base["train"], start["train"], int(m) * len(base["train"]))
        val = build(base["val"], start["val"], int(m) * len(base["val"]))
        seed_everything(seed)
        _, value = build_heads(config, train.z.shape[1], len(require(config, "environment.action_ids")))
        loss = lambda batch: torch.nn.functional.mse_loss(value(batch["z"]), batch["returns"])  # noqa: E731
        summary = fit(value, loss, make_loader(train, heads["batch_size"], True, seed),
                      make_loader(val, heads["batch_size"], False, seed), heads["epochs"], heads["learning_rate"],
                      MetricsWriter(cell / "train_metrics.jsonl"), tag=f"value_start_s{m}",
                      patience=heads.get("patience"))
        value.eval()
        with torch.no_grad():
            summary.update({"multiplier": m, "train_labels": len(train), "val_labels": len(val),
                            "val_mse": float(torch.nn.functional.mse_loss(value(val.z), val.g)),
                            "train_mse": float(torch.nn.functional.mse_loss(value(train.z), train.g))})
        if m == 0:
            ref = load_checkpoint(Path(require(config, "value_ranking.output_root")) / run / "w0" / "value.pt")["model"]
            summary["equals_A_prime"] = all(torch.equal(ref[k], v) for k, v in value.state_dict().items())
            if not summary["equals_A_prime"]:
                raise AssertionError("s0 does not reproduce A': the baseline pipeline differs")
        save_config(config, cell / "config.yaml")
        save_checkpoint(cell / "value.pt", value, step=summary["epochs_run"], config=config,
                        metadata=collect_run_metadata())
        (cell / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"s{m}: train labels {len(train)}, val MSE {summary['val_mse']:.5f}, epochs {summary['epochs_run']} "
              f"converged={summary['converged']}", flush=True)


if __name__ == "__main__":
    main()
