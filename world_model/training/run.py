"""Train a world model end to end: encoder (AE) -> cached features -> dynamics -> heads.

Everything lands in outputs/<run_name>/:
    config.yaml, metadata.json    resolved config, git commit, packages, command
    encoder.pt, dynamics.pt, heads.pt
    features/{train,val,test}.npz cached standardized features (same format as trajectories)
    train_metrics.jsonl           per-epoch losses
    train_summary.json            best validation losses

The heads are trained on *true* features only, so they are a fixed objective
shared by every dynamics model trained against this encoder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from world_model.data.trajectory import load_trajectories, save_trajectories
from world_model.models.dynamics import build_dynamics
from world_model.models.encoder import build_encoder, freeze_module
from world_model.models.heads import TerminationHead, ValueHead
from world_model.models.world_model import WorldModel
from world_model.training.train_dynamics import train_dynamics
from world_model.training.train_encoder import encode_trajectories, train_autoencoder
from world_model.training.train_heads import train_heads
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import get, require, save_config
from world_model.utils.logging import MetricsWriter, get_logger
from world_model.utils.reproducibility import collect_run_metadata, seed_everything

SPLITS = ("train", "val", "test")


def run_dir(config: dict[str, Any]) -> Path:
    return Path(require(config, "logging.output_root")) / require(config, "logging.run_name")


def dataset_dir(config: dict[str, Any]) -> Path:
    return Path(require(config, "data.root")) / require(config, "data.dataset_id")


def train_world_model(config: dict[str, Any]) -> Path:
    """Run every training stage and return the run directory."""
    logger = get_logger()
    if int(require(config, "dynamics.history_length")) != 1:
        raise NotImplementedError("history-based dynamics are the next milestone; set dynamics.history_length=1")
    seed = int(require(config, "reproducibility.seed"))
    seed_everything(seed, bool(get(config, "reproducibility.deterministic_algorithms")))
    out = run_dir(config)
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    metadata = collect_run_metadata()
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    writer = MetricsWriter(out / "train_metrics.jsonl")

    data = {split: load_trajectories(dataset_dir(config) / f"{split}.npz")[0] for split in SPLITS}
    image_size = tuple(data["train"][0].observations.shape[1:3])
    num_actions = len(require(config, "environment.action_ids"))
    enc_cfg, dyn_cfg, head_cfg = (require(config, f"training.{k}") for k in ("encoder", "dynamics", "heads"))

    logger.info("training encoder on %d train episodes", len(data["train"]))
    encoder = build_encoder(config, image_size)
    encoder_best = train_autoencoder(encoder, require(config, "encoder.channels"), data["train"], data["val"],
                                     enc_cfg["epochs"], enc_cfg["batch_size"], enc_cfg["learning_rate"], seed, writer,
                                     max_fraction_unexplained=float(enc_cfg["max_fraction_unexplained"]))
    freeze_module(encoder)
    save_checkpoint(out / "encoder.pt", encoder, step=0, config=config, metadata={"image_size": list(image_size)})

    features = {}
    for split in SPLITS:
        features[split] = encode_trajectories(encoder, data[split], enc_cfg["batch_size"])
        save_trajectories(out / "features" / f"{split}.npz", features[split], {"split": split})

    logger.info("training dynamics")
    dynamics = build_dynamics(config, encoder.feature_shape[0], num_actions)
    dynamics_best = train_dynamics(dynamics, features["train"], features["val"], dyn_cfg["rollout_steps"],
                                   dyn_cfg["epochs"], dyn_cfg["batch_size"], dyn_cfg["learning_rate"],
                                   dyn_cfg["weight_decay"], seed, writer)
    save_checkpoint(out / "dynamics.pt", dynamics, step=0, config=config, metadata={})

    logger.info("training termination and value heads")
    termination, value = build_heads(config, encoder.feature_shape[0], num_actions)
    heads_best = train_heads(termination, value, features["train"], features["val"],
                             float(require(config, "task.discount")), head_cfg["epochs"], head_cfg["batch_size"],
                             head_cfg["learning_rate"], seed, writer)
    save_checkpoint(out / "heads.pt", torch.nn.ModuleDict({"termination": termination, "value": value}),
                    step=0, config=config, metadata={})

    summary = {"encoder": encoder_best, "dynamics": dynamics_best, **heads_best}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("done: %s", out)
    return out


def build_heads(config: dict[str, Any], feature_dim: int, num_actions: int) -> tuple[TerminationHead, ValueHead]:
    hidden = require(config, "heads.hidden_dims")
    return TerminationHead(feature_dim, num_actions, hidden), ValueHead(feature_dim, hidden)


def load_trained(directory: str | Path) -> dict[str, Any]:
    """Reload a trained run using its *saved* config (not the caller's)."""
    directory = Path(directory)
    encoder_ckpt = load_checkpoint(directory / "encoder.pt")
    config = encoder_ckpt["config"]
    image_size = tuple(encoder_ckpt["metadata"]["image_size"])
    num_actions = len(require(config, "environment.action_ids"))
    encoder = build_encoder(config, image_size)
    encoder.load_state_dict(encoder_ckpt["model"])
    dynamics = build_dynamics(config, encoder.feature_shape[0], num_actions)
    dynamics.load_state_dict(load_checkpoint(directory / "dynamics.pt")["model"])
    termination, value = build_heads(config, encoder.feature_shape[0], num_actions)
    heads = torch.nn.ModuleDict({"termination": termination, "value": value})
    heads.load_state_dict(load_checkpoint(directory / "heads.pt")["model"])
    return {
        "config": config,
        "world_model": WorldModel(encoder, dynamics, freeze_encoder=True).eval(),
        "termination": termination.eval(),
        "value": value.eval(),
    }
