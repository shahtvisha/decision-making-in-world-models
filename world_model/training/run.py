"""Train world models: a shared *base* per (observation setting, seed), plus one or more dynamics models.

Layout:
    outputs/<run_name>/                     base: shared by every dynamics model of this seed
        base_config.yaml, base_metadata.json, base_metrics.jsonl, base_summary.json
        encoder.pt, heads.pt                frozen encoder; termination/value heads (the shared objective)
        features/{train,val,test}.npz       cached standardized features
    outputs/<run_name>/models/<model_name>/ one dynamics model
        config.yaml, metadata.json, train_metrics.jsonl, train_summary.json, dynamics.pt

Sharing the encoder and heads within a seed keeps the representation and the
planning objective identical across dynamics conditions (current frame vs.
history, K = 1 vs. 4). Differences between those conditions are therefore
attributable to the dynamics model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from world_model.data.trajectory import Trajectory, load_trajectories, save_trajectories
from world_model.models.dynamics import build_dynamics, count_parameters
from world_model.models.encoder import build_encoder, freeze_module
from world_model.models.heads import TerminationHead, ValueHead
from world_model.models.world_model import WorldModel
from world_model.training.train_dynamics import train_dynamics
from world_model.training.train_encoder import encode_trajectories, train_autoencoder
from world_model.training.train_heads import train_heads
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import get, load_yaml, require, save_config
from world_model.utils.logging import MetricsWriter, get_logger
from world_model.utils.reproducibility import collect_run_metadata, seed_everything

SPLITS = ("train", "val", "test")
BASE_SECTIONS = ("environment", "task", "encoder", "heads", "data")


def run_dir(config: dict[str, Any]) -> Path:
    return Path(require(config, "logging.output_root")) / require(config, "logging.run_name")


def model_dir(config: dict[str, Any]) -> Path:
    return run_dir(config) / "models" / require(config, "logging.model_name")


def dataset_dir(config: dict[str, Any]) -> Path:
    return Path(require(config, "data.root")) / require(config, "data.dataset_id")


def _base_key(config: dict[str, Any]) -> dict[str, Any]:
    key = {section: config[section] for section in BASE_SECTIONS}
    key["seed"] = config["reproducibility"]["seed"]
    key["training"] = {"encoder": config["training"]["encoder"], "heads": config["training"]["heads"]}
    return key


def check_base_matches(config: dict[str, Any], directory: Path) -> None:
    saved = load_yaml(directory / "base_config.yaml")
    if _base_key(saved) != _base_key(config):
        raise ValueError(f"{directory}: base was trained with a different environment/task/encoder/heads/data/seed")


def build_heads(config: dict[str, Any], feature_dim: int, num_actions: int) -> tuple[TerminationHead, ValueHead]:
    hidden = require(config, "heads.hidden_dims")
    return TerminationHead(feature_dim, num_actions, hidden), ValueHead(feature_dim, hidden)


def train_base(config: dict[str, Any]) -> Path:
    """Encoder (autoencoder, frozen) -> cached features -> termination/value heads."""
    logger = get_logger()
    out = run_dir(config)
    if (out / "heads.pt").exists():
        check_base_matches(config, out)
        logger.info("reusing base %s", out)
        return out
    seed = int(require(config, "reproducibility.seed"))
    seed_everything(seed, bool(get(config, "reproducibility.deterministic_algorithms")))
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "base_config.yaml")
    (out / "base_metadata.json").write_text(json.dumps(collect_run_metadata(), indent=2))
    writer = MetricsWriter(out / "base_metrics.jsonl")
    data = {split: load_trajectories(dataset_dir(config) / f"{split}.npz")[0] for split in SPLITS}
    image_size = tuple(data["train"][0].observations.shape[1:3])
    num_actions = len(require(config, "environment.action_ids"))
    enc_cfg, head_cfg = require(config, "training.encoder"), require(config, "training.heads")

    logger.info("training encoder on %d train episodes", len(data["train"]))
    encoder = build_encoder(config, image_size)
    encoder_best = train_autoencoder(
        encoder, require(config, "encoder.channels"), data["train"], data["val"], enc_cfg["epochs"],
        enc_cfg["batch_size"], enc_cfg["learning_rate"], seed, writer,
        max_fraction_unexplained=float(enc_cfg["max_fraction_unexplained"]), patience=enc_cfg.get("patience"),
    )
    freeze_module(encoder)
    save_checkpoint(out / "encoder.pt", encoder, step=0, config=config, metadata={"image_size": list(image_size)})
    features = {split: encode_trajectories(encoder, data[split], enc_cfg["batch_size"]) for split in SPLITS}
    for split in SPLITS:
        save_trajectories(out / "features" / f"{split}.npz", features[split], {"split": split})

    logger.info("training termination and value heads")
    termination, value = build_heads(config, encoder.feature_shape[0], num_actions)
    heads_best = train_heads(termination, value, features["train"], features["val"],
                             float(require(config, "task.discount")), head_cfg["epochs"], head_cfg["batch_size"],
                             head_cfg["learning_rate"], seed, writer, patience=head_cfg.get("patience"))
    save_checkpoint(out / "heads.pt", torch.nn.ModuleDict({"termination": termination, "value": value}),
                    step=0, config=config, metadata={})
    (out / "base_summary.json").write_text(json.dumps({"encoder": encoder_best, **heads_best}, indent=2))
    return out


def load_features(config: dict[str, Any], split: str) -> list[Trajectory]:
    return load_trajectories(run_dir(config) / "features" / f"{split}.npz")[0]


def train_model(config: dict[str, Any]) -> Path:
    """Train one dynamics model on the base's cached features."""
    base = train_base(config)
    out = model_dir(config)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(require(config, "reproducibility.seed"))
    seed_everything(seed, bool(get(config, "reproducibility.deterministic_algorithms")))
    save_config(config, out / "config.yaml")
    (out / "metadata.json").write_text(json.dumps(collect_run_metadata(), indent=2))
    writer = MetricsWriter(out / "train_metrics.jsonl")
    train, val = load_features(config, "train"), load_features(config, "val")
    dyn_cfg = require(config, "training.dynamics")
    dynamics = build_dynamics(config, train[0].observations.shape[1], len(require(config, "environment.action_ids")))
    get_logger().info("training dynamics %s (%d parameters)", out.name, count_parameters(dynamics))
    best = train_dynamics(dynamics, train, val, dyn_cfg["rollout_steps"], dyn_cfg["epochs"], dyn_cfg["batch_size"],
                          dyn_cfg["learning_rate"], dyn_cfg["weight_decay"], seed, writer,
                          patience=dyn_cfg.get("patience"))
    save_checkpoint(out / "dynamics.pt", dynamics, step=0, config=config, metadata={"base": str(base)})
    summary = {"dynamics": best, "parameters": count_parameters(dynamics)}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return out


def train_world_model(config: dict[str, Any]) -> Path:
    """Base (if missing) and then the dynamics model named by `logging.model_name`."""
    return train_model(config)


def load_base(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    encoder_ckpt = load_checkpoint(directory / "encoder.pt")
    config = encoder_ckpt["config"]
    encoder = build_encoder(config, tuple(encoder_ckpt["metadata"]["image_size"]))
    encoder.load_state_dict(encoder_ckpt["model"])
    freeze_module(encoder)
    termination, value = build_heads(config, encoder.feature_shape[0], len(require(config, "environment.action_ids")))
    heads = torch.nn.ModuleDict({"termination": termination, "value": value})
    heads.load_state_dict(load_checkpoint(directory / "heads.pt")["model"])
    return {"config": config, "encoder": encoder, "termination": termination.eval(), "value": value.eval()}


def load_trained(config: dict[str, Any]) -> dict[str, Any]:
    """Reload the base and the dynamics model named in `config`, using their *saved* configs."""
    base = load_base(run_dir(config))
    model_ckpt = load_checkpoint(model_dir(config) / "dynamics.pt")
    model_config = model_ckpt["config"]
    dynamics = build_dynamics(model_config, base["encoder"].feature_shape[0],
                              len(require(model_config, "environment.action_ids")))
    dynamics.load_state_dict(model_ckpt["model"])
    return {**base, "config": model_config,
            "world_model": WorldModel(base["encoder"], dynamics.eval(), freeze_encoder=True).eval()}
