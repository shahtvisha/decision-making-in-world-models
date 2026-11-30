"""Train the dynamics model with rollout-loss horizon K = 8 against the K = 4 baseline, one seed (docs/dynamics_k8_spec.md).

Conditions in `dynamics_k8.conditions` (name: rollout_steps). Everything except K is the core-suite setting: the
seed's cached encoder features, architecture, initialization (`seed_everything(seed)` then `build_dynamics`), Adam
settings, batch size, patience and epoch cap. The optimizer-update budget is matched: every epoch is exactly the
number of batches of one K = `budget_rollout_steps` pass. `k4_check` must reproduce the core-suite `current_K4`
checkpoint bit for bit, which validates the code path. Only the dynamics model is trained.

Usage (from the repository root):
    python -m scripts.train_dynamics_k8 --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <dynamics_k8.output_root>/<run_name>/<condition>/{dynamics.pt, summary.json, train_metrics.jsonl, config.yaml}.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from world_model.data.dataset import ContextWindowDataset
from world_model.models.dynamics import count_parameters
from world_model.training.loop import evaluate_loss, make_loader
from world_model.training.run import build_dynamics, load_features, model_dir
from world_model.training.train_dynamics import rollout_loss, train_dynamics
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import config_from_cli, get, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything

EVAL_K = (4, 8)  # validation losses reported for every model at both horizons


def state_hash(model: torch.nn.Module) -> str:
    """SHA-256 of the parameters in state-dict order (identical initializations give identical hashes)."""
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    torch.set_num_threads(1)
    spec, dyn_cfg = require(config, "dynamics_k8"), require(config, "training.dynamics")
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    batch_size = int(dyn_cfg["batch_size"])
    train, val = load_features(config, "train"), load_features(config, "val")
    reference = load_checkpoint(model_dir(config) / "dynamics.pt")["model"]
    if int(dyn_cfg["rollout_steps"]) != int(spec["budget_rollout_steps"]):
        raise ValueError(f"the base model must be the K = {spec['budget_rollout_steps']} baseline, "
                         f"got training.dynamics.rollout_steps = {dyn_cfg['rollout_steps']}")
    history = int(require(config, "dynamics.history_length"))
    batches_per_epoch = math.ceil(len(ContextWindowDataset(train, history, int(spec["budget_rollout_steps"]))) / batch_size)
    for name, k in spec["conditions"].items():
        out = Path(spec["output_root"]) / run / name
        if (out / "summary.json").exists():
            print(f"skip {out} (exists)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        seed_everything(seed, bool(get(config, "reproducibility.deterministic_algorithms")))
        dynamics = build_dynamics(config, train[0].observations.shape[1], len(require(config, "environment.action_ids")))
        init_hash = state_hash(dynamics)
        start = time.perf_counter()
        best = train_dynamics(dynamics, train, val, int(k), dyn_cfg["epochs"], batch_size, dyn_cfg["learning_rate"],
                              dyn_cfg["weight_decay"], seed, MetricsWriter(out / "train_metrics.jsonl"),
                              patience=dyn_cfg.get("patience"), batches_per_epoch=batches_per_epoch)
        seconds = time.perf_counter() - start
        windows = len(ContextWindowDataset(train, history, int(k)))
        summary = {"condition": name, "rollout_steps": int(k), "dynamics": best, "parameters": count_parameters(dynamics),
                   "init_hash": init_hash, "train_windows": windows, "batches_per_pass": math.ceil(windows / batch_size),
                   "updates_per_epoch": batches_per_epoch, "updates": best["epochs_run"] * batches_per_epoch,
                   "rollout_steps_per_update_max": batch_size * int(k), "train_seconds": seconds,
                   "val_loss_by_k": {str(e): evaluate_loss(dynamics, make_loader(ContextWindowDataset(val, history, e),
                                                                                  batch_size, shuffle=False, seed=seed),
                                                           lambda b: rollout_loss(dynamics, b)) for e in EVAL_K}}
        if int(k) == int(spec["budget_rollout_steps"]):  # the reproduction check of the new code path
            summary["equals_core_checkpoint"] = all(torch.equal(reference[key], v) for key, v in dynamics.state_dict().items())
            if not summary["equals_core_checkpoint"]:
                raise AssertionError("K = 4 retrain through the matched-update loop does not reproduce current_K4")
        save_config(config, out / "config.yaml")
        save_checkpoint(out / "dynamics.pt", dynamics, step=best["epochs_run"], config=config, metadata=collect_run_metadata())
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"{run} {name}: epochs {best['epochs_run']} updates {summary['updates']} converged={best['converged']} "
              f"val {best['val_loss']:.5f} val_by_k {summary['val_loss_by_k']} {seconds:.0f}s init {init_hash[:12]}", flush=True)


if __name__ == "__main__":
    main()
