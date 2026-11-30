"""Train the blocked-forward dynamics variants, one seed (docs/dynamics_blocked_spec.md).

Conditions in `dynamics_blocked.conditions` (name: [window_weight, step_weight]). The baseline retrain
(weights 1, 1) must reproduce the core-suite `current_K4` checkpoint bit for bit; the variants use the same
code, data, seed and settings. Only the dynamics model is trained; the core suite is not touched.

Usage (from the repository root):
    python -m scripts.train_dynamics_blocked --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <dynamics_blocked.output_root>/<run_name>/<condition>/{dynamics.pt, summary.json, train_metrics.jsonl}.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from world_model.models.dynamics import count_parameters
from world_model.training.run import build_dynamics, load_features, model_dir
from world_model.training.train_dynamics import BlockedFlagWindows, blocked_forward_steps, train_dynamics
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import config_from_cli, get, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def blocked_shares(train, k: int, rollout_steps: int, forward_action: int, window_w: float, step_w: float) -> dict:
    """Share of sampled windows containing a blocked step, and share of loss weight on blocked steps."""
    ds = BlockedFlagWindows(train, k, rollout_steps, forward_action)
    has = ds.window_has_blocked()
    windows = float(has.mean() * window_w / (has.mean() * window_w + (1 - has.mean())))
    steps = np.concatenate([blocked_forward_steps(t, forward_action)[s:s + rollout_steps] for t in train
                            for s in range(t.num_steps - rollout_steps + 1)])
    loss = float(steps.mean() * step_w / (steps.mean() * step_w + (1 - steps.mean())))
    return {"windows_with_blocked": float(has.mean()), "blocked_steps": float(steps.mean()),
            "sampled_window_share": windows, "loss_weight_share": loss}


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    torch.set_num_threads(1)
    db, dyn_cfg = require(config, "dynamics_blocked"), require(config, "training.dynamics")
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    forward = int(db["forward_action"])
    train, val = load_features(config, "train"), load_features(config, "val")
    reference = load_checkpoint(model_dir(config) / "dynamics.pt")["model"]
    for name, (window_w, step_w) in db["conditions"].items():
        out = Path(db["output_root"]) / run / name
        if (out / "summary.json").exists():
            print(f"skip {out} (exists)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        seed_everything(seed, bool(get(config, "reproducibility.deterministic_algorithms")))
        dynamics = build_dynamics(config, train[0].observations.shape[1], len(require(config, "environment.action_ids")))
        best = train_dynamics(dynamics, train, val, dyn_cfg["rollout_steps"], dyn_cfg["epochs"], dyn_cfg["batch_size"],
                              dyn_cfg["learning_rate"], dyn_cfg["weight_decay"], seed, MetricsWriter(out / "train_metrics.jsonl"),
                              patience=dyn_cfg.get("patience"), blocked_window_weight=float(window_w),
                              blocked_step_weight=float(step_w), forward_action=forward)
        summary = {"condition": name, "window_weight": window_w, "step_weight": step_w, "dynamics": best,
                   "parameters": count_parameters(dynamics),
                   "blocked": blocked_shares(train, getattr(dynamics, "history_length", 1), dyn_cfg["rollout_steps"],
                                             forward, float(window_w), float(step_w))}
        if window_w == 1 and step_w == 1:  # the baseline retrain must be the core-suite checkpoint
            summary["equals_core_checkpoint"] = all(torch.equal(reference[k], v) for k, v in dynamics.state_dict().items())
            if not summary["equals_core_checkpoint"]:
                raise AssertionError("baseline retrain does not reproduce the core-suite current_K4 checkpoint")
        save_config(config, out / "config.yaml")
        save_checkpoint(out / "dynamics.pt", dynamics, step=best["epochs_run"], config=config, metadata=collect_run_metadata())
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"{name}: epochs {best['epochs_run']} converged={best['converged']} val {best['val_loss']:.5f} "
              f"shares {summary['blocked']}", flush=True)


if __name__ == "__main__":
    main()
