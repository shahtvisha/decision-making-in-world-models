"""Trace, validate and view selected evaluation episodes of one trained model (deployable cell).

Usage (from the repository root), with the same overrides that identify the trained model:
    python -m scripts.inspect_episodes --experiment configs/experiments/core_egocentric.yaml --horizon 4 \
        reproducibility.seed=0 logging.run_name=egocentric_seed0 logging.model_name=current_K1 \
        dynamics.history_length=1 training.dynamics.rollout_steps=1

Episodes are chosen by a fixed rule (`--per-category` per category, seeded; see
`inspection.select_episodes`), or given explicitly with `--env-seeds 4520,4521`.
Torch runs single-threaded, as in the core suite (OMP_NUM_THREADS=1), so the
re-run reproduces the logged floating-point results.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from world_model.evaluation.inspection_run import run_inspection
from world_model.utils.config import load_config


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--env-seeds", type=lambda v: [int(x) for x in v.split(",")], default=None,
                        help="comma-separated env seeds (default: rule-based selection)")
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--error-reference", choices=("model", "copy"), default="model",
                        help="test-split one-step MSE the threshold is relative to: the model's own, or the copy baseline")
    parser.add_argument("--error-threshold-ratio", type=float, default=2.0,
                        help="significant one-step error = ratio x the reference test MSE at h=1")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    out = run_inspection(load_config(args.experiment, args.overrides), args.horizon, args.env_seeds,
                         args.per_category, args.selection_seed, args.error_threshold_ratio,
                         args.error_reference)
    print(out / "index.html")


if __name__ == "__main__":
    main()
