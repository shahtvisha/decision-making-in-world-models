"""Collect value diagnostics (docs/value_diagnostics_spec.md) for one trained model and seed.

Usage (from the repository root):
    python -m scripts.run_value_diagnostics --experiment configs/experiments/core_topdown.yaml \
        --horizons 1,4,8 --out outputs/value_diagnostics/topdown_seed0 \
        reproducibility.seed=0 logging.run_name=topdown_seed0 logging.model_name=current_K4 \
        dynamics.history_length=1 training.dynamics.rollout_steps=4
Torch runs single-threaded, as in the core suite, so the re-run reproduces the logged metrics.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from world_model.evaluation.value_diagnostics import run_value_diagnostics
from world_model.utils.config import load_config


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--horizons", type=lambda v: [int(x) for x in v.split(",")], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--value-checkpoint", type=Path, default=None,
                        help="retrained value head to substitute (e.g. outputs/value_ranking/<run>/w0.003/value.pt)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = run_value_diagnostics(load_config(args.experiment, args.overrides), args.horizons, args.out,
                                   args.value_checkpoint)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
