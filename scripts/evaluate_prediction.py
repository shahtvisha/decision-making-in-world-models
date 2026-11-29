"""Experiment 1: feature-prediction error per rollout horizon on held-out layouts.

Usage (from the repository root):
    python -m scripts.evaluate_prediction --experiment configs/experiments/<name>.yaml [key.path=value ...]

Requires a trained run (scripts/train_world_model.py) with the same config.
Thin entry point: it resolves the config and calls
`world_model.evaluation.prediction_experiment.run_prediction_evaluation`.
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.evaluation.prediction_experiment import run_prediction_evaluation
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    print(run_prediction_evaluation(config_from_cli(argv, description=__doc__)))


if __name__ == "__main__":
    main()
