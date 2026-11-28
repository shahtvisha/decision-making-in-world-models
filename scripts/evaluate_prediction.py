"""Evaluate feature-prediction error per horizon.

Usage (from the repository root):
    python -m scripts.evaluate_prediction --experiment configs/experiments/<name>.yaml [key.path=value ...]

Thin entry point: it resolves the config and calls `world_model.evaluation.prediction.run_prediction_evaluation`.
That function is not implemented yet and raises NotImplementedError.
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.evaluation.prediction import run_prediction_evaluation
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    run_prediction_evaluation(config_from_cli(argv, description=__doc__))


if __name__ == "__main__":
    main()
