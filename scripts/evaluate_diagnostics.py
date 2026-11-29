"""Base-level diagnostics for one (observation setting, seed): representation probes,
perfect-dynamics factorial cells, and the observation-constrained reference agent.

Usage (from the repository root):
    python -m scripts.evaluate_diagnostics --experiment configs/experiments/<name>.yaml [key.path=value ...]

Requires the base (encoder + heads) from scripts/train_world_model.py.
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.evaluation.planning_experiment import run_base_diagnostics
from world_model.evaluation.probes import run_probe_evaluation
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    print(run_probe_evaluation(config))
    print(run_base_diagnostics(config))


if __name__ == "__main__":
    main()
