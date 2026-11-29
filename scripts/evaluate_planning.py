"""Experiments 2, 3, 6: closed-loop MPC decision quality per planning horizon (regret, ranking, decomposition).

Usage (from the repository root):
    python -m scripts.evaluate_planning --experiment configs/experiments/<name>.yaml [key.path=value ...]

Requires a trained run (scripts/train_world_model.py) with the same config.
Thin entry point: it resolves the config and calls
`world_model.evaluation.planning_experiment.run_planning_evaluation`.
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.evaluation.planning_experiment import run_perfect_dynamics_control, run_planning_evaluation
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_cli(argv, description=__doc__)
    print(run_planning_evaluation(config))
    print(run_perfect_dynamics_control(config))  # same episodes, true future latents: perfect-dynamics bound


if __name__ == "__main__":
    main()
