"""Train the action-conditioned dynamics predictor.

Usage (from the repository root):
    python -m scripts.train_world_model --experiment configs/experiments/<name>.yaml [key.path=value ...]

Thin entry point: it resolves the config and calls `world_model.training.train_dynamics.train`.
That function is not implemented yet and raises NotImplementedError.
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.training.train_dynamics import train
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    train(config_from_cli(argv, description=__doc__))


if __name__ == "__main__":
    main()
