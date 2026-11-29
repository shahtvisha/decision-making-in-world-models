"""Train the action-conditioned dynamics predictor.

Usage (from the repository root):
    python -m scripts.train_world_model --experiment configs/experiments/<name>.yaml [key.path=value ...]

Thin entry point: it resolves the config and calls `world_model.training.run.train_world_model`
(encoder autoencoder -> cached features -> dynamics -> termination/value heads).
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.training.run import train_world_model
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    print(train_world_model(config_from_cli(argv, description=__doc__)))


if __name__ == "__main__":
    main()
