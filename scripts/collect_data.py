"""Collect agent-visible trajectories.

Usage (from the repository root):
    python -m scripts.collect_data --experiment configs/experiments/<name>.yaml [key.path=value ...]

Thin entry point: it resolves the config and calls `world_model.data.collection.collect_dataset`.
That function is not implemented yet and raises NotImplementedError.
"""

from __future__ import annotations

from collections.abc import Sequence

from world_model.data.collection import collect_dataset
from world_model.utils.config import config_from_cli


def main(argv: Sequence[str] | None = None) -> None:
    collect_dataset(config_from_cli(argv, description=__doc__))


if __name__ == "__main__":
    main()
