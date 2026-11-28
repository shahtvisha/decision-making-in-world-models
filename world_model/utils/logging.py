"""Console logging and append-only JSONL metric files.

Plain files are enough until the project needs more; an external tracker can
be added later without changing what gets recorded.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


def get_logger(name: str = "world_model") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


class MetricsWriter:
    """Append one JSON object per line. NaN is written as `NaN` (readable by
    Python's json module), because undefined metrics, e.g. a rank
    correlation on tied values, must stay distinguishable from zero."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def read_metrics(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
