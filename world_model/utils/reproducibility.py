"""Seeding and run metadata.

Prefer explicit `np.random.Generator` / `torch.Generator` objects passed to
the code that needs randomness (the oracle does this). `seed_everything`
covers the global RNGs that libraries use implicitly.
"""

from __future__ import annotations

import platform
import random
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from typing import Any

import numpy as np
import torch

from world_model.utils.config import REPO_ROOT

TRACKED_PACKAGES = ("numpy", "torch", "PyYAML")


def seed_everything(seed: int, deterministic_algorithms: bool = False) -> None:
    """Seed Python, NumPy, and torch (CPU and all CUDA devices) global RNGs.

    `deterministic_algorithms=True` makes torch raise on non-deterministic
    kernels. On CUDA this also requires the CUBLAS_WORKSPACE_CONFIG
    environment variable to be set before the process starts.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- seeding the legacy global RNG is the point here
    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.use_deterministic_algorithms(deterministic_algorithms)


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def git_state() -> dict[str, Any]:
    """Commit hash and dirty flag. A missing repo or commit is reported, not hidden."""
    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError) as err:
        return {"commit": None, "dirty": None, "error": f"git unavailable: {err}"}


def package_versions(packages: Sequence[str] = TRACKED_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_run_metadata(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Everything needed to trace a run back to code and environment."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "command": list(sys.argv if argv is None else argv),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "cuda": torch.version.cuda,
        "git": git_state(),
    }
