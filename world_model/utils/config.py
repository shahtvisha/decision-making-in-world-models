"""YAML configuration with strict overrides.

A run's config is `configs/default.yaml`, overridden by an optional
experiment file, overridden by optional `key.path=value` command-line
arguments (RayZer-style dotted overrides).

Merging is strict: an override may only set keys that already exist in
`default.yaml`. This catches typos that would otherwise be silently ignored
and keeps `default.yaml` the single list of every setting. Placeholders are
`null`; code that needs a value calls `require`, which fails loudly on null.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file whose top level is a mapping (empty file -> {})."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def merge_strict(base: dict[str, Any], override: dict[str, Any], _prefix: str = "") -> dict[str, Any]:
    """Return a copy of `base` with `override` applied recursively.

    Raises KeyError for keys absent from `base`, and TypeError when an
    override tries to replace a whole section with a non-mapping.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        path = f"{_prefix}{key}"
        if key not in merged:
            raise KeyError(f"Unknown config key '{path}'. Declare it in configs/default.yaml first.")
        if isinstance(merged[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"'{path}' is a config section; cannot replace it with {value!r}")
            merged[key] = merge_strict(merged[key], value, f"{path}.")
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_override(text: str) -> dict[str, Any]:
    """Turn 'a.b.c=value' into {'a': {'b': {'c': value}}}; value is parsed as YAML."""
    if "=" not in text:
        raise ValueError(f"Override must look like key.path=value, got {text!r}")
    dotted, raw_value = text.split("=", 1)
    keys = dotted.strip().split(".")
    if not all(keys):
        raise ValueError(f"Malformed override key in {text!r}")
    nested: dict[str, Any] = {keys[-1]: yaml.safe_load(raw_value)}
    for key in reversed(keys[:-1]):
        nested = {key: nested}
    return nested


def load_config(
    experiment: str | Path | None = None,
    overrides: Sequence[str] = (),
    base: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Resolve a config: base <- experiment file <- dotted overrides."""
    config = load_yaml(base)
    if experiment is not None:
        config = merge_strict(config, load_yaml(experiment))
    for text in overrides:
        config = merge_strict(config, parse_override(text))
    return config


def get(config: dict[str, Any], dotted: str) -> Any:
    """Look up 'a.b.c'. Raises KeyError naming the missing path."""
    node: Any = config
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"Config key '{dotted}' not found")
        node = node[key]
    return node


def require(config: dict[str, Any], dotted: str) -> Any:
    """Like `get`, but a null (unset placeholder) value is an error."""
    value = get(config, dotted)
    if value is None:
        raise ValueError(
            f"Config value '{dotted}' is required but unset (null in configs/default.yaml). "
            "Set it in an experiment config or with an override."
        )
    return value


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """Write the resolved config, e.g. into a run's output directory."""
    with open(path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def config_from_cli(argv: Sequence[str] | None = None, description: str | None = None) -> dict[str, Any]:
    """Shared CLI for scripts: `--experiment FILE` plus `key.path=value` overrides."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--experiment", type=Path, default=None, help="experiment YAML overriding defaults")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. planning.horizon=4")
    args = parser.parse_args(argv)
    return load_config(args.experiment, args.overrides)
