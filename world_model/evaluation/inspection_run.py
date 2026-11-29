"""Inspect selected evaluation episodes of one trained model: trace, validate, mark failures, write viewers.

Output layout (under the model directory):
    inspection/H{h}/manifest.json         selection rule, populations, per-episode checks and markers
    inspection/H{h}/index.html            list of inspected episodes with links
    inspection/H{h}/seed{env_seed}/trace.npz    every recorded array (full precision; the record)
    inspection/H{h}/seed{env_seed}/viewer.html  step-through viewer built from the trace
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.inspection import failure_markers, select_episodes, to_arrays, trace_episode, validate_trace
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.viewer import episode_viewer_html, index_html
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained, model_dir
from world_model.utils.config import require

CELL = "learned_dynamics_learned_value"


def _logged(planning_dir: Path, horizon: int) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    episodes_path = planning_dir / CELL / f"H{horizon}_episodes.json"
    steps_path = planning_dir / CELL / f"H{horizon}_steps.jsonl"
    if not episodes_path.exists() or not steps_path.exists():
        raise FileNotFoundError(f"no planning logs for H={horizon} under {planning_dir / CELL}; run evaluate_planning")
    steps: dict[int, list[dict[str, Any]]] = {}
    for line in steps_path.read_text().splitlines():
        row = json.loads(line)
        steps.setdefault(int(row["env_seed"]), []).append(row)
    return json.loads(episodes_path.read_text()), steps


def _counterfactual(run_root: Path, horizon: int) -> dict[int, dict[str, Any]]:
    """Same episodes under perfect dynamics with the same learned value (base diagnostics), if available."""
    path = run_root / "diagnostics" / "perfect_dynamics_learned_value" / f"H{horizon}_episodes.json"
    return {int(e["env_seed"]): e for e in json.loads(path.read_text())} if path.exists() else {}


def run_inspection(config: dict[str, Any], horizon: int, env_seeds: list[int] | None, per_category: int,
                   selection_seed: int, error_threshold_ratio: float,
                   error_reference: str = "model") -> Path:
    """Trace and validate the chosen episodes. Raises if any trace fails validation (after writing it)."""
    if error_reference not in ("model", "copy"):
        raise ValueError(f"error_reference must be 'model' or 'copy', got {error_reference!r}")
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    if horizon not in require(config, "evaluation.planning_horizons"):
        raise ValueError(f"horizon {horizon} was not evaluated; logged horizons: "
                         f"{require(config, 'evaluation.planning_horizons')}")
    mdir = model_dir(config)
    logged_episodes, logged_steps = _logged(mdir / "planning", horizon)
    prediction = json.loads((mdir / "prediction.json").read_text())
    # "Significant" one-step error, relative to a test-split mean at h = 1 (a heuristic; recorded):
    #   reference "model": the model's own mean one-step MSE -> flags outliers for this model;
    #   reference "copy":  the copy-baseline MSE, i.e. an error as large as a typical step of feature change.
    h1 = prediction["horizons"].index(1)
    reference_mse = float(prediction["all"]["model_mse" if error_reference == "model" else "copy_mse"][h1])
    threshold = error_threshold_ratio * reference_mse

    if env_seeds:
        unknown = set(env_seeds) - {int(e["env_seed"]) for e in logged_episodes}
        if unknown:
            raise ValueError(f"env seeds {sorted(unknown)} are not evaluation episodes of this run")
        selection = {"rule": {"explicit_env_seeds": env_seeds}, "categories": {},
                     "episodes": {int(s): ["explicit"] for s in env_seeds}}
    else:
        selection = select_episodes(logged_episodes, per_category, selection_seed)

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], float(require(config, "task.discount")))
    objective = task_objective(config, trained["termination"], trained["value"])
    candidates = enumerate_action_sequences(require(config, "environment.action_ids"), horizon,
                                            int(require(config, "planning.max_candidates")))
    max_steps = int(require(config, "evaluation.max_episode_steps"))
    counterfactual = _counterfactual(mdir.parent.parent, horizon)
    by_seed = {int(e["env_seed"]): e for e in logged_episodes}
    out = mdir / "inspection" / f"H{horizon}"
    manifest: dict[str, Any] = {
        "model": str(mdir), "horizon": horizon, "selection": selection,
        "error_threshold": {"reference": error_reference, "ratio": error_threshold_ratio,
                            "reference_mse_h1": reference_mse, "value": threshold},
        "observation_mode": require(config, "environment.observation_mode"), "episodes": {}}
    failed = []
    for env_seed, categories in sorted(selection["episodes"].items()):
        trace = trace_episode(config, trained, sim, cache, objective, candidates, env_seed, max_steps)
        checks = validate_trace(trace, logged_steps.get(env_seed), by_seed.get(env_seed), sim)
        markers = failure_markers(trace, threshold)
        reference = counterfactual.get(env_seed)
        markers["perfect_dynamics_same_value"] = (
            None if reference is None else {"success": reference["success"], "length": reference["length"]})
        directory = out / f"seed{env_seed}"
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "trace.npz", **to_arrays(trace))
        meta = {"env_seed": env_seed, "categories": categories, "markers": markers,
                "checks": [c.__dict__ for c in checks], "all_checks_passed": all(c.passed for c in checks)}
        (directory / "viewer.html").write_text(episode_viewer_html(trace, meta, manifest))
        manifest["episodes"][str(env_seed)] = meta
        if not meta["all_checks_passed"]:
            failed.append(env_seed)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default))
    (out / "index.html").write_text(index_html(manifest))
    if failed:
        raise AssertionError(f"traces for env seeds {failed} failed validation; see {out / 'manifest.json'}")
    return out


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")
