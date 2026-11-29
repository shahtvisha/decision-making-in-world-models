"""Linear probes: does the frozen representation linearly encode decision-relevant quantities?

Low reconstruction error is *not* evidence of decision-relevant features.
Probes test that directly. Labels are privileged (recovered by replaying each
trajectory in the simulator) and used for evaluation only.

Targets per frame:
    direction       absolute heading, 4 classes. Egocentric images carry no compass, so above-chance
                    accuracy on held-out layouts can come only from layout or scene cues.
    goal_forward,   goal position relative to the agent (cells ahead / to the right). Reported
    goal_right      separately for frames where the goal is visible vs. not.
    wall_ahead      whether the cell directly ahead is a wall (binary)
    value           V*(s)

Protocol: ridge regression with a bias, fit on train-split layouts; L2
strength chosen on val-split layouts; scores reported on held-out test
layouts. Classification uses ridge on one-hot targets with argmax (a linear
classifier). Baselines: majority class, or R^2 = 0 (predicting the train mean).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from minigrid.core.constants import DIR_TO_VEC

from world_model.data.trajectory import Trajectory, load_trajectories
from world_model.envs.minigrid import MiniGridSim, PoseGraph, make_minigrid_sim
from world_model.training.run import dataset_dir, load_features, run_dir

L2_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def ridge_fit(x: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """Closed-form ridge with an unpenalized bias. x: (N, D), y: (N, M) -> W: (D+1, M)."""
    xb = np.hstack([x, np.ones((len(x), 1))])
    penalty = l2 * np.eye(xb.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(xb.T @ xb + penalty, xb.T @ y)


def ridge_predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((len(x), 1))]) @ weights


def r_squared(y: np.ndarray, prediction: np.ndarray, reference_mean: float) -> float:
    """R^2 against the *train* mean (so a constant predictor fit on train scores <= 0 on test)."""
    total = np.sum((y - reference_mean) ** 2)
    return float(1.0 - np.sum((y - prediction) ** 2) / total) if total > 0 else float("nan")


def probe_labels(sim: MiniGridSim, trajectories: list[Trajectory], discount: float) -> dict[str, np.ndarray]:
    """Privileged labels for every observation, by deterministic replay (verified against stored frames)."""
    labels: dict[str, list] = {k: [] for k in ("direction", "goal_forward", "goal_right", "wall_ahead", "value",
                                              "goal_visible")}
    for trajectory in trajectories:
        sim.reset(trajectory.env_seed)
        graph = PoseGraph(sim, discount)
        goal = sim.goal_position()
        cells = sim.layout_cells()
        for t in range(trajectory.num_steps + 1):
            x, y, d = sim.pose()
            forward, right = DIR_TO_VEC[d], DIR_TO_VEC[(d + 1) % 4]
            offset = np.array(goal) - np.array((x, y))
            labels["direction"].append(d)
            labels["goal_forward"].append(float(offset @ forward))
            labels["goal_right"].append(float(offset @ right))
            labels["wall_ahead"].append(float(cells.get((x + int(forward[0]), y + int(forward[1])), "wall") == "wall"))
            labels["value"].append(graph.value[graph.index[(x, y, d)]])
            labels["goal_visible"].append(float(sim.goal_visible()))
            if t < trajectory.num_steps:
                sim.step(int(trajectory.actions[t]))
    return {k: np.asarray(v) for k, v in labels.items()}


def _features(trajectories: list[Trajectory]) -> np.ndarray:
    return np.concatenate([t.observations for t in trajectories]).astype(np.float64)


def classification_accuracy(labels: np.ndarray, scores: np.ndarray) -> float:
    """Accuracy of a ridge classifier. scores: (N, C) one-vs-rest scores with C > 1 (argmax), or
    (N, 1) regression onto a {0, 1} target (threshold 0.5).

    The single-column case must not go through argmax: argmax over one column is always 0, which
    silently reduces the accuracy to the rate of label 0 (the majority baseline).
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be (N, C), got shape {scores.shape}")
    predicted = np.argmax(scores, axis=1) if scores.shape[1] > 1 else (scores[:, 0] > 0.5).astype(int)
    return float(np.mean(predicted == labels))


def _fit_select(x_train, y_train, x_val, y_val, score):
    """Pick L2 on validation data. score(y_true, y_pred) is higher-is-better."""
    best = max(L2_GRID, key=lambda l2: score(y_val, ridge_predict(x_val, ridge_fit(x_train, y_train, l2))))
    return ridge_fit(x_train, y_train, best), best


def run_probe_evaluation(config: dict[str, Any]) -> Path:
    discount = float(config["task"]["discount"])
    sim = make_minigrid_sim(config)
    splits = {s: load_features(config, s) for s in ("train", "val", "test")}
    raw_first = load_trajectories(dataset_dir(config) / "train.npz")[0][0]
    sim.reset(raw_first.env_seed)
    if not np.array_equal(sim.observe(), raw_first.observations[0]):
        raise AssertionError("replay does not reproduce stored observations; labels would be misaligned")
    x = {s: _features(t) for s, t in splits.items()}
    y = {s: probe_labels(sim, t, discount) for s, t in splits.items()}
    results: dict[str, Any] = {"num_frames": {s: len(v) for s, v in x.items()}}

    onehot = np.eye(4)
    w, l2 = _fit_select(x["train"], onehot[y["train"]["direction"]], x["val"], y["val"]["direction"],
                        classification_accuracy)
    majority = np.bincount(y["train"]["direction"], minlength=4).argmax()
    results["direction"] = {"test_accuracy": classification_accuracy(y["test"]["direction"], ridge_predict(x["test"], w)),
                            "majority_baseline": float(np.mean(y["test"]["direction"] == majority)), "l2": l2}
    w, l2 = _fit_select(x["train"], y["train"]["wall_ahead"][:, None], x["val"], y["val"]["wall_ahead"],
                        classification_accuracy)
    rate = y["train"]["wall_ahead"].mean()
    results["wall_ahead"] = {"test_accuracy": classification_accuracy(y["test"]["wall_ahead"], ridge_predict(x["test"], w)),
                             "majority_baseline": float(np.mean(y["test"]["wall_ahead"] == (rate > 0.5))), "l2": l2}
    for target in ("goal_forward", "goal_right", "value"):
        mean = float(y["train"][target].mean())
        w, l2 = _fit_select(x["train"], y["train"][target][:, None], x["val"], y["val"][target],
                            lambda yv, pred, m=mean: r_squared(yv, pred[:, 0], m))
        prediction = ridge_predict(x["test"], w)[:, 0]
        entry = {"test_r2": r_squared(y["test"][target], prediction, mean), "l2": l2}
        for visible in (0.0, 1.0):
            mask = y["test"]["goal_visible"] == visible
            entry[f"test_r2|goal_visible={int(visible)}"] = (
                r_squared(y["test"][target][mask], prediction[mask], mean) if mask.sum() > 1 else float("nan"))
            entry[f"fraction_goal_visible={int(visible)}"] = float(mask.mean())
            # Subset R^2 is against the *global* train mean, so it is not comparable across subsets
            # with different label spread (e.g. goal_right is within +-3 cells when the goal is visible).
            # RMSE next to the subset's own label std is the scale-honest comparison.
            entry[f"test_rmse|goal_visible={int(visible)}"] = (
                float(np.sqrt(np.mean((y["test"][target][mask] - prediction[mask]) ** 2))) if mask.any() else float("nan"))
            entry[f"label_std|goal_visible={int(visible)}"] = (
                float(np.std(y["test"][target][mask])) if mask.any() else float("nan"))
        results[target] = entry
    path = run_dir(config) / "probes.json"
    path.write_text(json.dumps(results, indent=2))
    return path
