"""Blocked-transition diagnostic (docs/blocked_transition_spec.md). Evaluation only; privileged oracle access.

Stage 1 asks whether the frozen dynamics model predicts the semantics of a blocked forward move (the
rendered frame does not change) on held-out layouts, against two controls: clear forward and turns.
Stage 2 asks whether that explains the planner's wall-bumping: at each bump decision of the closed-loop
episodes, the candidates are re-scored with the TRUE successor latents (learned value and termination
kept), to see whether forward would still be chosen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph
from world_model.evaluation.probes import ridge_fit, ridge_predict
from world_model.evaluation.value_diagnostics import objective_parts
from world_model.models.dynamics import rollout_with_context
from world_model.planning.mpc import first_action_values

FORWARD = 2
CLASSES = ("blocked_forward", "clear_forward", "turn")


def transition_class(graph: PoseGraph, p: int, a: int) -> str | None:
    """Class of the (pose, action) transition; None for transitions onto the goal (terminal, excluded)."""
    if graph.terminal[p, a]:
        return None
    if a != FORWARD:
        return "turn"
    return "blocked_forward" if graph.next_pose[p, a] == p else "clear_forward"


def nearest_pose(z: torch.Tensor, latents: torch.Tensor) -> np.ndarray:
    """Index of the closest pose latent of the layout for each row of z (exact distances, no matmul shortcut)."""
    d = torch.cdist(z.double(), latents.double(), compute_mode="donot_use_mm_for_euclid_dist")
    return d.argmin(dim=1).numpy()


def blocked_frame_unchanged(sim: MiniGridSim, seed: int, graph: PoseGraph, p: int) -> bool:
    """Simulator check: placing the agent at p and stepping forward leaves the rendered frame identical."""
    sim.reset(seed)
    sim.place_agent(graph.poses[p])
    before = sim.observe()
    sim.step(FORWARD)
    return bool(np.array_equal(before, sim.observe()) and sim.pose() == graph.poses[p])


def stage1_layout(graph: PoseGraph, latents: torch.Tensor, dynamics, termination,
                  heads: dict) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor]:
    """Per-transition arrays for every eligible pose of one layout and every non-terminal action,
    plus the predicted and true successor latents (rows aligned with the arrays)."""
    rows = [(p, a, transition_class(graph, p, a)) for p in np.flatnonzero(np.isfinite(graph.steps_to_goal)
                                                                       & ~graph.is_terminal_pose) for a in range(3)]
    rows = [r for r in rows if r[2] is not None]
    p = np.array([r[0] for r in rows])
    a = np.array([r[1] for r in rows])
    nxt = graph.next_pose[p, a]
    z, z_next = latents[torch.as_tensor(p)], latents[torch.as_tensor(nxt)]
    acts = torch.as_tensor(a, dtype=torch.int64)
    with torch.no_grad():
        z_hat = dynamics(z, acts)
        p_term = torch.sigmoid(termination(z, acts)).double().numpy()
        values = {h: (head(z_hat).double().numpy(), head(z_next).double().numpy(), head(z).double().numpy())
                  for h, head in heads.items()}
    decoded = nearest_pose(z_hat, latents)
    poses = np.array(graph.poses)
    out = {"pose": p, "action": a, "next_pose": nxt, "cls": np.array([r[2] for r in rows]),
           "true_disp": (z_next - z).norm(dim=1).double().numpy(), "pred_disp": (z_hat - z).norm(dim=1).double().numpy(),
           "pred_err": (z_hat - z_next).norm(dim=1).double().numpy(), "decoded": decoded,
           "decoded_correct": decoded == nxt,
           "decoded_position_changed": np.any(poses[decoded, :2] != poses[p, :2], axis=1),
           "decoded_orientation_changed": poses[decoded, 2] != poses[p, 2],
           "true_position_changed": np.any(poses[nxt, :2] != poses[p, :2], axis=1),
           "true_orientation_changed": poses[nxt, 2] != poses[p, 2], "p_term": p_term}
    for h, (v_hat, v_true, v_now) in values.items():
        out[f"v_pred_{h}"], out[f"v_true_{h}"], out[f"v_now_{h}"] = v_hat, v_true, v_now
    return out, z_hat, z_next


# ---- linear probes (secondary semantic readout) ----------------------------------------
def probe_targets(graph: PoseGraph, poses_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Privileged labels of poses: direction, wall ahead, x, y, V*."""
    poses = np.array(graph.poses)[poses_idx]
    return {"direction": poses[:, 2], "wall_ahead": (graph.next_pose[poses_idx, FORWARD] == poses_idx).astype(float),
            "x": poses[:, 0].astype(float), "y": poses[:, 1].astype(float), "value": graph.value[poses_idx]}


def fit_probe(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, kind: str,
              l2_grid=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Ridge probe; classification by one-hot ridge + argmax (direction) or threshold 0.5 (binary). L2 chosen on val."""
    if kind == "direction":
        target = np.eye(4)[y_train.astype(int)]
    else:
        target = y_train.reshape(-1, 1)
    best = None
    for l2 in l2_grid:
        w = ridge_fit(x_train, target, l2)
        score = probe_score(ridge_predict(x_val, w), y_val, kind, y_train)
        if best is None or score > best[0]:
            best = (score, w, l2)
    return best[1], best[2]


def probe_score(pred: np.ndarray, y: np.ndarray, kind: str, y_train: np.ndarray) -> float:
    """Accuracy (direction, wall ahead) or R^2 against the train mean (x, y, value)."""
    if kind == "direction":
        return float(np.mean(pred.argmax(1) == y.astype(int)))
    if kind == "wall_ahead":
        return float(np.mean((pred[:, 0] > 0.5) == (y > 0.5)))
    total = np.sum((y - y_train.mean()) ** 2)
    return float(1.0 - np.sum((y - pred[:, 0]) ** 2) / total) if total > 0 else float("nan")


# ---- stage 2: planner decisions ---------------------------------------------------------
def score_decision(z0: torch.Tensor, start_pose: int, graph: PoseGraph, latents: torch.Tensor, dynamics, objective,
                   head, candidates: torch.Tensor, action_ids) -> dict[str, Any]:
    """First-action values at one state: with the model's predictions, and with the true successor latents.

    Both use the same learned termination and value head (`objective` provides the termination; `head`
    is the value head under test), so only the latents scored differ.
    """
    num, horizon = candidates.shape
    with torch.no_grad():
        predicted = rollout_with_context(dynamics, z0.view(1, 1, -1).expand(num, 1, z0.shape[0]),
                                         torch.zeros(num, 0, dtype=torch.int64), candidates)
        poses, _, _, _ = graph.rollout(start_pose, candidates.numpy())
        true = latents[torch.as_tensor(poses)]
        out = {}
        for name, lat in (("model", predicted), ("true_dynamics", true)):
            reward, alive, _ = objective_parts(objective, z0, lat, candidates)
            j = reward + objective.discount ** horizon * alive * head(lat[:, -1])
            fav = first_action_values(candidates, j, action_ids).double().numpy()
            out[name] = {"fav": fav, "first_action": int(np.argmax(fav))}
        one = predicted[candidates[:, 0] == FORWARD][0, 0]  # every forward-first candidate shares step 1
        out["forward_pred_disp"] = float((one - z0).norm())
        out["forward_decoded"] = int(nearest_pose(one.view(1, -1), latents)[0])
        out["forward_value_gain"] = float(head(one.view(1, -1))[0] - head(z0.view(1, -1))[0])
    return out
