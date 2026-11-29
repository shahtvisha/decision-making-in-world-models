"""Fixed-state evaluation of value heads (docs/value_ranking_spec.md). Evaluation only.

Every head is scored on *identical* states with *identical* candidates. The state sets are:
    expert_val    labelled expert states of the validation split (used for early stopping/lambda selection)
    expert_test   labelled expert states of the test split (never used for any decision)
    visited_H     unique states visited by the *original* deployable agent at horizon H (from the
                  value diagnostics); neither compared head generated them, so they are neutral
For `current_K4` (single-frame dynamics) the plan at a state is a function of that state alone. Heads
therefore share the predicted latents and termination, and differ only in V_hat(z_hat_H).

Metrics per head and state:
    sibling ranking      V_hat of the left/right/forward successors of the same parent vs V*
                         (pairwise; exact ties and terminal successors excluded; binned by |delta steps|)
    consecutive pairs    V_hat(s_{t+1}) > V_hat(s_t) along expert segments (expert sets only)
    value error          V_hat(z_s) - V*(s)
    decision (visited)   argmax of J = R_hat + gamma^H A_hat V_hat(z_hat_H): first action Q*-optimal,
                         regret V*(s) - Q*(s, a), sequence top-1 against G_sim, exploitation gap
                         J_model(c*) - J_sim_latent(c*) (J_sim_latent: the same objective on true latents)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import MiniGridSim
from world_model.evaluation.planning_experiment import LayoutCache
from world_model.evaluation.value_diagnostics import objective_parts
from world_model.models.dynamics import rollout_with_context
from world_model.training.run import dataset_dir, load_features
from world_model.training.value_ranking import StateValuePairs

ATOL = 1e-9


def expert_states(config, split: str, sim: MiniGridSim, cache: LayoutCache, discount: float) -> dict[str, Any]:
    """(env_seed, pose index) of every labelled expert state of a split, with the consecutive-pair
    structure of `StateValuePairs` (same items, same order) and the stored features."""
    raw = load_trajectories(dataset_dir(config) / f"{split}.npz")[0]
    features = load_features(config, split)
    pairs = StateValuePairs(features, discount)
    states = []
    for t in raw:
        start = t.value_label_start
        if not (t.terminated and 0 <= start < t.num_steps):
            continue
        sim.reset(t.env_seed)
        graph, _ = cache.get(sim)
        for k in range(t.num_steps):
            if k >= start:
                states.append((t.env_seed, graph.index[sim.pose()]))
            sim.step(int(t.actions[k]))
    if len(states) != len(pairs):
        raise AssertionError(f"{split}: replayed {len(states)} labelled states, features have {len(pairs)}")
    return {"states": states, "z": pairs.z, "labels": pairs.g.numpy().astype(float), "next_index": pairs.next_index}


def _layouts(states):
    by_seed: dict[int, list[int]] = {}
    for i, (seed, _) in enumerate(states):
        by_seed.setdefault(int(seed), []).append(i)
    return by_seed


def evaluate_states(states: list[tuple[int, int]], heads: dict[str, torch.nn.Module], sim: MiniGridSim,
                    cache: LayoutCache, world_model=None, objective=None, candidates: torch.Tensor | None = None,
                    stored_z: torch.Tensor | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Per-state arrays for every head (identical states and candidates across heads).

    `stored_z` (expert sets) checks that the stored features equal the encoding of the replayed state.
    With `candidates`, the plan is recomputed at each state (visited sets).
    """
    n = len(states)
    out: dict[str, dict[str, np.ndarray]] = {name: {} for name in heads}
    shared = {k: np.zeros(n) for k in ("v_star", "steps")}
    shared.update({k: np.zeros((n, 3)) for k in ("succ_vstar", "succ_steps")})
    shared["succ_terminal"] = np.zeros((n, 3), dtype=bool)
    if candidates is not None:
        shared.update({"plan_reference_action": np.zeros(n, dtype=int)})
    for name in heads:
        out[name].update({"v_hat": np.zeros(n), "succ_vhat": np.zeros((n, 3))})
        if candidates is not None:
            out[name].update({k: np.zeros(n) for k in ("optimal", "regret", "seq_top1", "exploitation_gap",
                                                      "first_action")})
    max_encode_diff = 0.0
    for seed, indices in _layouts(states).items():
        sim.reset(seed)
        graph, latents = cache.get(sim)
        poses = np.array([states[i][1] for i in indices])
        z = latents[torch.as_tensor(poses)]
        if stored_z is not None:
            max_encode_diff = max(max_encode_diff, float((stored_z[indices] - z).abs().max()))
        succ = graph.next_pose[poses]
        shared["v_star"][indices] = graph.value[poses]
        shared["steps"][indices] = graph.steps_to_goal[poses]
        shared["succ_vstar"][indices] = graph.value[succ]
        shared["succ_steps"][indices] = graph.steps_to_goal[succ]
        shared["succ_terminal"][indices] = graph.is_terminal_pose[succ]
        with torch.no_grad():
            for name, head in heads.items():
                out[name]["v_hat"][indices] = head(z).double().numpy()
                out[name]["succ_vhat"][indices] = head(latents[torch.as_tensor(succ.ravel())]).double().view(
                    len(indices), 3).numpy()
        if candidates is None:
            continue
        cand = candidates.numpy()
        for row, p in zip(indices, poses):
            _plan_at_state(row, int(p), graph, latents, world_model, objective, candidates, cand, heads, out)
    if stored_z is not None and max_encode_diff > 1e-4:
        raise AssertionError(f"stored features differ from the replayed state's encoding by {max_encode_diff:.2e}")
    return {"shared": shared, **out, "max_encode_diff": max_encode_diff}


def _plan_at_state(row, p, graph, latents, world_model, objective, candidates, cand, heads, out) -> None:
    num, horizon = candidates.shape
    z0 = latents[p]
    with torch.no_grad():
        context = z0.view(1, 1, -1).expand(num, 1, z0.shape[0])
        predicted = rollout_with_context(world_model.dynamics, context, torch.zeros(num, 0, dtype=torch.int64),
                                         candidates)
        reward_hat, alive_hat, _ = objective_parts(objective, z0, predicted, candidates)
        poses, rewards, valid, alive = graph.rollout(p, cand)
        true = latents[torch.as_tensor(poses)]
        reward_true_lat, alive_true_lat, _ = objective_parts(objective, z0, true, candidates)
    g_sim = graph.sequence_values(p, cand)
    q, v = graph.q[p], graph.value[p]
    gamma_h = objective.discount ** horizon
    for name, head in heads.items():
        with torch.no_grad():
            j_model = (reward_hat + gamma_h * alive_hat * head(predicted[:, -1])).double().numpy()
            j_sim = (reward_true_lat + gamma_h * alive_true_lat * head(true[:, -1])).double().numpy()
        best = int(np.argmax(j_model))
        a = int(cand[best, 0])
        out[name]["first_action"][row] = a
        out[name]["optimal"][row] = float(q[a] >= v - ATOL)
        out[name]["regret"][row] = float(v - q[a])
        out[name]["seq_top1"][row] = float(g_sim[best] >= g_sim.max() - ATOL)
        out[name]["exploitation_gap"][row] = float(j_model[best] - j_sim[best])


# ---- metrics ----------------------------------------------------------------------------
def sibling_ranking(succ_vhat, succ_vstar, succ_steps, succ_terminal) -> dict[str, float]:
    """Pairwise accuracy over the 3 sibling pairs of each parent, by |delta steps| (1, 2, >=3) and overall."""
    correct = np.zeros(3)
    total = np.zeros(3)
    ties = 0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ok = ~(succ_terminal[:, i] | succ_terminal[:, j])
        dv = succ_vstar[ok, i] - succ_vstar[ok, j]
        dh = succ_vhat[ok, i] - succ_vhat[ok, j]
        dd = np.minimum(np.abs(succ_steps[ok, i] - succ_steps[ok, j]), 3).astype(int)
        tied = np.abs(dv) <= ATOL
        ties += int(tied.sum())
        for b in (1, 2, 3):
            m = ~tied & (dd == b)
            correct[b - 1] += np.sum(np.sign(dh[m]) == np.sign(dv[m]))
            total[b - 1] += m.sum()
    acc = np.where(total > 0, correct / np.maximum(total, 1), np.nan)
    return {"d1": float(acc[0]), "d2": float(acc[1]), "d3plus": float(acc[2]),
            "overall": float(correct.sum() / max(total.sum(), 1)), "pairs_d1": int(total[0]), "ties": ties}


def consecutive_accuracy(v_hat: np.ndarray, labels: np.ndarray, next_index: torch.Tensor) -> float:
    i = np.flatnonzero(next_index.numpy() >= 0)
    j = next_index.numpy()[i]
    return float(np.mean(np.sign(v_hat[j] - v_hat[i]) == np.sign(labels[j] - labels[i])))


def value_metrics(v_hat, v_star) -> dict[str, float]:
    e = np.asarray(v_hat) - np.asarray(v_star)
    slope = float(np.polyfit(v_star, v_hat, 1)[0]) if len(e) > 2 else float("nan")
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
            "calibration_slope": slope}
