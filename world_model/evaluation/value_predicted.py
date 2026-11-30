"""Value heads on dynamics-predicted successor latents (docs/value_predicted_spec.md). Diagnostic; privileged labels.

Examples are (parent state s, action a) pairs. For each, three things are built:
    z_true = phi(o(s'))   the frozen encoder's latent of the rendered true successor observation
    z_pred = f(phi(o(s)), a)   the frozen dynamics' one-step prediction (the planner's first rollout step)
    target = V*(s')       the exact oracle value of the true simulator successor
The immediate reward r(s, a) is kept separate; the planner scores Q(s, a) = r + gamma (1 - term) V(s').
Blocked forward keeps the pose (s' = s). Transitions onto the goal are terminal: they carry no value
target (V* = 0 and the planner's score does not use it) and are excluded from training.

Lives in `evaluation`: successors, poses and V* come from the simulator. The value head only ever
receives a 64-d latent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from world_model.evaluation.value_ranking_eval import sibling_ranking, value_metrics

ATOL = 1e-9
ACTIONS = (0, 1, 2)


@dataclass
class SuccessorExamples:
    """Non-terminal (parent, action) examples, in parent order then action order."""
    parent: np.ndarray        # (N,) index into the parent list
    action: np.ndarray        # (N,)
    target: np.ndarray        # (N,) float64, V*(s')
    reward: np.ndarray        # (N,) float64, r(s, a) (kept separate; not part of the target)
    blocked: np.ndarray       # (N,) bool, forward into a wall (s' = s)
    successor: list           # (N,) (layout key, pose index) of s'
    z_true: torch.Tensor      # (N, D)
    z_pred: torch.Tensor      # (N, D)
    counts: dict


def predicted_successors(dynamics, z: torch.Tensor) -> torch.Tensor:
    """(P, D) parent latents -> (P, 3, D) one-step predictions for actions 0, 1, 2."""
    with torch.no_grad():
        return torch.stack([dynamics(z, torch.full((len(z),), a, dtype=torch.int64)) for a in ACTIONS], dim=1)


def build_examples(parents: list[tuple[str, int]], tables: dict, dynamics) -> SuccessorExamples:
    """All non-terminal (parent, action) examples of the parents. Raises on a non-eligible parent."""
    rows = {k: [] for k in ("parent", "action", "target", "reward", "blocked")}
    successor, z_true, z_pred = [], [], []
    terminal = 0
    by_layout: dict[str, list[int]] = {}
    for i, (key, p) in enumerate(parents):
        if not tables[key].eligible[p]:
            raise AssertionError(f"parent {p} of layout {key[:24]} is terminal or goal-disconnected")
        by_layout.setdefault(key, []).append(i)
    pred_all = {}
    for key, idx in by_layout.items():
        t = tables[key]
        poses = torch.as_tensor([parents[i][1] for i in idx])
        pred = predicted_successors(dynamics, t.inputs["AE"][poses])
        for j, i in enumerate(idx):
            pred_all[i] = pred[j]
    for i, (key, p) in enumerate(parents):
        g, lat = tables[key].graph, tables[key].inputs["AE"]
        for a in ACTIONS:
            if g.terminal[p, a]:
                terminal += 1
                continue
            nxt = int(g.next_pose[p, a])
            for name, value in (("parent", i), ("action", a), ("target", g.value[nxt]), ("reward", g.reward[p, a]),
                                ("blocked", nxt == p)):
                rows[name].append(value)
            successor.append((key, nxt))
            z_true.append(lat[nxt])
            z_pred.append(pred_all[i][a])
    unique = len(set(successor))
    counts = {"parents": len(parents), "layouts": len(by_layout), "examples": len(successor),
              "terminal_excluded": terminal, "blocked_forward": int(np.sum(rows["blocked"])),
              "unique_successors": unique, "duplicate_examples": len(successor) - unique}
    return SuccessorExamples(np.asarray(rows["parent"]), np.asarray(rows["action"]),
                             np.asarray(rows["target"], dtype=np.float64), np.asarray(rows["reward"], dtype=np.float64),
                             np.asarray(rows["blocked"], dtype=bool), successor, torch.stack(z_true), torch.stack(z_pred),
                             counts)


def mixed_inputs(examples: SuccessorExamples, seed: int) -> tuple[torch.Tensor, np.ndarray]:
    """Condition C: per example, the predicted input with probability 1/2 (fixed seeded coin), else the true one."""
    use_pred = np.random.default_rng(seed).random(len(examples.target)) < 0.5
    mask = torch.as_tensor(use_pred).view(-1, 1)
    return torch.where(mask, examples.z_pred, examples.z_true), use_pred


# ---- evaluation ---------------------------------------------------------------------
def successor_table(states: list[tuple[str, int]], tables: dict, dynamics) -> dict:
    """Per state and action: true/predicted successor latents and the oracle quantities, (n, 3, ...)."""
    n = len(states)
    out = {k: np.zeros((n, 3)) for k in ("succ_vstar", "succ_steps", "reward", "q")}
    out.update({k: np.zeros((n, 3), dtype=bool) for k in ("terminal", "succ_terminal")})
    out["v_star"] = np.zeros(n)
    dim = next(iter(tables.values())).inputs["AE"].shape[1]
    z_true, z_pred = torch.zeros(n, 3, dim), torch.zeros(n, 3, dim)
    by_layout: dict[str, list[int]] = {}
    for i, (key, _) in enumerate(states):
        by_layout.setdefault(key, []).append(i)
    for key, idx in by_layout.items():
        g, lat = tables[key].graph, tables[key].inputs["AE"]
        poses = np.array([states[i][1] for i in idx])
        succ = g.next_pose[poses]
        out["succ_vstar"][idx], out["succ_steps"][idx] = g.value[succ], g.steps_to_goal[succ]
        out["succ_terminal"][idx], out["terminal"][idx] = g.is_terminal_pose[succ], g.terminal[poses]
        out["reward"][idx], out["q"][idx], out["v_star"][idx] = g.reward[poses], g.q[poses], g.value[poses]
        z_true[idx] = lat[torch.as_tensor(succ.ravel())].view(len(idx), 3, dim)
        z_pred[idx] = predicted_successors(dynamics, lat[torch.as_tensor(poses)])
    out["z_true"], out["z_pred"] = z_true, z_pred
    return out


def head_values(head, table: dict) -> dict[str, np.ndarray]:
    """V_hat at the true and at the predicted successor latents: (n, 3) each."""
    n, _, dim = table["z_true"].shape
    with torch.no_grad():
        return {kind: head(table[f"z_{kind}"].view(-1, dim)).double().view(n, 3).numpy() for kind in ("true", "pred")}


def decision_metrics(v: np.ndarray, table: dict, discount: float) -> dict:
    """One-step greedy decision with the true reward and termination: Q-hat = r + gamma (1 - term) V_hat(s')."""
    q_hat = table["reward"] + discount * np.where(table["terminal"], 0.0, v)
    a = np.argmax(q_hat, axis=1)  # first-index tie-breaking, as the planner
    q_star = table["q"][np.arange(len(a)), a]
    return {"greedy_optimal": float(np.mean(q_star >= table["v_star"] - ATOL)),
            "greedy_regret": float(np.mean(table["v_star"] - q_star))}


def head_metrics(values: dict[str, np.ndarray], table: dict, discount: float) -> dict:
    """Ranking, decision and value error on predicted and on true successor latents, plus input sensitivity."""
    live = ~table["succ_terminal"]
    out = {}
    for kind, v in values.items():
        rank = sibling_ranking(v, table["succ_vstar"], table["succ_steps"], table["succ_terminal"])
        out[kind] = {"sibling": rank, **decision_metrics(v, table, discount),
                     "value": value_metrics(v[live], table["succ_vstar"][live])}
    out["sensitivity"] = float(np.mean(np.abs(values["pred"] - values["true"])[live]))
    return out


def set_counts(states: list[tuple[str, int]], table: dict) -> dict:
    """Sample, layout, terminal and tie counts of an evaluation set (ties: sibling pairs with equal V*(s'))."""
    live = ~table["succ_terminal"]
    ties = 0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ok = live[:, i] & live[:, j]
        ties += int(np.sum(np.abs(table["succ_vstar"][ok, i] - table["succ_vstar"][ok, j]) <= ATOL))
    return {"states": len(states), "layouts": len({k for k, _ in states}), "state_action_pairs": int(3 * len(states)),
            "terminal_successors": int((~live).sum()), "tied_sibling_pairs": ties,
            "multiple_optimal_actions": int(np.sum((table["q"] >= table["v_star"][:, None] - ATOL).sum(1) > 1))}
