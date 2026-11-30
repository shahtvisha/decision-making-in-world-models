"""Value heads on multi-step model-predicted latents (docs/value_multistep_spec.md). Diagnostic; privileged labels.

Examples extend B's one-step (parent s, first action a0) examples (`value_predicted.build_examples`), in the same
order. Per example: a depth k ~ U{1..8} and a uniformly random continuation a1..a_{k-1} (seeded), redrawn if the
true sequence would enter the goal. Then
    s_k              the true pose after the k actions (PoseGraph; blocked forward keeps the pose)
    target           V*(s_k), the exact oracle value
    z_pred (D)       the frozen dynamics' autoregressive rollout of (z_s, a0..a_{k-1}); step 1 is B's own input
    z_true (D-true)  the frozen encoder's latent of the rendered observation of s_k
D and D-true share every field except the input. Depth-1 examples equal B's (input z_pred) and A's (input z_true)
bit for bit.

Lives in `evaluation`: poses and V* come from the simulator. The value heads only ever receive a 64-d latent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from world_model.evaluation.value_predicted import ACTIONS, SuccessorExamples

ATOL = 1e-9
MAX_DEPTH = 8
MAX_REDRAWS = 20


@dataclass
class MultiStepExamples:
    """Multi-step examples in B's example order (an example is dropped only if no non-terminal continuation exists)."""
    base_index: np.ndarray    # (N,) index of the B example with the same (parent, a0)
    parent: np.ndarray        # (N,) index into the parent list
    actions: np.ndarray       # (N, MAX_DEPTH) int64; entries past the depth are -1
    depth: np.ndarray         # (N,) k in 1..MAX_DEPTH
    end_pose: np.ndarray      # (N,) true pose index of s_k
    target: np.ndarray        # (N,) float64, V*(s_k)
    successor: list           # (N,) (layout key, pose index) of s_k (the field name used by target verification)
    z_true: torch.Tensor      # (N, D) D-true input
    z_pred: torch.Tensor      # (N, D) D input
    counts: dict


def _continuation(graph, pose: int, length: int, rng: np.random.Generator) -> tuple[np.ndarray | None, int, int]:
    """A uniformly random non-terminal continuation of `length` actions from `pose`: (actions, end pose, redraws)."""
    for attempt in range(MAX_REDRAWS + 1):
        actions = rng.integers(0, len(ACTIONS), size=length)
        p, ok = pose, True
        for a in actions:
            if graph.terminal[p, a]:
                ok = False
                break
            p = int(graph.next_pose[p, a])
        if ok:
            return actions, p, attempt
    return None, pose, MAX_REDRAWS + 1


def build_multistep_examples(parents: list[tuple[str, int]], tables: dict, dynamics, base: SuccessorExamples,
                             rng: np.random.Generator) -> MultiStepExamples:
    """Extend B's examples to random depths 1..MAX_DEPTH (see module docstring)."""
    n = len(base.target)
    keep, depth, actions, end_pose, redraws = [], [], [], [], 0
    dropped = 0
    for i in range(n):
        key, _ = parents[base.parent[i]]
        graph = tables[key].graph
        k = int(rng.integers(1, MAX_DEPTH + 1))
        start = base.successor[i][1]          # s_1, non-terminal by construction of B's examples
        cont, end, tries = _continuation(graph, start, k - 1, rng)
        redraws += min(tries, MAX_REDRAWS)
        if cont is None:
            dropped += 1
            continue
        row = np.full(MAX_DEPTH, -1, dtype=np.int64)
        row[0], row[1:k] = base.action[i], cont
        keep.append(i)
        depth.append(k)
        actions.append(row)
        end_pose.append(end)
    keep, depth, actions, end_pose = np.asarray(keep), np.asarray(depth), np.stack(actions), np.asarray(end_pose)
    # D input: step 1 is B's own input (bit-identical); later steps roll the frozen dynamics forward
    z = base.z_pred[torch.as_tensor(keep)].clone()
    with torch.no_grad():
        for step in range(1, MAX_DEPTH):
            active = torch.as_tensor(np.flatnonzero(depth > step))
            if len(active) == 0:
                break
            z[active] = dynamics(z[active], torch.as_tensor(actions[active.numpy(), step]))
    keys = [parents[base.parent[i]][0] for i in keep]
    z_true = torch.stack([tables[key].inputs["AE"][p] for key, p in zip(keys, end_pose)])
    target = np.array([tables[key].graph.value[p] for key, p in zip(keys, end_pose)], dtype=np.float64)
    successor = list(zip(keys, (int(p) for p in end_pose)))
    counts = {"examples": int(len(keep)), "base_examples": int(n), "dropped_no_continuation": int(dropped),
              "continuation_redraws": int(redraws), "depth_counts": {str(d): int(np.sum(depth == d)) for d in range(1, MAX_DEPTH + 1)},
              "unique_end_states": len(set(successor))}
    return MultiStepExamples(keep, base.parent[keep], actions, depth, end_pose, target, successor, z_true, z, counts)


def check_examples(ex: MultiStepExamples, base: SuccessorExamples, parents, tables, dynamics, rollout_fn,
                   sample: int = 2000, seed: int = 0) -> dict:
    """The spec's example invariants; raises AssertionError on any violation. Returns the measured quantities."""
    d1 = np.flatnonzero(ex.depth == 1)
    b = torch.as_tensor(ex.base_index[d1])
    if not (torch.equal(ex.z_pred[d1], base.z_pred[b]) and torch.equal(ex.z_true[d1], base.z_true[b])
            and np.array_equal(ex.target[d1], base.target[b.numpy()])):
        raise AssertionError("depth-1 examples do not match B's (z_pred) / A's (z_true) examples bit for bit")
    if not (np.array_equal(ex.parent, base.parent[ex.base_index]) and np.array_equal(ex.actions[:, 0], base.action[ex.base_index])):
        raise AssertionError("parents or first actions differ from B's examples")
    if np.any(np.diff(ex.base_index) <= 0):
        raise AssertionError("examples are not in B's order")
    # targets: the true end state by PoseGraph.rollout, alive, with V*(s_k)
    worst_rollout = 0.0
    for i in range(len(ex.target)):
        key, p = parents[ex.parent[i]]
        g = tables[key].graph
        poses, _, _, alive = g.rollout(p, ex.actions[i:i + 1, :ex.depth[i]])
        if not alive[0] or poses[0, -1] != ex.end_pose[i]:
            raise AssertionError(f"example {i}: PoseGraph rollout disagrees (alive={alive[0]})")
        worst_rollout = max(worst_rollout, abs(g.value[poses[0, -1]] - ex.target[i]))
    if worst_rollout > 0:
        raise AssertionError(f"targets differ from V* at the PoseGraph rollout end state by {worst_rollout}")
    # D input equals the planner's rollout function (exact at depth 1; float batching tolerance beyond)
    rng = np.random.default_rng(seed)
    worst_pred = 0.0
    for i in rng.choice(len(ex.target), size=min(sample, len(ex.target)), replace=False):
        key, p = parents[ex.parent[i]]
        z0 = tables[key].inputs["AE"][p]
        seq = torch.as_tensor(ex.actions[i:i + 1, :ex.depth[i]])
        with torch.no_grad():
            ref = rollout_fn(dynamics, z0.unsqueeze(0), seq)[0, -1]
        worst_pred = max(worst_pred, float((ref - ex.z_pred[i]).abs().max()))
    # Tolerance 5e-4 (absolute; latents are O(1)). It was 1e-4 and was raised AFTER seeds 1 and 2 failed at 1.2e-4:
    # a float64 reference showed the builder (<= 9.0e-5) and the planner's own float32 rollout (<= 6.9e-5) deviate
    # from exact arithmetic by the same order, i.e. batch-dependent float32 rounding (research_log.md).
    if worst_pred > 5e-4:
        raise AssertionError(f"D inputs differ from the planner rollout by {worst_pred}")
    return {"depth1_examples": int(len(d1)), "target_vs_posegraph_max_abs_diff": worst_rollout,
            "pred_vs_planner_rollout_max_abs_diff": worst_pred}


# ---- fixed-state depth diagnostics ---------------------------------------------------
def sibling_pairs(end_vstar, end_steps, alive, end_cell, end_blocked) -> dict[str, np.ndarray]:
    """Pairs of sequences sharing all but the last action (consecutive triples of `enumerate_action_sequences`).

    Returns index arrays i, j and per-pair masks: d1 (|delta steps| = 1, the primary definition), valid (both alive,
    not tied), and the exploratory classes blocked / orientation_only / position.
    """
    n = len(end_vstar)
    base = np.arange(0, n, 3)
    i = np.concatenate([base + a for a, _ in ((0, 1), (0, 2), (1, 2))])
    j = np.concatenate([base + b for _, b in ((0, 1), (0, 2), (1, 2))])
    both = alive[i] & alive[j]
    tied = np.abs(end_vstar[i] - end_vstar[j]) <= ATOL
    blocked = end_blocked[i] | end_blocked[j]
    same_cell = np.all(end_cell[i] == end_cell[j], axis=1)
    return {"i": i, "j": j, "valid": both & ~tied, "ties": both & tied,
            "d1": np.abs(end_steps[i] - end_steps[j]) == 1,
            "blocked": blocked, "orientation_only": same_cell & ~blocked, "position": ~same_cell}


class Accumulator:
    """Running sums for pooled value metrics (RMSE, bias, OLS slope of V_hat on V*) and per-state spread ratios."""

    def __init__(self) -> None:
        self.n = 0
        self.s = dict.fromkeys(("err2", "err", "x", "y", "xx", "xy"), 0.0)
        self.spread: list[float] = []
        self.zero_variance_states = 0
        self.no_alive_states = 0

    def add(self, v_hat: np.ndarray, v_star: np.ndarray) -> None:
        if len(v_star) == 0:
            self.no_alive_states += 1
            return
        e = v_hat - v_star
        self.n += len(v_star)
        for k, val in (("err2", e @ e), ("err", e.sum()), ("x", v_star.sum()), ("y", v_hat.sum()),
                       ("xx", v_star @ v_star), ("xy", v_star @ v_hat)):
            self.s[k] += float(val)
        sd = float(np.std(v_star))
        if sd < ATOL:  # undefined ratio: excluded from the mean and counted (spec §4)
            self.zero_variance_states += 1
        else:
            self.spread.append(float(np.std(v_hat)) / sd)

    def result(self) -> dict:
        n, s = self.n, self.s
        var = s["xx"] / n - (s["x"] / n) ** 2 if n else 0.0
        slope = (s["xy"] / n - s["x"] * s["y"] / n ** 2) / var if n and var > 0 else None
        return {"n": n, "rmse": float(np.sqrt(s["err2"] / n)) if n else None, "bias": s["err"] / n if n else None,
                "calibration_slope": slope, "spread_ratio": float(np.mean(self.spread)) if self.spread else None,
                "spread_states": len(self.spread), "zero_variance_states": self.zero_variance_states,
                "no_alive_states": self.no_alive_states}
