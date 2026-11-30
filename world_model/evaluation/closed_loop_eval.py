"""Lean closed-loop evaluation and oscillation analysis (docs/closed_loop_eval_spec.md).

The agent and episode loop are the deployed ones (`MPCAgent`, `rollout.run_episode`); only the
per-step record is small: pose, action, oracle reward/termination, Q*, V*, steps-to-goal and the
planner's three first-action values. Oracle quantities are privileged and used for evaluation only.

Oscillation definitions (fixed in the spec before any analysis), for decision-step states s_0..s_{T-1}:
    revisit             a step whose state occurred earlier
    repeated pattern    a (state, action) pair occurring at >= 2 steps
    repeated cycle      a segment of length p >= 1 immediately repeated: s[i:i+p] == s[i+p:i+2p]
    persistent cycle    the tail s_t..s_{T-1} is periodic with period p (s_i = s_{i+p}), contains at least
                        two full periods and at least `min_tail` steps; onset = the smallest such t
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, layout_key
from world_model.planning.mpc import MPCAgent, first_action_values

ATOL = 1e-9


class LeanProbe:
    """Per-step record for `run_episode(step_metrics=...)`; builds one PoseGraph per layout."""

    def __init__(self, discount: float, action_ids) -> None:
        self.discount, self.action_ids = discount, list(action_ids)
        self._graphs: dict[str, PoseGraph] = {}

    def graph(self, sim: MiniGridSim) -> PoseGraph:
        key = layout_key(sim)
        if key not in self._graphs:
            self._graphs[key] = PoseGraph(sim, self.discount)
        return self._graphs[key]

    def __call__(self, sim: MiniGridSim, agent, action: int) -> dict[str, float]:
        g = self.graph(sim)
        p = g.index[sim.pose()]
        plan = agent.last_plan
        fav = first_action_values(plan.candidates, plan.scores, self.action_ids).double().numpy()
        row = {"pose_index": p, "action": action, "reward": g.reward[p, action], "terminal": float(g.terminal[p, action]),
               "v_star": g.value[p], "steps_to_goal": g.steps_to_goal[p]}
        row.update({f"q{a}": g.q[p, a] for a in range(3)})
        row.update({f"fav{a}": fav[a] for a in range(3)})
        return row


def episode_arrays(record) -> dict[str, np.ndarray]:
    """Stack an EpisodeRecord's step metrics into arrays (T,)."""
    rows = record.step_metrics
    return {k: np.asarray([r[k] for r in rows]) for k in rows[0]}


def check_episode(record, steps: dict, discount: float, max_steps: int) -> dict[str, Any]:
    """Rewards, termination and timeout semantics of one episode. Raises on any inconsistency."""
    total = float(steps["reward"].sum())
    if abs(total - record.episode_return) > ATOL:
        raise AssertionError(f"oracle rewards {total} != logged return {record.episode_return} (seed {record.env_seed})")
    last_terminal = bool(steps["terminal"][-1])
    if record.success != last_terminal or (record.success and record.length > max_steps):
        raise AssertionError(f"success flag inconsistent with the last transition (seed {record.env_seed})")
    if steps["terminal"][:-1].any():
        raise AssertionError(f"terminal transition before the end of episode {record.env_seed}")
    timeout = (not record.success) and record.length == max_steps
    if not record.success and not timeout:
        raise AssertionError(f"episode {record.env_seed} ended without success or timeout")
    discounted = float(np.sum(steps["reward"] * discount ** np.arange(len(steps["reward"]))))
    return {"env_seed": record.env_seed, "success": bool(record.success), "timeout": timeout, "other_termination": False,
            "length": int(record.length), "return": float(record.episode_return), "discounted_return": discounted}


# ---- oscillation -------------------------------------------------------------------
def persistent_cycle(states: np.ndarray, min_tail: int = 4) -> tuple[int, int] | None:
    """(onset t, period p) of the persistent cycle, or None. Smallest onset; smallest period for it."""
    s = list(states)
    T = len(s)
    best = None
    for p in range(1, T // 2 + 1):
        # smallest t such that s_i == s_{i+p} for all t <= i < T - p
        t = T - p
        while t > 0 and s[t - 1] == s[t - 1 + p]:
            t -= 1
        if T - t >= max(2 * p, min_tail) and (best is None or t < best[0]):
            best = (t, p)
    return best


def repeated_cycles(states: np.ndarray) -> tuple[int, float]:
    """(longest p with an immediately repeated segment, fraction of steps covered by such segments)."""
    s = list(states)
    T = len(s)
    covered = np.zeros(T, dtype=bool)
    longest = 0
    for p in range(1, T // 2 + 1):
        for i in range(T - 2 * p + 1):
            if s[i:i + p] == s[i + p:i + 2 * p]:
                longest = max(longest, p)
                covered[i:i + 2 * p] = True
    return longest, float(covered.mean()) if T else 0.0


def oscillation_stats(states: np.ndarray, actions: np.ndarray, min_tail: int = 4) -> dict[str, Any]:
    """All per-episode oscillation quantities of the spec."""
    T = len(states)
    seen, first_revisit = {}, None
    for t, s in enumerate(states):
        if s in seen and first_revisit is None:
            first_revisit = t
        seen.setdefault(s, t)
    pairs: dict[tuple, int] = {}
    for s, a in zip(states.tolist(), actions.tolist()):
        pairs[(s, a)] = pairs.get((s, a), 0) + 1
    cyc = persistent_cycle(states, min_tail)
    longest, frac = repeated_cycles(states)
    out = {"steps": T, "unique_states": len(seen), "first_revisit": first_revisit,
           "repeated_pairs": sum(1 for c in pairs.values() if c >= 2),
           "repeat_occurrences": sum(c - 1 for c in pairs.values() if c >= 2),
           "longest_repeated_cycle": longest, "fraction_in_repeated_cycles": frac,
           "persistent_cycle": cyc is not None, "cycle_onset": None if cyc is None else cyc[0],
           "cycle_period": None if cyc is None else cyc[1], "time_in_cycle": 0 if cyc is None else T - cyc[0]}
    # deterministic memoryless policy: a revisit should start a cycle at the revisited state's first visit
    if first_revisit is not None:
        start = seen[states[first_revisit]]
        out["revisit_starts_cycle"] = bool(cyc is not None and cyc[0] <= start)
    else:
        out["revisit_starts_cycle"] = None
    return out


def first_divergence(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, Any] | None:
    """First step where two matched trajectories (same start) choose different actions, with the decision there."""
    n = min(len(a["action"]), len(b["action"]))
    for t in range(n):
        if a["pose_index"][t] != b["pose_index"][t]:
            raise AssertionError("matched trajectories reached different states before acting differently")
        if a["action"][t] != b["action"][t]:
            q = [a[f"q{k}"][t] for k in range(3)]
            va, vb = a["v_star"][t], b["v_star"][t]
            return {"step": t, "pose_index": int(a["pose_index"][t]), "steps_to_goal": float(a["steps_to_goal"][t]),
                    "action_a": int(a["action"][t]), "action_b": int(b["action"][t]),
                    "q_star": q, "a_optimal": bool(q[int(a["action"][t])] >= va - ATOL),
                    "b_optimal": bool(q[int(b["action"][t])] >= vb - ATOL),
                    "fav_a": [float(a[f"fav{k}"][t]) for k in range(3)], "fav_b": [float(b[f"fav{k}"][t]) for k in range(3)]}
    return None


# ---- statistics ----------------------------------------------------------------------
def cluster_bootstrap(values: np.ndarray, clusters: np.ndarray, num: int, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling whole clusters (layouts) with replacement."""
    keys = np.unique(clusters)
    groups = [values[clusters == k] for k in keys]
    means = np.empty(num)
    for i in range(num):
        pick = rng.integers(len(groups), size=len(groups))
        means[i] = np.concatenate([groups[j] for j in pick]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def hierarchical_bootstrap(per_seed: list[tuple[np.ndarray, np.ndarray]], num: int,
                           rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean of seed means, resampling layouts within each seed (seeds fixed)."""
    groups = [[v[c == k] for k in np.unique(c)] for v, c in per_seed]
    means = np.empty(num)
    for i in range(num):
        seed_means = []
        for g in groups:
            pick = rng.integers(len(g), size=len(g))
            seed_means.append(np.concatenate([g[j] for j in pick]).mean())
        means[i] = np.mean(seed_means)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---- privileged reference agents (docs/dynamics_blocked_spec.md) ------------------------------
def blocked_oracle_rollout(dynamics, z0: torch.Tensor, candidates: torch.Tensor, graph: PoseGraph, start: int,
                           forward_action: int) -> tuple[torch.Tensor, int]:
    """(N, H, D) rollout of the learned dynamics in which every step whose true transition (from `start`) is a
    blocked forward move keeps the previous latent exactly; plus the number of replaced steps."""
    cand = candidates.cpu().numpy()
    poses, _, valid, _ = graph.rollout(start, cand)
    before = np.concatenate([np.full((len(cand), 1), start), poses[:, :-1]], axis=1)
    blocked = torch.as_tensor(valid & (cand == forward_action) & (poses == before))
    z = z0.expand(len(cand), z0.shape[0])
    out = []
    with torch.no_grad():
        for k in range(cand.shape[1]):
            z = torch.where(blocked[:, k:k + 1], z, dynamics(z, candidates[:, k]))
            out.append(z)
    return torch.stack(out, dim=1), int(blocked.sum())


class BlockedOracleMPCAgent(MPCAgent):
    """The learned dynamics, except that every rollout step whose TRUE transition is a blocked forward move
    is replaced by an exact copy of the previous predicted latent (privileged reference: a perfect fix of
    blocked moves alone). Everything else, including all other steps, stays the model's prediction.
    Only for single-frame dynamics (history_length 1)."""

    def __init__(self, world_model, objective, candidates, sim: MiniGridSim, discount: float, forward_action: int = 2) -> None:
        super().__init__(world_model, objective, candidates)
        if self.history_length != 1:
            raise ValueError("BlockedOracleMPCAgent supports single-frame dynamics only")
        self.sim, self.discount, self.forward = sim, discount, forward_action
        self._graphs: dict[str, PoseGraph] = {}
        self.replaced_steps = 0

    def _graph(self) -> PoseGraph:
        key = layout_key(self.sim)
        if key not in self._graphs:
            self._graphs[key] = PoseGraph(self.sim, self.discount)
        return self._graphs[key]

    def _predictor(self):
        graph = self._graph()
        start = graph.index[self.sim.pose()]
        z0 = self._latents[-1]
        dynamics = self.world_model.dynamics

        def predict(_z_batch, candidates):
            out, replaced = blocked_oracle_rollout(dynamics, z0, candidates, graph, start, self.forward)
            self.replaced_steps += replaced
            return out

        return predict
