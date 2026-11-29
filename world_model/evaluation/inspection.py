"""Episode inspection: full decision traces for selected evaluation episodes (privileged, evaluation only).

The core suite logs per-step *summaries* (regret, exploitation gap, ...). To
see why the planner chose an action, `trace_episode` re-runs a chosen
evaluation episode with the same trained model, the same agent class and the
same `StepProbe`, and records every quantity the decision depended on.
`validate_trace` then checks that the re-run reproduces the logged metrics,
and that every derived number (argmax, first-action reductions, gaps, returns)
follows from the saved arrays. A trace that fails validation does not describe
the logged experiment and must not be used to interpret it.

Two kinds of values are kept apart (never mixed in one array):
  * sequence values, one per candidate c in C = A^H:
        J_model(c)      the objective on the model's predicted latents (what the planner maximizes)
        J_sim_latent(c) the same objective on the encoded *true* future observations
                        (clairvoyant under partial observability; isolates dynamics error)
        G_sim(c)        true discounted H-step simulator return + gamma^H V*(s_H) if not terminated
  * first-action values, one per action a:
        V_model(a) = max_{c: c_0 = a} J_model(c),  V_sim(a) likewise,  Q*(a) = max_{c: c_0 = a} G_sim(c)
The planner executes argmax_a V_model(a) = first action of argmax_c J_model(c).

Exploitation gap (as logged): J_model(c*) - J_sim_latent(c*).
Oracle overestimate (added here): J_model(c*) - G_sim(c*). It also contains
head error (termination and value), so it is not a pure dynamics quantity.

Latent predictions are reported as numbers (feature error, predicted
termination, values). They are never rendered as images. The frames shown
along a candidate sequence are the *actual* observations at the true future
poses (privileged counterfactual for the non-executed steps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from world_model.envs.minigrid import MiniGridSim
from world_model.evaluation.planning_experiment import LayoutCache, StepProbe
from world_model.evaluation.rollout import EpisodeRecord, run_episode
from world_model.planning.mpc import MPCAgent, first_action_values

# Sequences whose full predicted-vs-true rollout is recorded at each step.
TRACKED = ("selected", "oracle_best", "sim_latent_best")


class TracingMPCAgent(MPCAgent):
    """`MPCAgent` that keeps the predictor it planned with.

    After `act`, the agent's context already contains the action just
    chosen, so rebuilding the predictor then would shift the history window
    of a history model by one step. Keeping the planning-time predictor
    avoids that.
    """

    def _predictor(self):
        self.planning_predict = super()._predictor()
        return self.planning_predict


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


class TraceProbe:
    """Wraps the rich `StepProbe` (so the logged metrics come from identical code) and records the full decision."""

    def __init__(self, config: dict[str, Any], cache: LayoutCache) -> None:
        self.cache = cache
        self.probe = StepProbe(config, cache, rich=True)
        self.steps: list[dict[str, Any]] = []
        self.needed_poses: set[int] = set()

    def __call__(self, sim: MiniGridSim, agent: TracingMPCAgent, action: int) -> dict[str, float]:
        metrics = self.probe(sim, agent, action)
        graph, latents = self.cache.get(sim)
        pose = graph.index[sim.pose()]
        plan_ = agent.last_plan
        candidates = plan_.candidates.cpu()
        cand_np = candidates.numpy()
        action_ids = list(range(graph.q.shape[1]))
        j_model = plan_.scores.cpu().double()
        g_sim = torch.as_tensor(graph.sequence_values(pose, cand_np))
        poses, rewards, valid, alive = graph.rollout(pose, cand_np)
        z_t = agent._latents[-1]
        objective = agent.objective
        with torch.no_grad():
            j_sim = objective(latents[pose], latents[torch.as_tensor(poses)], candidates).double()
        indices = {"selected": plan_.best_index, "oracle_best": int(torch.argmax(g_sim)),
                   "sim_latent_best": int(torch.argmax(j_sim))}
        tracked = {name: self._rollout(agent, objective, latents, graph, z_t, candidates, poses, rewards, valid,
                                       alive, i) for name, i in indices.items()}
        self.needed_poses.update([pose, *poses[list(indices.values())].ravel().tolist()])
        for record in tracked.values():
            self.needed_poses.update(record["nearest_pose"].tolist())
        self.steps.append({
            "pose": np.array(sim.pose()), "pose_index": pose, "action": action, "metrics": dict(metrics),
            "observation_latent": z_t.cpu().double().numpy(),
            "candidates": cand_np, "j_model": j_model.numpy(), "j_sim_latent": j_sim.numpy(),
            "g_sim": g_sim.numpy(), "indices": indices, "tracked": tracked,
            "v_model": first_action_values(candidates, j_model, action_ids).numpy(),
            "v_sim_latent": first_action_values(candidates, j_sim, action_ids).numpy(),
            "q_star": graph.q[pose].copy(), "v_star": float(graph.value[pose]),
        })
        return metrics

    @staticmethod
    def _rollout(agent, objective, latents, graph, z_t, candidates, poses, rewards, valid, alive, index):
        """Predicted vs. true latent trajectory of one candidate, with heads evaluated on both."""
        seq = candidates[index : index + 1]
        true_poses = torch.as_tensor(poses[index])
        with torch.no_grad():
            predicted = agent.planning_predict(None, seq)[0]  # (H, D)
            true = latents[true_poses]  # (H, D) encoded actual future observations
            before_pred = torch.cat([z_t.unsqueeze(0), predicted[:-1]])
            before_true = torch.cat([z_t.unsqueeze(0), true[:-1]])
            p_pred = torch.sigmoid(objective.termination(before_pred, seq[0]))
            p_true = torch.sigmoid(objective.termination(before_true, seq[0]))
            v_pred, v_true = objective.value(predicted), objective.value(true)
            j_recomputed = objective(z_t, predicted.unsqueeze(0), seq)[0]
            nearest = torch.cdist(predicted.to(latents.dtype), latents)
        diff = (predicted - true).double()
        return {
            "actions": seq[0].numpy(), "true_poses": poses[index].copy(),
            "true_rewards": rewards[index].copy(), "valid": valid[index].copy(), "alive": bool(alive[index]),
            "predicted_latents": predicted.double().numpy(), "true_latents": true.double().numpy(),
            "feature_mse": diff.pow(2).mean(dim=1).numpy(),
            "copy_mse": (z_t.unsqueeze(0) - true).double().pow(2).mean(dim=1).numpy(),
            "cosine_distance": (1 - torch.nn.functional.cosine_similarity(predicted, true, dim=1)).double().numpy(),
            "p_terminate_predicted": p_pred.double().numpy(), "p_terminate_true_latent": p_true.double().numpy(),
            "value_predicted": v_pred.double().numpy(), "value_true_latent": v_true.double().numpy(),
            "v_star_true": graph.value[poses[index]].copy(),
            "j_model_recomputed": float(j_recomputed),
            # Privileged retrieval: the pose whose actual observation encodes closest to each prediction.
            # A reading aid for "where the model thinks it is going", not a prediction image.
            "nearest_pose": nearest.argmin(dim=1).numpy(),
            "nearest_distance": nearest.min(dim=1).values.double().numpy(),
            "true_distance": (predicted - true).norm(dim=1).double().numpy(),
        }


def trace_episode(config: dict[str, Any], trained: dict[str, Any], sim: MiniGridSim, cache: LayoutCache,
                  objective, candidates: torch.Tensor, env_seed: int, max_steps: int) -> dict[str, Any]:
    """Re-run one evaluation episode of the deployable agent (learned dynamics, learned value) and record it."""
    agent = TracingMPCAgent(trained["world_model"], objective, candidates)
    probe = TraceProbe(config, cache)
    record: EpisodeRecord = run_episode(sim, agent, env_seed, max_steps, step_metrics=probe)
    sim.reset(env_seed)
    graph, _ = cache.get(sim)
    frames = {int(p): sim.render_pose(graph.poses[p]) for p in sorted(probe.needed_poses)}
    cells = sim.layout_cells()
    return {
        "env_seed": env_seed, "success": bool(record.success), "length": record.length,
        "return": record.episode_return, "terminated": record.terminated, "truncated": record.truncated,
        "cumulative_regret": record.cumulative_regret, "steps": probe.steps, "frames": frames,
        "poses": np.array(graph.poses), "goal": sim.goal_position(),
        "layout": {f"{x},{y}": kind for (x, y), kind in cells.items()},
        "discount": float(objective.discount), "horizon": int(candidates.shape[1]),
    }


# ---- failure analysis ---------------------------------------------------------------
def failure_markers(trace: dict[str, Any], error_threshold: float, atol: float = 1e-6) -> dict[str, Any]:
    """First-occurrence markers along an episode, and a per-step attribution of suboptimal decisions.

    significant prediction error: the one-step feature MSE of the *executed* action exceeds
        `error_threshold` (the caller documents how it was chosen).
    oracle disagreement: the executed action is not Q*-optimal (top_agreement = 0).
    overestimated selection: J_model(c*) - G_sim(c*) exceeds the state's action gap
        max(Q*) - second max(Q*), i.e. an overestimate large enough to reorder first actions.
    attribution of each suboptimal step (per-step counterfactual with the same heads):
        "dynamics"     the planner on encoded true futures would have chosen a Q*-optimal action
        "not_dynamics" it would not; the error comes from the heads, the objective, or (egocentric)
                       from latents that cannot distinguish the relevant states
    """
    steps = trace["steps"]
    one_step = np.array([s["tracked"]["selected"]["feature_mse"][0] for s in steps])
    agreement = np.array([s["metrics"]["top_agreement"] for s in steps])
    best = [s["indices"]["selected"] for s in steps]
    overestimate = np.array([s["j_model"][b] - s["g_sim"][b] for s, b in zip(steps, best)])
    action_gap = np.array([s["metrics"]["action_gap"] for s in steps])
    attribution = ["optimal" if a else ("dynamics" if s["metrics"]["top_agreement_perfect_dynamics"]
                                        else "not_dynamics") for a, s in zip(agreement, steps)]

    def first(mask) -> int | None:
        hits = np.flatnonzero(mask)
        return int(hits[0]) if hits.size else None

    return {
        "error_threshold": error_threshold,
        "first_significant_prediction_error": first(one_step > error_threshold),
        "first_oracle_disagreement": first(agreement == 0),
        "first_overestimated_selection": first(overestimate > np.maximum(action_gap, atol)),
        "first_dynamics_caused_suboptimal": first(np.array(attribution) == "dynamics"),
        "attribution": attribution,
        "attribution_counts": {k: attribution.count(k) for k in ("optimal", "dynamics", "not_dynamics")},
        "one_step_mse": one_step.tolist(), "oracle_overestimate": overestimate.tolist(),
        "outcome": {"success": trace["success"], "length": trace["length"], "truncated": trace["truncated"],
                    "return": trace["return"]},
    }


# ---- representative episodes ---------------------------------------------------------
def select_episodes(episodes: list[dict[str, Any]], per_category: int, seed: int) -> dict[str, Any]:
    """Choose episodes to inspect by fixed rules, so the set is not hand-picked.

    random_success / random_failure / random_any: uniform without replacement (seeded);
    high_gap / low_gap: the episodes with the largest / smallest mean exploitation gap.
    Returns the selection with the population size of every category, so a
    reader can see e.g. "2 of 3 failures shown".
    """
    rng = np.random.default_rng(seed)

    def sample(pool):
        pool = sorted(pool, key=lambda e: e["env_seed"])
        take = min(per_category, len(pool))
        return [pool[i]["env_seed"] for i in rng.choice(len(pool), size=take, replace=False)] if take else []

    gaps = sorted((e for e in episodes if e.get("mean_exploitation_gap") is not None
                   and math.isfinite(e["mean_exploitation_gap"])), key=lambda e: (e["mean_exploitation_gap"], e["env_seed"]))
    successes = [e for e in episodes if e["success"] == 1.0]
    failures = [e for e in episodes if e["success"] != 1.0]
    categories = {
        "random_success": (sample(successes), len(successes)),
        "random_failure": (sample(failures), len(failures)),
        "random_any": (sample(episodes), len(episodes)),
        "high_gap": ([e["env_seed"] for e in gaps[::-1][:per_category]], len(gaps)),
        "low_gap": ([e["env_seed"] for e in gaps[:per_category]], len(gaps)),
    }
    by_seed: dict[int, list[str]] = {}
    for name, (seeds, _) in categories.items():
        for s in seeds:
            by_seed.setdefault(int(s), []).append(name)
    return {"rule": {"per_category": per_category, "seed": seed},
            "categories": {k: {"env_seeds": [int(s) for s in v], "population": n} for k, (v, n) in categories.items()},
            "episodes": by_seed}


# ---- validation -------------------------------------------------------------------
def _close(a, b, atol) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=atol, equal_nan=True))


def validate_trace(trace: dict[str, Any], logged_steps: list[dict[str, Any]], logged_episode: dict[str, Any] | None,
                   sim: MiniGridSim, atol: float = 1e-6) -> list[Check]:
    """Consistency checks between a trace, the experiment logs, and the simulator.

    Every check recomputes its quantity from the saved arrays or by replay. It never reads
    the value it is checking from the same place it was written.
    """
    steps, checks = trace["steps"], []
    add = lambda name, ok, detail="": checks.append(Check(name, bool(ok), detail))  # noqa: E731

    # 1. Replay the executed actions from reset: poses, observations, outcome.
    sim.reset(trace["env_seed"])
    replay_ok, frame_ok = True, True
    for s in steps:
        replay_ok &= tuple(s["pose"]) == sim.pose()
        frame_ok &= np.array_equal(trace["frames"][s["pose_index"]], sim.observe())
        sim.step(int(s["action"]))
    add("replay_poses", replay_ok, "executed actions reproduce the recorded poses")
    add("replay_frames", frame_ok, "stored frames equal the simulator observation at each visited pose")
    add("replay_outcome", sim.is_success() == trace["success"] and len(steps) == trace["length"],
        f"success={sim.is_success()} length={len(steps)}")

    # 2. Agreement with the experiment logs.
    if logged_steps is not None:
        same_length = len(logged_steps) == len(steps)
        mismatched = sorted({k for s, l in zip(steps, logged_steps) for k, v in l.items()
                             if k in s["metrics"] and not _close(s["metrics"][k], v, atol)})
        add("logged_step_metrics", same_length and not mismatched,
            f"{len(steps)} traced vs {len(logged_steps)} logged steps; mismatched keys: {mismatched or 'none'}")
    if logged_episode is not None:
        ok = (float(trace["success"]) == logged_episode["success"] and trace["length"] == logged_episode["length"]
              and _close(trace["return"], logged_episode["return"], atol))
        add("logged_episode_outcome", ok, f"logged success={logged_episode['success']} length={logged_episode['length']}")

    # 3. Planner internals, recomputed from the saved sequence values.
    argmax_ok = all(int(np.argmax(s["j_model"])) == s["indices"]["selected"]
                    and int(s["candidates"][s["indices"]["selected"], 0]) == s["action"] for s in steps)
    add("selected_is_argmax", argmax_ok, "c* = argmax J_model and its first action was executed")
    # The recompute scores one sequence; the planner scored all |A|^H in one batch. float32 reductions differ
    # with batch size, and the difference grows with |J| (diverged rollouts reach |J| ~ 2), so the tolerance
    # is relative: rtol 1e-4 (observed up to 2.4e-5). The decision itself is checked exactly above.
    recompute = [(s["tracked"]["selected"]["j_model_recomputed"], s["j_model"][s["indices"]["selected"]])
                 for s in steps]
    recompute_ok = all(np.isclose(a, b, rtol=1e-4, atol=1e-6) for a, b in recompute)
    worst = max((abs(a - b) / max(abs(b), 1e-12) for a, b in recompute), default=0.0)
    add("objective_recomputed", recompute_ok,
        f"objective on the saved predicted latents reproduces J_model(c*) (float32; worst relative diff {worst:.1e})")

    # 4. First-action values vs. sequence values (kept distinct, linked only by the max reduction).
    def reduce(values, candidates, num_actions):
        return np.array([values[candidates[:, 0] == a].max() for a in range(num_actions)])

    fa_ok = all(_close(reduce(s["j_model"], s["candidates"], len(s["q_star"])), s["v_model"], atol)
                and _close(reduce(s["g_sim"], s["candidates"], len(s["q_star"])), s["q_star"], 1e-9)
                and int(np.argmax(s["v_model"])) == s["action"] and _close(s["q_star"].max(), s["v_star"], 1e-9)
                for s in steps)
    add("first_action_reductions", fa_ok, "V_model = max over sequences per first action; Q* = same reduction of G_sim")

    # 5. Logged metrics recomputed independently from the saved arrays and compared with the experiment
    #    log (with the re-run's probe output only when no log is available).
    reference = logged_steps if logged_steps is not None and len(logged_steps) == len(steps) else [
        s["metrics"] for s in steps]
    source = "experiment log" if reference is logged_steps else "re-run probe (no log)"
    gap_ok = all(_close(s["j_model"][s["indices"]["selected"]] - s["j_sim_latent"][s["indices"]["selected"]],
                        r["exploitation_gap"], atol) for s, r in zip(steps, reference))
    add("exploitation_gap_recomputed", gap_ok, f"J_model(c*) - J_sim_latent(c*) from saved scores equals the {source}")
    regret_ok = all(_close(s["v_star"] - s["q_star"][s["action"]], r["regret"], atol) for s, r in zip(steps, reference))
    add("regret_recomputed", regret_ok, f"V*(s) - Q*(s, a) from saved oracle values equals the {source}")

    # 6. G_sim of every tracked sequence from its saved true rewards and terminal V*.
    gamma = trace["discount"]
    g_ok = True
    for s in steps:
        for name, r in s["tracked"].items():
            weights = gamma ** np.arange(len(r["true_rewards"]))
            expected = (weights * r["true_rewards"]).sum() + (
                gamma ** len(r["true_rewards"]) * r["v_star_true"][-1] if r["alive"] else 0.0)
            g_ok &= _close(expected, s["g_sim"][s["indices"][name]], 1e-9)
    add("g_sim_from_rewards", g_ok, "G_sim(c) = sum gamma^k r_k + gamma^H V*(s_H) for every tracked sequence")

    # 7. The 'actual consequence' of the executed action is the next observation the agent encoded.
    next_ok = all(_close(a["tracked"]["selected"]["true_latents"][0], b["observation_latent"], 1e-4)
                  for a, b in zip(steps[:-1], steps[1:]))
    add("next_latent_matches_next_observation", next_ok,
        "true latent after the executed action equals the agent's encoding of its next observation")
    return checks


# ---- serialization ----------------------------------------------------------------
def to_arrays(trace: dict[str, Any]) -> dict[str, np.ndarray]:
    """Flatten a trace into named arrays (stacked over steps) for `np.savez_compressed`."""
    steps = trace["steps"]
    arrays: dict[str, np.ndarray] = {
        "pose": np.stack([s["pose"] for s in steps]), "pose_index": np.array([s["pose_index"] for s in steps]),
        "action": np.array([s["action"] for s in steps]),
        "observation_latent": np.stack([s["observation_latent"] for s in steps]),
        "candidates": steps[0]["candidates"],
        **{f"sequence/{k}": np.stack([s[k] for s in steps]) for k in ("j_model", "j_sim_latent", "g_sim")},
        **{f"first_action/{k}": np.stack([s[k] for s in steps]) for k in ("v_model", "v_sim_latent", "q_star")},
        "first_action/v_star": np.array([s["v_star"] for s in steps]),
        "frame_poses": np.array(sorted(trace["frames"])),
        "frames": np.stack([trace["frames"][p] for p in sorted(trace["frames"])]),
    }
    for name in TRACKED:
        arrays[f"index/{name}"] = np.array([s["indices"][name] for s in steps])
        for key, value in steps[0]["tracked"][name].items():
            arrays[f"tracked/{name}/{key}"] = np.stack([np.asarray(s["tracked"][name][key]) for s in steps])
    for key in steps[0]["metrics"]:
        arrays[f"metrics/{key}"] = np.array([s["metrics"][key] for s in steps], dtype=float)
    return arrays
