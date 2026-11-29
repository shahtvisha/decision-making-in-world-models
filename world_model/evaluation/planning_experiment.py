"""Experiments 2, 3, and 6: decision quality of MPC across planning horizons.

Held-out (test-split) layouts, with the *same* episodes (seeds, start poses)
for every horizon (paired design). At every visited state s, with candidate
set C = all |A|^H sequences:

  J_model(c)      planner score: TaskObjective on learned-dynamics predictions
  J_sim_latent(c) same objective on encoded *true* future observations
                  (perfect dynamics; under partial observability this is
                  clairvoyant, because it sees what the true state will show)
  G_sim(c)        exact simulator return plus gamma^H V*(s_H)
                  (planning-aligned oracle)
  Q*(s, a)        exact state-informed optimal action value. With the
                  expert continuation and a V* terminal value, the
                  fixed-continuation oracle Q^pi_H equals Q* for every H
                  (tested), so it is not recomputed here. The first-action
                  reduction of G_sim equals Q* as well, which is asserted at
                  every step.

Per-step metrics: regret V*(s) - Q*(s, a_hat) for the model's action and for
the perfect-dynamics action; top-action agreement; first-action Kendall tau
vs Q*; sequence-level Spearman of J_model / J_sim_latent vs G_sim; the
exploitation gap J_model(c*) - J_sim_latent(c*); and stratification labels
(goal visible, steps to goal, action gap).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, allocate_layout_seeds, layout_key, make_minigrid_sim
from world_model.evaluation.ranking import kendall_tau_b, spearman_rho
from world_model.evaluation.regret import summarize
from world_model.evaluation.rollout import EpisodeRecord, run_episode
from world_model.planning.mpc import MPCAgent, enumerate_action_sequences, first_action_values, plan
from world_model.planning.objectives import TaskObjective, build_objective
from world_model.training.run import load_trained, run_dir
from world_model.utils.config import get, require
from world_model.utils.logging import MetricsWriter

MATCHED_SECTIONS = ("environment", "task", "encoder", "dynamics", "heads")


class DecisionProbe:
    """Per-step metrics callback for `run_episode` (privileged side)."""

    def __init__(self, world_model, objective: TaskObjective, atol: float, batch_size: int = 512) -> None:
        self.world_model = world_model
        self.objective = objective
        self.atol = atol
        self.batch_size = batch_size
        self._layout: str | None = None

    def _prepare(self, sim: MiniGridSim) -> None:
        key = layout_key(sim)
        if key == self._layout:
            return
        self._layout = key
        self.graph = PoseGraph(sim, self.objective.discount)
        table = self.graph.observation_table(sim)
        with torch.no_grad():
            self.latents = torch.cat([
                self.world_model.encode(torch.from_numpy(table[i : i + self.batch_size]))
                for i in range(0, len(table), self.batch_size)
            ])

    def __call__(self, sim: MiniGridSim, agent: MPCAgent, action: int) -> dict[str, float]:
        self._prepare(sim)
        graph, plan = self.graph, agent.last_plan
        pose = graph.index[sim.pose()]
        q, v = graph.q[pose], graph.value[pose]
        candidates = plan.candidates.cpu()
        actions = list(range(q.shape[0]))
        j_model = plan.scores.cpu().double()
        g_sim = torch.as_tensor(graph.sequence_values(pose, candidates.numpy()))
        if not np.allclose(first_action_values(candidates, g_sim, actions).numpy(), q, atol=1e-9):
            raise AssertionError("planning-aligned oracle disagrees with Q*; PoseGraph or candidate set is wrong")
        poses, _, _, _ = graph.rollout(pose, candidates.numpy())
        with torch.no_grad():
            j_sim_latent = self.objective(self.latents[pose], self.latents[torch.as_tensor(poses)], candidates).double()
        v_model = first_action_values(candidates, j_model, actions).numpy()
        v_sim_latent = first_action_values(candidates, j_sim_latent, actions).numpy()
        a_sim_latent = int(np.argmax(v_sim_latent))
        sorted_q = np.sort(q)[::-1]
        return {
            "regret": float(v - q[action]),
            "regret_perfect_dynamics": float(v - q[a_sim_latent]),
            "model_matches_perfect_dynamics": float(action == a_sim_latent),
            "top_agreement": float(q[action] >= v - self.atol),
            "top_agreement_perfect_dynamics": float(q[a_sim_latent] >= v - self.atol),
            "kendall_first_action": kendall_tau_b(v_model, q),
            "kendall_first_action_perfect_dynamics": kendall_tau_b(v_sim_latent, q),
            "spearman_sequences": spearman_rho(j_model.numpy(), g_sim.numpy()),
            "spearman_sequences_perfect_dynamics": spearman_rho(j_sim_latent.numpy(), g_sim.numpy()),
            "spearman_model_vs_perfect_dynamics": spearman_rho(j_model.numpy(), j_sim_latent.numpy()),
            "exploitation_gap": float(j_model[plan.best_index] - j_sim_latent[plan.best_index]),
            "mean_score_bias": float((j_model - j_sim_latent).mean()),
            "action_gap": float(sorted_q[0] - sorted_q[1]),
            "steps_to_goal": float(graph.steps_to_goal[pose]),
            "goal_visible": float(sim.goal_visible()),
        }


def _episode_summary(record: EpisodeRecord, start_steps: float) -> dict[str, Any]:
    steps = record.step_metrics or []
    mean = {key: float(np.nanmean([m[key] for m in steps])) for key in steps[0]} if steps else {}
    return {
        "env_seed": record.env_seed, "success": record.success, "length": record.length,
        "return": record.episode_return, "start_steps_to_goal": start_steps,
        "excess_steps": record.length - start_steps if record.success else None,
        "cumulative_regret": record.cumulative_regret, **{f"mean_{k}": val for k, val in mean.items()},
    }


def _check_matches_training(config: dict[str, Any], trained_config: dict[str, Any]) -> None:
    for section in MATCHED_SECTIONS:
        if config[section] != trained_config[section]:
            raise ValueError(f"config section {section!r} differs from the trained run's; evaluation would be invalid")


def evaluation_seeds(config: dict[str, Any], sim: MiniGridSim) -> list[int]:
    """Deterministic held-out episodes: the same list for every horizon and model."""
    splits = allocate_layout_seeds(sim, tuple(require(config, "data.layout_seed_range")),
                                   require(config, "data.split_fractions"), int(require(config, "data.split_seed")))
    rng = np.random.default_rng(int(require(config, "reproducibility.seed")) + 2)
    return rng.permutation(splits["test"])[: int(require(config, "evaluation.num_eval_episodes"))].tolist()


def run_planning_evaluation(config: dict[str, Any]) -> Path:
    directory = run_dir(config)
    trained = load_trained(directory)
    _check_matches_training(config, trained["config"])
    world_model = trained["world_model"]
    objective = build_objective(config, trained["termination"], trained["value"])
    if not isinstance(objective, TaskObjective):
        raise NotImplementedError("decision probing is implemented for the task objective only")
    discount = float(require(config, "task.discount"))
    sim = make_minigrid_sim(config)
    seeds = evaluation_seeds(config, sim)
    action_ids = require(config, "environment.action_ids")
    max_steps = int(require(config, "evaluation.max_episode_steps"))
    probe = DecisionProbe(world_model, objective, float(get(config, "evaluation.ranking_atol") or 0.0))
    out = directory / "planning"
    summary: dict[str, Any] = {"seeds": seeds, "horizons": {}}
    for horizon in require(config, "evaluation.planning_horizons"):
        candidates = enumerate_action_sequences(action_ids, horizon, int(require(config, "planning.max_candidates")))
        agent = MPCAgent(world_model, objective, candidates)
        steps_writer = MetricsWriter(out / f"H{horizon}_steps.jsonl")
        episodes = []
        for seed in seeds:
            sim.reset(seed)
            graph = PoseGraph(sim, discount)
            start_steps = float(graph.steps_to_goal[graph.index[sim.pose()]])
            record = run_episode(sim, agent, seed, max_steps, step_metrics=probe, metadata={"horizon": horizon})
            for t, metrics in enumerate(record.step_metrics or []):
                steps_writer.write({"env_seed": seed, "t": t, "horizon": horizon, **metrics})
            episodes.append(_episode_summary(record, start_steps))
        (out / f"H{horizon}_episodes.json").write_text(json.dumps(episodes, indent=2))
        summary["horizons"][str(horizon)] = aggregate(episodes)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return out / "summary.json"


def aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and standard error over *episodes* (the independent unit), per metric."""
    result: dict[str, Any] = {"num_episodes": len(episodes)}
    keys = ["success", "length", "cumulative_regret"] + [k for k in episodes[0] if k.startswith("mean_")]
    for key in keys:
        values = [float(e[key]) for e in episodes if e[key] is not None and not np.isnan(float(e[key]))]
        dropped = len(episodes) - len(values)
        stats = summarize(values) if values else None
        result[key] = {"mean": stats.mean if stats else None, "sem": stats.sem if stats else None,
                       "n": stats.n if stats else 0, "n_undefined": dropped}
    successes = [e["excess_steps"] for e in episodes if e["excess_steps"] is not None]
    result["excess_steps_successful"] = summarize(successes).__dict__ if successes else None
    return result


class PerfectDynamicsAgent:
    """Evaluation control (privileged): the same exhaustive MPC and TaskObjective,
    but "predictions" are the encoded true future observations (J_sim_latent).

    Its closed-loop performance bounds what a perfect dynamics model could
    achieve with this encoder and these heads. Under partial observability
    it is clairvoyant: it sees what the true state will show.
    """

    def __init__(self, sim: MiniGridSim, world_model, objective: TaskObjective, candidates: torch.Tensor,
                 discount: float) -> None:
        self.sim, self.world_model, self.objective = sim, world_model, objective
        self.candidates, self.discount = candidates, discount

    def reset(self, goal_observation=None) -> None:
        self.graph = PoseGraph(self.sim, self.discount)
        with torch.no_grad():
            self.latents = self.world_model.encode(torch.from_numpy(self.graph.observation_table(self.sim)))

    def act(self, observation: np.ndarray) -> int:
        start = self.graph.index[self.sim.pose()]
        poses, _, _, _ = self.graph.rollout(start, self.candidates.numpy())
        true_future = self.latents[torch.as_tensor(poses)]
        return plan(self.latents[start], None, lambda z, a: true_future, self.candidates, self.objective).first_action


def run_perfect_dynamics_control(config: dict[str, Any]) -> Path:
    """Closed-loop success of PerfectDynamicsAgent on the same held-out episodes as the main evaluation."""
    directory = run_dir(config)
    trained = load_trained(directory)
    _check_matches_training(config, trained["config"])
    objective = build_objective(config, trained["termination"], trained["value"])
    discount = float(require(config, "task.discount"))
    sim = make_minigrid_sim(config)
    seeds = evaluation_seeds(config, sim)
    max_steps = int(require(config, "evaluation.max_episode_steps"))
    results: dict[str, Any] = {"seeds": seeds, "horizons": {}}
    for horizon in require(config, "evaluation.planning_horizons"):
        candidates = enumerate_action_sequences(require(config, "environment.action_ids"), horizon,
                                                int(require(config, "planning.max_candidates")))
        agent = PerfectDynamicsAgent(sim, trained["world_model"], objective, candidates, discount)
        episodes = [{"env_seed": s, "success": r.success, "length": r.length}
                    for s, r in ((s, run_episode(sim, agent, s, max_steps)) for s in seeds)]
        results["horizons"][str(horizon)] = {
            "success": summarize([float(e["success"]) for e in episodes]).__dict__,
            "length": summarize([float(e["length"]) for e in episodes]).__dict__,
            "episodes": episodes,
        }
    path = directory / "planning" / "perfect_dynamics_control.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    return path
