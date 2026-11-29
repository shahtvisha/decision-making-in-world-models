"""Closed-loop decision-quality evaluation (experiments 2, 3, 4, 6).

All agents use the same exhaustive MPC loop and the same held-out, paired
episodes (`evaluation.episode_seed`, independent of the training seed).
They differ in two factors:

    dynamics  learned (deployable) | perfect: encoded *true* future observations (privileged)
    value     learned V_hat        | exact:   V* of the decoded pose (privileged)

"Exact value" decodes a latent to the nearest pose latent in the layout's
observation table. It averages V* over all poses with that same latent: under
egocentric observations different poses can produce identical images, and
the average is the best an observation-based value could do in this layout.
Both privileged factors are *diagnostic upper bounds*, not deployable agents.
The termination head stays learned in every cell.

Reference agents (base level): the observation-constrained
`OptimisticMappingAgent` and the state-informed oracle (Q*-greedy;
success 1 and regret 0 by construction, so it is not run).

Per-step labels (privileged, evaluation only) for stratification:
    goal_visible     goal in the current egocentric view
    goal_seen        goal seen at any point in the episode (a perfect-memory egocentric agent knows it)
    info_sufficient  the reference agent, fed the same views and actions, would pick a Q*-optimal action
    reference_regret V*(s) - Q*(s, a_reference)
With top-down observations all information is available, so the labels are
1 and the reference regret is 0.

Quantities for the deployable agent (rich probe), per step and candidate set C = A^H:
  J_model, J_sim_latent (same objective on true future latents; clairvoyant
  under partial observability), G_sim (planning-aligned oracle, whose
  first-action reduction equals Q*, asserted each step), regret, agreement,
  rank correlations, and the exploitation gap J_model(c*) - J_sim_latent(c*).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from world_model.envs.minigrid import MiniGridSim, PoseGraph, allocate_layout_seeds, layout_key, make_minigrid_sim
from world_model.evaluation.ranking import kendall_tau_b, spearman_rho
from world_model.evaluation.reference_agent import OptimisticMappingAgent
from world_model.evaluation.regret import summarize
from world_model.evaluation.rollout import EpisodeRecord, run_episode
from world_model.planning.mpc import MPCAgent, enumerate_action_sequences, first_action_values, plan
from world_model.planning.objectives import TaskObjective
from world_model.training.run import BASE_SECTIONS, load_base, load_trained, model_dir, run_dir
from world_model.utils.config import get, require
from world_model.utils.logging import MetricsWriter

STRATA = ("goal_seen", "info_sufficient")
STRATIFIED_METRICS = ("regret", "top_agreement", "exploitation_gap", "spearman_sequences")


# ---- privileged helpers -------------------------------------------------------
class LayoutCache:
    """PoseGraph and encoded observation table of the current layout (privileged; cached per layout)."""

    def __init__(self, encoder: nn.Module, discount: float, batch_size: int = 512) -> None:
        self.encoder, self.discount, self.batch_size = encoder, discount, batch_size
        self._key: str | None = None

    def get(self, sim: MiniGridSim) -> tuple[PoseGraph, torch.Tensor]:
        key = layout_key(sim)
        if key != self._key:
            self._key = key
            self.graph = PoseGraph(sim, self.discount)
            table = self.graph.observation_table(sim)
            with torch.no_grad():
                self.latents = torch.cat([self.encoder(torch.from_numpy(table[i : i + self.batch_size]))
                                          for i in range(0, len(table), self.batch_size)])
        return self.graph, self.latents


class ExactValueFromLatent(nn.Module):
    """Privileged diagnostic value: V* averaged over the poses whose latent is nearest to z."""

    def __init__(self, latents: torch.Tensor, values: np.ndarray, tol: float = 1e-6) -> None:
        super().__init__()
        self.latents, self.tol = latents, tol
        self.values = torch.as_tensor(values, dtype=latents.dtype)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        distances = torch.cdist(z.to(self.latents.dtype), self.latents)
        nearest = distances <= distances.min(dim=1, keepdim=True).values + self.tol
        return ((nearest * self.values).sum(dim=1) / nearest.sum(dim=1)).to(z.dtype)


def task_objective(config: dict[str, Any], termination: nn.Module, value: nn.Module) -> TaskObjective:
    return TaskObjective(termination, value, float(require(config, "task.goal_reward")),
                         float(require(config, "task.step_cost")), float(require(config, "task.discount")))


# ---- agents -------------------------------------------------------------------
class ExactValueMPCAgent(MPCAgent):
    """Learned dynamics, exact-V* terminal value (privileged diagnostic)."""

    def __init__(self, world_model, config, termination, candidates, sim: MiniGridSim, cache: LayoutCache) -> None:
        super().__init__(world_model, task_objective(config, termination, termination), candidates)
        self.config, self.termination, self.sim, self.cache = config, termination, sim, cache

    def reset(self, goal_observation=None) -> None:
        graph, latents = self.cache.get(self.sim)
        self.objective = task_objective(self.config, self.termination, ExactValueFromLatent(latents, graph.value))
        super().reset(goal_observation)


class PerfectDynamicsAgent:
    """Perfect dynamics: the encoded true future observations replace predictions (privileged diagnostic).

    Under partial observability this is clairvoyant: it sees what the true
    state will show, which no history-based model can know.
    """

    def __init__(self, config, termination, value: nn.Module | None, candidates, sim: MiniGridSim,
                 cache: LayoutCache) -> None:
        self.config, self.termination, self.value = config, termination, value
        self.candidates, self.sim, self.cache = candidates, sim, cache
        self.last_plan = None

    def reset(self, goal_observation=None) -> None:
        graph, latents = self.cache.get(self.sim)
        value = self.value if self.value is not None else ExactValueFromLatent(latents, graph.value)
        self.objective = task_objective(self.config, self.termination, value)

    def act(self, observation: np.ndarray) -> int:
        graph, latents = self.cache.get(self.sim)
        start = graph.index[self.sim.pose()]
        poses, _, _, _ = graph.rollout(start, self.candidates.numpy())
        true_future = latents[torch.as_tensor(poses)]
        self.last_plan = plan(latents[start], None, lambda z, a: true_future, self.candidates, self.objective)
        return self.last_plan.first_action


# ---- per-step probes ------------------------------------------------------------
class StepProbe:
    """Per-step metrics callback for `run_episode`. `rich=True` adds the full decision decomposition
    (it needs the agent's `last_plan` and `objective`)."""

    def __init__(self, config: dict[str, Any], cache: LayoutCache, rich: bool = False) -> None:
        self.cache, self.rich = cache, rich
        self.atol = float(get(config, "evaluation.ranking_atol") or 0.0)
        self.full_information = require(config, "environment.observation_mode") == "topdown"
        self._shadow: OptimisticMappingAgent | None = None

    def _labels(self, sim: MiniGridSim, q: np.ndarray, v: float, action: int) -> dict[str, float]:
        if self.full_information:
            return {"goal_visible": 1.0, "goal_seen": 1.0, "info_sufficient": 1.0, "reference_regret": 0.0}
        if sim.step_count() == 0 or self._shadow is None:
            self._shadow = OptimisticMappingAgent()
        self._shadow.observe(sim.symbolic_view())
        reference_action = self._shadow.choose()
        labels = {
            "goal_visible": float(sim.goal_visible()),
            "goal_seen": float(self._shadow.goal is not None),
            "info_sufficient": float(q[reference_action] >= v - self.atol),
            "reference_regret": float(v - q[reference_action]),
        }
        self._shadow.update(action)
        return labels

    def __call__(self, sim: MiniGridSim, agent, action: int) -> dict[str, float]:
        graph, latents = self.cache.get(sim)
        pose = graph.index[sim.pose()]
        q, v = graph.q[pose], graph.value[pose]
        metrics = {"regret": float(v - q[action]), "top_agreement": float(q[action] >= v - self.atol),
                   "steps_to_goal": float(graph.steps_to_goal[pose]), **self._labels(sim, q, v, action)}
        if self.rich:
            metrics.update(self._decomposition(agent, graph, latents, pose, q, v, action))
        return metrics

    def _decomposition(self, agent, graph, latents, pose, q, v, action) -> dict[str, float]:
        plan_ = agent.last_plan
        candidates = plan_.candidates.cpu()
        actions = list(range(q.shape[0]))
        j_model = plan_.scores.cpu().double()
        g_sim = torch.as_tensor(graph.sequence_values(pose, candidates.numpy()))
        if not np.allclose(first_action_values(candidates, g_sim, actions).numpy(), q, atol=1e-9):
            raise AssertionError("planning-aligned oracle disagrees with Q*; PoseGraph or candidate set is wrong")
        poses, _, _, _ = graph.rollout(pose, candidates.numpy())
        with torch.no_grad():
            j_sim = agent.objective(latents[pose], latents[torch.as_tensor(poses)], candidates).double()
        v_model = first_action_values(candidates, j_model, actions).numpy()
        v_sim = first_action_values(candidates, j_sim, actions).numpy()
        a_sim = int(np.argmax(v_sim))
        sorted_q = np.sort(q)[::-1]
        return {
            "regret_perfect_dynamics": float(v - q[a_sim]),
            "model_matches_perfect_dynamics": float(action == a_sim),
            "top_agreement_perfect_dynamics": float(q[a_sim] >= v - self.atol),
            "kendall_first_action": kendall_tau_b(v_model, q),
            "spearman_sequences": spearman_rho(j_model.numpy(), g_sim.numpy()),
            "spearman_sequences_perfect_dynamics": spearman_rho(j_sim.numpy(), g_sim.numpy()),
            "spearman_model_vs_perfect_dynamics": spearman_rho(j_model.numpy(), j_sim.numpy()),
            "exploitation_gap": float(j_model[plan_.best_index] - j_sim[plan_.best_index]),
            "mean_score_bias": float((j_model - j_sim).mean()),
            "action_gap": float(sorted_q[0] - sorted_q[1]),
        }


# ---- aggregation ------------------------------------------------------------------
def episode_summary(record: EpisodeRecord, start_steps: float) -> dict[str, Any]:
    steps = record.step_metrics or []
    summary: dict[str, Any] = {
        "env_seed": record.env_seed, "success": float(record.success), "length": record.length,
        "return": record.episode_return, "start_steps_to_goal": start_steps,
        "excess_steps": record.length - start_steps if record.success else None,
        "cumulative_regret": record.cumulative_regret,
    }
    if steps:
        for key in steps[0]:
            values = np.array([m[key] for m in steps], dtype=float)
            summary[f"mean_{key}"] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
        for stratum in STRATA:
            for level in (0.0, 1.0):
                chosen = [m for m in steps if m[stratum] == level]
                summary[f"fraction_{stratum}={int(level)}"] = len(chosen) / len(steps)
                for key in STRATIFIED_METRICS:
                    values = np.array([m[key] for m in chosen if key in m], dtype=float)
                    summary[f"mean_{key}|{stratum}={int(level)}"] = (
                        float(np.nanmean(values)) if values.size and np.isfinite(values).any() else float("nan"))
    return summary


def aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and standard error over *episodes* (within one trained model), per metric. NaNs are counted."""
    result: dict[str, Any] = {"num_episodes": len(episodes)}
    for key in episodes[0]:
        if key in ("env_seed", "excess_steps"):
            continue
        values = [float(e[key]) for e in episodes if e.get(key) is not None and np.isfinite(float(e[key]))]
        stats = summarize(values) if values else None
        result[key] = {"mean": stats.mean if stats else None, "sem": stats.sem if stats else None,
                       "n": stats.n if stats else 0, "n_undefined": len(episodes) - len(values)}
    excess = [e["excess_steps"] for e in episodes if e["excess_steps"] is not None]
    result["excess_steps_successful"] = summarize(excess).__dict__ if excess else None
    return result


def evaluation_seeds(config: dict[str, Any], sim: MiniGridSim) -> list[int]:
    """Deterministic held-out episodes. They depend only on the data split and `evaluation.episode_seed`,
    never on the training seed, so every model, seed, and horizon is evaluated on the same episodes."""
    splits = allocate_layout_seeds(sim, tuple(require(config, "data.layout_seed_range")),
                                   require(config, "data.split_fractions"), int(require(config, "data.split_seed")))
    rng = np.random.default_rng(int(require(config, "evaluation.episode_seed")))
    return rng.permutation(splits["test"])[: int(require(config, "evaluation.num_eval_episodes"))].tolist()


def _check_matches(config: dict[str, Any], trained_config: dict[str, Any], sections) -> None:
    for section in sections:
        if config[section] != trained_config[section]:
            raise ValueError(f"config section {section!r} differs from the trained run's; evaluation would be invalid")


def _start_steps(sim: MiniGridSim, cache: LayoutCache, seed: int) -> float:
    sim.reset(seed)
    graph, _ = cache.get(sim)
    return float(graph.steps_to_goal[graph.index[sim.pose()]])


def evaluate_agent(agent_factory, config, sim, seeds, cache, probe, out: Path, name: str) -> dict[str, Any]:
    """Run one agent on the paired episodes for every planning horizon; write step logs and episode summaries."""
    max_steps = int(require(config, "evaluation.max_episode_steps"))
    results = {}
    for horizon in require(config, "evaluation.planning_horizons"):
        candidates = enumerate_action_sequences(require(config, "environment.action_ids"), horizon,
                                                int(require(config, "planning.max_candidates")))
        agent = agent_factory(candidates)
        writer = MetricsWriter(out / name / f"H{horizon}_steps.jsonl")
        episodes = []
        for seed in seeds:
            start_steps = _start_steps(sim, cache, seed)
            record = run_episode(sim, agent, seed, max_steps, step_metrics=probe, metadata={"horizon": horizon})
            for t, metrics in enumerate(record.step_metrics or []):
                writer.write({"env_seed": seed, "t": t, "horizon": horizon, **metrics})
            episodes.append(episode_summary(record, start_steps))
        (out / name / f"H{horizon}_episodes.json").write_text(json.dumps(episodes, indent=2))
        results[str(horizon)] = aggregate(episodes)
    return results


def run_planning_evaluation(config: dict[str, Any]) -> Path:
    """Model level: learned dynamics with the learned value (deployable, rich probe) and with exact V*."""
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    sim = make_minigrid_sim(config)
    seeds = evaluation_seeds(config, sim)
    cache = LayoutCache(trained["encoder"], float(require(config, "task.discount")))
    out = model_dir(config) / "planning"
    world_model, termination = trained["world_model"], trained["termination"]
    summary: dict[str, Any] = {"seeds": seeds, "cells": {}}
    summary["cells"]["learned_dynamics/learned_value"] = evaluate_agent(
        lambda c: MPCAgent(world_model, task_objective(config, termination, trained["value"]), c),
        config, sim, seeds, cache, StepProbe(config, cache, rich=True), out, "learned_dynamics_learned_value")
    if get(config, "evaluation.factorial"):
        summary["cells"]["learned_dynamics/exact_value"] = evaluate_agent(
            lambda c: ExactValueMPCAgent(world_model, config, termination, c, sim, cache),
            config, sim, seeds, cache, StepProbe(config, cache), out, "learned_dynamics_exact_value")
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2))
    return path


def run_base_diagnostics(config: dict[str, Any]) -> Path:
    """Base level (independent of the dynamics model): perfect-dynamics cells and the reference agent."""
    base = load_base(run_dir(config))
    _check_matches(config, base["config"], BASE_SECTIONS)
    sim = make_minigrid_sim(config)
    seeds = evaluation_seeds(config, sim)
    cache = LayoutCache(base["encoder"], float(require(config, "task.discount")))
    out = run_dir(config) / "diagnostics"
    termination = base["termination"]
    summary: dict[str, Any] = {"seeds": seeds, "cells": {}}
    for name, value in (("learned_value", base["value"]), ("exact_value", None)):
        summary["cells"][f"perfect_dynamics/{name}"] = evaluate_agent(
            lambda c, v=value: PerfectDynamicsAgent(config, termination, v, c, sim, cache),
            config, sim, seeds, cache, StepProbe(config, cache), out, f"perfect_dynamics_{name}")
    if require(config, "environment.observation_mode") == "egocentric":
        max_steps = int(require(config, "evaluation.max_episode_steps"))
        episodes = []
        for seed in seeds:
            start_steps = _start_steps(sim, cache, seed)
            record = run_episode(sim, OptimisticMappingAgent(), seed, max_steps,
                                 step_metrics=StepProbe(config, cache), observation_fn=lambda s: s.symbolic_view())
            episodes.append(episode_summary(record, start_steps))
        out.mkdir(parents=True, exist_ok=True)
        (out / "reference_episodes.json").write_text(json.dumps(episodes, indent=2))
        summary["cells"]["reference/observation_constrained"] = {"all_horizons": aggregate(episodes)}
    path = out / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    return path
