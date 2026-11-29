"""Value diagnostics on planner-visited states (docs/value_diagnostics_spec.md). Evaluation only.

Collects, for one trained model and seed:
  A  the expert-labelled validation states (value-head validation set);
  B  the real states visited by the deployable agent, with their successors;
  C  predicted latents along every candidate of every plan, aligned with the actual states
     reached by the same action sequence.
Privileged simulator state (poses, V*, steps-to-goal, true rollouts) is used only to build
labels. The value head only ever receives latents: encodings of rendered observations or
the dynamics model's predictions (`tests/integration/test_value_diagnostics.py` checks this).

Every candidate score below keeps the model's *predicted* rewards and survival, so only the
terminal value differs between them:
    J_model        = R_hat + gamma^H A_hat_H V_hat(z_hat_H)     (the planner's own score)
    J_realV        = R_hat + gamma^H A_hat_H V_hat(z_H)         (real latent of the reached state)
    J_vstar_actual = R_hat + gamma^H A_hat_H V*(s_H)            (oracle value of the reached state)
    J_vstar_belief = R_hat + gamma^H A_hat_H V*(pose nearest to z_hat_H)
    G_sim          = true rewards + gamma^H 1[alive] V*(s_H)    (oracle)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import MiniGridSim, PoseGraph, make_minigrid_sim
from world_model.evaluation.inspection import TracingMPCAgent
from world_model.evaluation.planning_experiment import (
    ExactValueFromLatent, LayoutCache, StepProbe, _check_matches, evaluation_seeds, task_objective)
from world_model.evaluation.rollout import run_episode
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, build_heads, dataset_dir, load_features, load_trained, model_dir
from world_model.utils.checkpoint import load_checkpoint
from world_model.training.train_heads import discounted_returns
from world_model.utils.config import require

SCORES = ("model", "realV", "vstar_actual", "vstar_belief", "g_sim")
CHAIN = (("realV", "input_shift"), ("vstar_actual", "value_real_state"), ("g_sim", "termination_reward"))
GAP_BINS = (0.0, 0.02, 0.04, 0.06, np.inf)  # |Delta G_sim| bins for sequence ranking
SUBSET_SIZE = 128  # candidates stored in full per step (fixed random subset; all if fewer)
MAX_PAIRS = 2000  # candidate pairs scored per step for pairwise ranking
ATOL = 1e-9  # oracle values are exact


def objective_parts(objective, z0: torch.Tensor, predicted: torch.Tensor, actions: torch.Tensor):
    """Split `TaskObjective` into J = reward_part + gamma^H * alive_end * V(terminal).

    Same arithmetic as `TaskObjective.__call__` (checked against the planner's scores at every step).
    Returns reward_part (N,), alive_end (N,), p_end (N, H).
    """
    num, horizon = actions.shape
    before = torch.cat([z0.expand(num, *z0.shape).unsqueeze(1), predicted[:, :-1]], dim=1)
    p_end = torch.sigmoid(objective.termination(before.flatten(0, 1), actions.flatten())).view(num, horizon)
    alive = torch.cumprod(torch.cat([torch.ones_like(p_end[:, :1]), 1.0 - p_end[:, :-1]], dim=1), dim=1)
    step_reward = p_end * objective.goal_reward - (1.0 - p_end) * objective.step_cost
    weights = objective.discount ** torch.arange(horizon, dtype=predicted.dtype)
    reward_part = (weights * alive * step_reward).sum(dim=1)
    return reward_part, alive[:, -1] * (1.0 - p_end[:, -1]), p_end


def support_distance(x: torch.Tensor, labelled: torch.Tensor, chunk: int = 2048) -> np.ndarray:
    """delta(x) = min_j ||x - labelled_j||_2 over labelled training latents: (N,)."""
    out = [torch.cdist(x[i : i + chunk].float(), labelled).min(dim=1).values for i in range(0, len(x), chunk)]
    return torch.cat(out).double().numpy() if out else np.zeros(0)


def pair_indices(num: int, rng: np.random.Generator) -> np.ndarray:
    """All pairs if there are at most MAX_PAIRS, else a fixed random sample: (P, 2)."""
    i, j = np.triu_indices(num, k=1)
    pairs = np.stack([i, j], axis=1)
    return pairs if len(pairs) <= MAX_PAIRS else pairs[rng.choice(len(pairs), MAX_PAIRS, replace=False)]


def ranking_counts(scores: np.ndarray, truth: np.ndarray, pairs: np.ndarray, bins=GAP_BINS) -> dict[str, np.ndarray]:
    """Pairwise order agreement of `scores` with `truth`, binned by |truth difference|.

    Exact ties in `truth` are excluded from the accuracy and counted separately. A tie in
    `scores` on a non-tied pair counts as incorrect (the planner cannot separate them).
    Returns correct (B,), total (B,), ties (scalar).
    """
    d_true = truth[pairs[:, 0]] - truth[pairs[:, 1]]
    d_score = scores[pairs[:, 0]] - scores[pairs[:, 1]]
    tied = np.abs(d_true) <= ATOL
    correct = (np.sign(d_score) == np.sign(d_true)) & ~tied
    which = np.digitize(np.abs(d_true), bins[1:-1])
    return {"correct": np.bincount(which[~tied], weights=correct[~tied], minlength=len(bins) - 1),
            "total": np.bincount(which[~tied], minlength=len(bins) - 1).astype(float),
            "ties": np.array(float(tied.sum()))}


def labelled_states(trajectories) -> list[tuple[Any, int, int]]:
    """(trajectory, first labelled index, end index) for segments with exact V* labels (as in StateValues)."""
    return [(t, t.value_label_start, t.num_steps) for t in trajectories
            if t.terminated and 0 <= t.value_label_start < t.num_steps]


# ---- distribution A: expert-labelled validation states ---------------------------------
def expert_validation_states(config, trained, sim: MiniGridSim, cache: LayoutCache, labelled: torch.Tensor,
                             discount: float) -> dict[str, np.ndarray]:
    """Value head on its own validation states, plus successor ranking on the same states."""
    value = trained["value"]
    raw = load_trajectories(dataset_dir(config) / "val.npz")[0]
    features = {t.episode_id: t for t in load_features(config, "val")}
    rows: dict[str, list] = {k: [] for k in ("z", "v_star", "label", "steps", "succ_vstar", "succ_steps",
                                             "succ_terminal", "succ_vhat", "env_seed")}
    max_encode_diff = 0.0
    for t, start, end in labelled_states(raw):
        feat = features[t.episode_id]
        with torch.no_grad():  # encoder consistency: stored features == re-encoding of the raw frames
            again = trained["encoder"](torch.from_numpy(t.observations[start:end]))
        max_encode_diff = max(max_encode_diff, float((again - torch.from_numpy(feat.observations[start:end])).abs().max()))
        sim.reset(t.env_seed)
        graph, latents = cache.get(sim)
        returns = discounted_returns(t.rewards, discount)
        for k in range(t.num_steps):
            if k >= start:
                p = graph.index[sim.pose()]
                nxt = graph.next_pose[p]
                rows["z"].append(feat.observations[k])
                rows["v_star"].append(graph.value[p])
                rows["label"].append(returns[k])
                rows["steps"].append(graph.steps_to_goal[p])
                rows["succ_vstar"].append(graph.value[nxt])
                rows["succ_steps"].append(graph.steps_to_goal[nxt])
                rows["succ_terminal"].append(graph.is_terminal_pose[nxt])
                with torch.no_grad():
                    rows["succ_vhat"].append(value(latents[torch.as_tensor(nxt)]).double().numpy())
                rows["env_seed"].append(t.env_seed)
            sim.step(int(t.actions[k]))
    out = {k: np.asarray(v) for k, v in rows.items()}
    if max_encode_diff > 1e-4:
        raise AssertionError(f"stored features differ from re-encoded frames by {max_encode_diff:.2e}")
    if np.abs(out["label"] - out["v_star"]).max() > 1e-9:
        raise AssertionError("value labels are not V*; the audit assumption does not hold for this run")
    z = torch.as_tensor(out["z"], dtype=torch.float32)
    with torch.no_grad():
        out["v_hat"] = value(z).double().numpy()
    out["support"] = support_distance(z, labelled)
    out["encode_max_abs_diff"] = np.array(max_encode_diff)
    return out


# ---- distributions B and C: the deployable agent's episodes ----------------------------
class DiagnosticProbe:
    """Per-step callback for `run_episode` with a `TracingMPCAgent`. Logged metrics come from the
    unchanged `StepProbe`, so the re-run can be validated against the experiment logs."""

    def __init__(self, config, cache: LayoutCache, labelled: torch.Tensor, value, candidates: torch.Tensor) -> None:
        self.cache, self.labelled, self.value = cache, labelled, value
        self.probe = StepProbe(config, cache, rich=True)
        rng = np.random.default_rng(0)
        num = candidates.shape[0]
        self.subset = np.arange(num) if num <= SUBSET_SIZE else np.sort(rng.choice(num, SUBSET_SIZE, replace=False))
        self.pairs = pair_indices(len(self.subset), rng)
        self.rows: list[dict[str, Any]] = []
        self.env_seed = -1

    def __call__(self, sim: MiniGridSim, agent: TracingMPCAgent, action: int) -> dict[str, float]:
        metrics = self.probe(sim, agent, action)
        graph, latents = self.cache.get(sim)
        p = graph.index[sim.pose()]
        z_t = agent._latents[-1]
        cand = agent.last_plan.candidates
        horizon = cand.shape[1]
        objective = agent.objective
        with torch.no_grad():
            predicted = agent.planning_predict(None, cand)  # (N, H, D)
            reward_hat, alive_hat, _ = objective_parts(objective, z_t, predicted, cand)
            poses, rewards, valid, alive = graph.rollout(p, cand.numpy())
            true = latents[torch.as_tensor(poses)]  # (N, H, D) encodings of the actual observations
            v_pred_H, v_real_H = self.value(predicted[:, -1]).double(), self.value(true[:, -1]).double()
            v_belief = ExactValueFromLatent(latents, graph.value)(predicted[:, -1]).double()
            v_hat_t = float(self.value(z_t.unsqueeze(0))[0])
            succ = graph.next_pose[p]
            succ_vhat = self.value(latents[torch.as_tensor(succ)]).double().numpy()
        gamma_h = objective.discount ** horizon
        reward_hat, alive_hat = reward_hat.double().numpy(), alive_hat.double().numpy()
        v_star_H = graph.value[poses[:, -1]]  # 0 at terminal poses
        weight = gamma_h * alive_hat
        scores = {"model": agent.last_plan.scores.double().numpy(),
                  "realV": reward_hat + weight * v_real_H.numpy(),
                  "vstar_actual": reward_hat + weight * v_star_H,
                  "vstar_belief": reward_hat + weight * v_belief.numpy(),
                  "g_sim": graph.sequence_values(p, cand.numpy())}
        recomputed = reward_hat + weight * v_pred_H.numpy()
        q, v = graph.q[p], graph.value[p]
        row: dict[str, Any] = {
            "env_seed": self.env_seed, "t": sim.step_count(), "pose_index": p, "action": action,
            "steps_to_goal": graph.steps_to_goal[p], "v_star": v, "v_hat": v_hat_t,
            "logged_regret": metrics["regret"], "logged_top_agreement": metrics["top_agreement"],
            "logged_exploitation_gap": metrics["exploitation_gap"],
            "encode_diff": float((latents[p] - z_t).abs().max()),
            "score_recompute_rel": float(np.max(np.abs(recomputed - scores["model"]) / np.maximum(
                np.abs(scores["model"]), 1e-6))),
            "support": float(support_distance(z_t.unsqueeze(0), self.labelled)[0]),
            "succ_vstar": graph.value[succ], "succ_steps": graph.steps_to_goal[succ],
            "succ_terminal": graph.is_terminal_pose[succ], "succ_vhat": succ_vhat,
        }
        # Selection counterfactuals over all candidates.
        model_index = agent.last_plan.best_index
        for name, s in scores.items():
            i = int(np.argmax(s))
            a = int(cand[i, 0])
            row[f"sel_{name}_optimal"] = float(q[a] >= v - ATOL)
            row[f"sel_{name}_regret"] = float(v - q[a])
            row[f"sel_{name}_same"] = float(i == model_index)
            row[f"sel_{name}_seq_top1"] = float(scores["g_sim"][i] >= scores["g_sim"].max() - ATOL)
        if row["sel_g_sim_optimal"] != 1.0:
            raise AssertionError("G_sim argmax is not Q*-optimal; oracle or candidate set is wrong")
        row["attribution"] = "optimal" if q[action] >= v - ATOL else next(
            label for name, label in CHAIN if row[f"sel_{name}_optimal"] == 1.0)
        # Decomposition at k = H over all candidates whose reached state is non-terminal.
        live = ~graph.is_terminal_pose[poses[:, -1]]
        shift, real_err = v_pred_H.numpy() - v_real_H.numpy(), v_real_H.numpy() - v_star_H
        true_reward = (rewards * objective.discount ** np.arange(horizon)).sum(axis=1)
        row.update({
            "n_live": int(live.sum()),
            "shift_mean": _mean(shift[live]), "shift_abs": _mean(np.abs(shift[live])),
            "realerr_mean": _mean(real_err[live]), "realerr_abs": _mean(np.abs(real_err[live])),
            "total_mean": _mean((shift + real_err)[live]), "total_abs": _mean(np.abs(shift + real_err)[live]),
            "J_shift_mean": float(np.mean(scores["model"] - scores["realV"])),
            "J_value_mean": float(np.mean(scores["realV"] - scores["vstar_actual"])),
            "J_term_mean": float(np.mean(scores["vstar_actual"] - scores["g_sim"])),
            "J_shift_abs": float(np.mean(np.abs(scores["model"] - scores["realV"]))),
            "J_value_abs": float(np.mean(np.abs(scores["realV"] - scores["vstar_actual"]))),
            "J_term_abs": float(np.mean(np.abs(scores["vstar_actual"] - scores["g_sim"]))),
            "alive_brier": float(np.mean((alive_hat - alive) ** 2)),
            "alive_hat_mean": float(alive_hat.mean()), "alive_true_mean": float(alive.mean()),
            "reward_abs_err": float(np.mean(np.abs(reward_hat - true_reward))),
            "reward_mean_err": float(np.mean(reward_hat - true_reward)),
        })
        # Pairwise sequence ranking (fixed subset and pairs), per score, binned by |Delta G_sim|.
        sub = self.subset
        for name in SCORES[:-1]:
            counts = ranking_counts(scores[name][sub], scores["g_sim"][sub], self.pairs)
            row[f"rank_{name}_correct"], row[f"rank_{name}_total"] = counts["correct"], counts["total"]
        row["rank_ties"] = float(ranking_counts(scores["g_sim"][sub], scores["g_sim"][sub], self.pairs)["ties"])
        # Per-candidate detail on the subset plus the selected and oracle-best candidates.
        keep = np.unique(np.concatenate([sub, [model_index, int(np.argmax(scores["g_sim"]))]]))
        with torch.no_grad():
            v_pred_k = self.value(predicted[keep].flatten(0, 1)).double().view(len(keep), horizon).numpy()
            v_real_k = self.value(true[keep].flatten(0, 1)).double().view(len(keep), horizon).numpy()
        row.update({
            "cand_index": keep, "cand_vpred": v_pred_k, "cand_vreal": v_real_k,
            "cand_vstar": graph.value[poses[keep]], "cand_steps": graph.steps_to_goal[poses[keep]],
            "cand_mask": valid[keep] & ~graph.is_terminal_pose[poses[keep]],
            "cand_latent_mse": (predicted[keep] - true[keep]).double().pow(2).mean(dim=2).numpy(),
            "cand_support_H": support_distance(predicted[keep][:, -1], self.labelled),
            "cand_alive_hat": alive_hat[keep], "cand_alive": alive[keep].astype(float),
            **{f"cand_score_{n}": scores[n][keep] for n in SCORES},
            "selected_is": (keep == model_index).astype(bool),
        })
        self.rows.append(row)
        return metrics


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def stack_rows(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Scalars and fixed-shape fields stacked over steps; per-candidate fields concatenated with a step index."""
    out: dict[str, np.ndarray] = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        if key.startswith("cand_") or key == "selected_is":
            out[key] = np.concatenate(values)
        else:
            out[key] = np.asarray(values)
    out["cand_step"] = np.concatenate([np.full(len(r["cand_index"]), i) for i, r in enumerate(rows)])
    return out


def logged_steps(directory: Path, horizon: int) -> dict[int, list[dict[str, Any]]]:
    steps: dict[int, list[dict[str, Any]]] = {}
    path = directory / "planning" / "learned_dynamics_learned_value" / f"H{horizon}_steps.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        steps.setdefault(int(row["env_seed"]), []).append(row)
    return steps


def validate_against_logs(data: dict[str, np.ndarray], logged: dict[int, list[dict[str, Any]]] | None) -> dict[str, Any]:
    """The re-run must reproduce the logged per-step metrics exactly (up to float tolerance).
    `logged=None` (a substituted value head, for which no log exists) skips only the log comparison."""
    checks: dict[str, Any] = {}
    if logged is None:
        checks["logs"] = "not applicable (substituted value head)"
    else:
        expected = [row for seed in dict.fromkeys(data["env_seed"].tolist()) for row in logged[int(seed)]]
        checks["num_steps"] = len(expected) == len(data["env_seed"])
    if checks.get("num_steps"):
        for key in ("regret", "top_agreement", "exploitation_gap"):
            checks[key] = bool(np.allclose(data[f"logged_{key}"], [r[key] for r in expected], atol=1e-6))
    checks["encoder_consistency"] = bool(data["encode_diff"].max() <= 1e-4)
    checks["score_recompute"] = bool(data["score_recompute_rel"].max() <= 1e-4)
    checks["all_passed"] = all(v for v in checks.values() if isinstance(v, bool))
    return checks


def run_value_diagnostics(config: dict[str, Any], horizons: list[int], out: Path,
                          value_checkpoint: Path | None = None) -> dict[str, Any]:
    """Collect A, B and C for one trained model. Raises if any horizon fails validation against the logs.

    `value_checkpoint` swaps in a retrained value head (same architecture). The core-suite logs were
    produced with the original head, so the log comparison is then not applicable and is skipped; the
    encoder-consistency and score-recompute checks still run.
    """
    trained = load_trained(config)
    if value_checkpoint is not None:
        _, value = build_heads(config, trained["encoder"].feature_shape[0], len(require(config, "environment.action_ids")))
        value.load_state_dict(load_checkpoint(value_checkpoint)["model"])
        trained["value"] = value.eval()
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    discount = float(require(config, "task.discount"))
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    train_features = load_features(config, "train")
    labelled = torch.as_tensor(np.concatenate([t.observations[s:e] for t, s, e in labelled_states(train_features)]),
                               dtype=torch.float32)
    out.mkdir(parents=True, exist_ok=True)
    expert = expert_validation_states(config, trained, sim, cache, labelled, discount)
    np.savez_compressed(out / "expert_validation.npz", **expert)
    report: dict[str, Any] = {"num_labelled_train": len(labelled),
                              "num_train_transitions": sum(t.num_steps for t in train_features),
                              "support_threshold_q95_A": float(np.quantile(expert["support"], 0.95)),
                              "value_checkpoint": None if value_checkpoint is None else str(value_checkpoint),
                              "horizons": {}}
    objective = task_objective(config, trained["termination"], trained["value"])
    max_steps = int(require(config, "evaluation.max_episode_steps"))
    logged_dir = model_dir(config)
    for horizon in horizons:
        candidates = enumerate_action_sequences(require(config, "environment.action_ids"), horizon,
                                                int(require(config, "planning.max_candidates")))
        agent = TracingMPCAgent(trained["world_model"], objective, candidates)
        probe = DiagnosticProbe(config, cache, labelled, trained["value"], candidates)
        episodes = []
        for seed in evaluation_seeds(config, sim):
            probe.env_seed = seed
            record = run_episode(sim, agent, seed, max_steps, step_metrics=probe)
            episodes.append({"env_seed": seed, "success": bool(record.success), "length": record.length,
                             "return": record.episode_return})
        data = stack_rows(probe.rows)
        checks = validate_against_logs(data, None if value_checkpoint is not None else logged_steps(logged_dir, horizon))
        np.savez_compressed(out / f"H{horizon}.npz", **data)
        (out / f"H{horizon}_episodes.json").write_text(json.dumps(episodes, indent=2))
        report["horizons"][str(horizon)] = {"checks": checks, "num_steps": len(data["env_seed"])}
        if not checks["all_passed"]:
            (out / "collection.json").write_text(json.dumps(report, indent=2))
            raise AssertionError(f"H={horizon} diagnostics do not reproduce the logs: {checks}")
    (out / "collection.json").write_text(json.dumps(report, indent=2))
    return report
