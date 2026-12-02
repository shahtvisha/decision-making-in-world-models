"""Horizon-dependent planning penalty at fixed held-out states, one seed and observation mode.

Spec: outputs/research_prep/observability_horizon/spec.md (Experiment D, approved 2026-12-01).
Frozen: the seed's encoder, `current_K4` dynamics, termination head and value head A. Nothing is trained.
For each horizon H and each held-out state: the planner's first action under learned, privileged perfect, and
teacher-forced latent rollouts, and its exact regret V* - Q*. Definitions: world_model/evaluation/horizon_penalty.py.

Usage:
    python -m scripts.run_horizon_penalty --experiment configs/experiments/value_predicted_egocentric.yaml \
        --out outputs/research_prep/observability_horizon/runs/egocentric_seed0 \
        reproducibility.seed=0 logging.run_name=egocentric_seed0
Writes <out>/{results.json, states.npz, config.yaml, metadata.json}; nothing is shared between runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.eval_value_ranking import load_head
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.horizon_penalty import ATOL, penalty, random_regret, regret_of
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.rollout_attribution import FROZEN, corrected_rollout, heldout_sample, score_variant, true_rollout
from world_model.evaluation.value_rootcause import expert_label_states, layout_tables
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.config import load_config, require, save_config
from world_model.utils.reproducibility import collect_run_metadata

VARIANTS = {"learned": "model", "perfect": "fix_all", "teacher": "teacher_forced"}


def setup(config) -> dict:
    """Frozen models, objective (value head A), simulator, held-out layout tables and the fixed state sample."""
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    action_ids = list(require(config, "environment.action_ids"))
    if action_ids != [0, 1, 2]:
        raise ValueError(f"Q* is indexed by environment action; expected action_ids [0, 1, 2], got {action_ids}")
    run = require(config, "logging.run_name")
    head = load_head(config, trained, Path(require(config, "value_predicted.output_root")) / run / "A" / "value.pt")
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], float(require(config, "task.discount")))
    test_states = expert_label_states(config, "test", sim, cache)
    tables, key_of = layout_tables(sim, cache, [s for s, _ in test_states], float(require(config, "value_rootcause.d_scale")))
    test_keys = sorted(set(key_of.values()))
    seed_of_key = {}
    for s, k in sorted(key_of.items()):
        seed_of_key.setdefault(k, s)
    ra = require(config, "rollout_attribution")
    states = heldout_sample(tables, test_keys, int(ra["num_states"]), int(ra["sample_seed"]))
    return {"trained": trained, "head": head, "objective": task_objective(config, trained["termination"], head),
            "dynamics": trained["world_model"].dynamics.eval(), "action_ids": action_ids,
            "forward": int(require(config, "dynamics_blocked.forward_action")), "sim": sim, "cache": cache,
            "tables": tables, "key_of": key_of, "seed_of_key": seed_of_key, "test_keys": test_keys, "states": states}


def state_ids(tables, states) -> np.ndarray:
    """Mode-independent identity of each state: hash of the layout content and the pose (x, y, dir)."""
    return np.array([f"{hashlib.sha1(k.encode()).hexdigest()[:16]}:{tables[k].graph.poses[p]}" for k, p in states])


def goal_visibility(sim, tables, states, seed_of_key) -> np.ndarray:
    """Goal inside the agent's unoccluded egocentric view at each state (privileged label, for the stratification).

    Computed with MiniGrid's egocentric visibility in both observation modes, so the strata are the same states.
    """
    out = []
    for key, p in states:
        sim.reset(seed_of_key[key])
        sim.place_agent(tables[key].graph.poses[p])
        out.append(sim.goal_visible())
    return np.asarray(out, dtype=bool)


def evaluate(states, tables, dynamics, objective, head, horizon, action_ids, forward) -> dict[str, np.ndarray]:
    cand = enumerate_action_sequences(action_ids, horizon, 100_000)
    cand_np = cand.numpy()
    rows = {f"{n}/{m}": [] for n in VARIANTS for m in ("action", "regret", "fav")}
    rows.update({"random_regret": [], "random_optimal_share": [], "v_star": [], "q_star": []})
    if horizon > 1:
        rows.update({"latent_error/learned": [], "latent_error/teacher": []})
    for key, p in states:
        t = tables[key]
        lat = t.inputs["AE"]
        q, v = t.graph.q[p], float(t.graph.value[p])
        if abs(v - float(q.max())) > ATOL:  # identity C3
            raise AssertionError(f"V* != max_a Q* at {key[:40]}..., pose {p}: {v} vs {q.max()}")
        tr = true_rollout(t.graph, p, cand_np, forward)
        true_lat = lat[torch.as_tensor(tr["poses"])]
        live = torch.as_tensor(tr["cls"] != FROZEN)
        for name, variant in VARIANTS.items():
            z = corrected_rollout(dynamics, lat[p], cand, true_lat, tr["cls"], variant)
            _, fav = score_variant(objective, head, lat[p], z, cand, action_ids)
            a = int(np.argmax(fav))
            rows[f"{name}/action"].append(a)
            rows[f"{name}/regret"].append(regret_of(q, v, a))
            rows[f"{name}/fav"].append(fav)
            if name == "perfect":  # identity C1: the privileged reference reproduces the true latents
                err = float((z - true_lat).abs().max())
                if err > 1e-4:
                    raise AssertionError(f"perfect rollout deviates from the true latents by {err}")
            if horizon > 1 and name in ("learned", "teacher"):
                e = (z - true_lat).norm(dim=-1)  # (N, H)
                per_step = (e * live).sum(0) / live.sum(0).clamp(min=1)
                rows[f"latent_error/{name}"].append(per_step.double().numpy())
        rows["random_regret"].append(random_regret(q, v))
        rows["random_optimal_share"].append(float(np.mean(q >= v - ATOL)))
        rows["v_star"].append(v)
        rows["q_star"].append(q)
    out = {k: np.asarray(v) for k, v in rows.items()}
    if horizon == 1 and not np.array_equal(out["learned/action"], out["teacher/action"]):  # identity C2
        raise AssertionError("at H = 1 teacher forcing must equal the learned rollout")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    start = time.time()
    config = load_config(args.experiment, args.overrides)
    s = setup(config)
    args.out.mkdir(parents=True, exist_ok=True)
    save_config(config, args.out / "config.yaml")
    tables, states = s["tables"], s["states"]
    layout_index = {k: i for i, k in enumerate(s["test_keys"])}
    arrays = {"state_id": state_ids(tables, states), "layout": np.array([layout_index[k] for k, _ in states]),
              "pose_index": np.array([p for _, p in states]),
              "steps_to_goal": np.array([tables[k].graph.steps_to_goal[p] for k, p in states]),
              "goal_visible": goal_visibility(s["sim"], tables, states, s["seed_of_key"])}
    results = {"seed": int(require(config, "reproducibility.seed")),
               "observation_mode": require(config, "environment.observation_mode"), "head": "A",
               "states": len(states), "layouts": len({k for k, _ in states}),
               "goal_visible_share": float(arrays["goal_visible"].mean()), "by_horizon": {}}
    for h in args.horizons:
        t0 = time.time()
        rows = evaluate(states, tables, s["dynamics"], s["objective"], s["head"], h, s["action_ids"], s["forward"])
        for k, v in rows.items():
            arrays[f"H{h}/{k}"] = v
        r = {f"mean_regret_{n}": float(rows[f"{n}/regret"].mean()) for n in VARIANTS}
        r.update({"mean_regret_random": float(rows["random_regret"].mean()),
                  "P": penalty(rows["learned/regret"], rows["perfect/regret"]),
                  "P_teacher": penalty(rows["teacher/regret"], rows["perfect/regret"]),
                  "share_learned_differs_from_perfect": float(np.mean(rows["learned/action"] != rows["perfect/action"])),
                  **{f"{n}_optimal_share": float(np.mean(rows[f"{n}/regret"] <= ATOL)) for n in VARIANTS},
                  "random_optimal_share": float(rows["random_optimal_share"].mean()), "seconds": time.time() - t0})
        for name, mask in (("goal_in_view", arrays["goal_visible"]), ("goal_not_in_view", ~arrays["goal_visible"])):
            r[f"P_{name}"] = penalty(rows["learned/regret"][mask], rows["perfect/regret"][mask]) if mask.any() else None
        results["by_horizon"][str(h)] = r
        print(f"H={h}: {json.dumps(r)}", flush=True)
    results["runtime_seconds"] = time.time() - start
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    (args.out / "metadata.json").write_text(json.dumps(collect_run_metadata(), indent=2, default=str))
    np.savez_compressed(args.out / "states.npz", **arrays)


if __name__ == "__main__":
    main()
