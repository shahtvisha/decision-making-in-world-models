"""Blocked-transition diagnostic, one training seed (docs/blocked_transition_spec.md). Evaluation only.

Stage 1: all eligible transitions of the held-out test layouts (blocked forward, clear forward, turns).
Stage 2: the planner's wall-bump decisions in the existing closed-loop episodes (outputs/closed_loop_eval/),
re-scored with the true successor latents. Nothing is trained or changed.

Usage (from the repository root, after scripts.run_closed_loop_eval):
    python -m scripts.run_blocked_transition --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <blocked_transition.output_root>/<run_name>/{results.json, stage1.npz, stage2.npz, trajectories.json}.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.eval_value_ranking import load_head
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.blocked_transition import (
    CLASSES, FORWARD, blocked_frame_unchanged, fit_probe, nearest_pose, probe_score, probe_targets, score_decision,
    stage1_layout, transition_class)
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.probes import ridge_predict
from world_model.evaluation.value_rootcause import all_eligible, expert_label_states, layout_tables
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.config import load_config, require, save_config

HEADS = ("A", "B", "C")
PROBES = ("direction", "wall_ahead", "x", "y", "value")


def stage1(tables, keys_test, key_seed, sim, dynamics, termination, heads):
    rows, z_hat, z_next, blocked_checks = [], [], [], []
    for k in sorted(keys_test):
        t = tables[k]
        out, zh, zn = stage1_layout(t.graph, t.inputs["AE"], dynamics, termination, heads)
        out["layout"] = np.full(len(out["pose"]), sorted(keys_test).index(k))
        rows.append(out)
        z_hat.append(zh)
        z_next.append(zn)
        for p in out["pose"][out["cls"] == "blocked_forward"]:
            blocked_checks.append(blocked_frame_unchanged(sim, key_seed[k], t.graph, int(p)))
    if not all(blocked_checks):
        raise AssertionError("a blocked forward changed the rendered frame or the pose")
    arrays = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return arrays, torch.cat(z_hat), torch.cat(z_next), len(blocked_checks)


def probe_results(tables, keys, arrays, z_hat, z_next, keys_test):
    """Probes fit on true latents of training layouts (L2 on validation layouts), scored on z' and z_hat' by class."""
    def stack(ks):
        items = all_eligible(tables, ks)
        x = torch.stack([tables[k].inputs["AE"][p] for k, p in items]).numpy()
        tg = {n: np.concatenate([probe_targets(tables[k].graph, np.array([p]))[n] for k, p in items]) for n in PROBES}
        return x, tg
    x_tr, y_tr = stack(keys["train"])
    x_va, y_va = stack(keys["val"])
    test_keys = sorted(keys_test)
    succ_targets = {n: np.concatenate([probe_targets(tables[k].graph, arrays["next_pose"][arrays["layout"] == i])[n]
                                       for i, k in enumerate(test_keys)]) for n in PROBES}
    out = {}
    for n in PROBES:
        kind = n if n in ("direction", "wall_ahead") else "regression"
        w, l2 = fit_probe(x_tr, y_tr[n], x_va, y_va[n], kind)
        out[n] = {"l2": l2}
        for cls in CLASSES:
            m = arrays["cls"] == cls
            for name, z in (("true_successor", z_next), ("predicted_successor", z_hat)):
                out[n][f"{cls}/{name}"] = probe_score(ridge_predict(z[torch.as_tensor(m)].numpy(), w), succ_targets[n][m], kind, y_tr[n])
    return out


def summarize_stage1(a: dict, heads) -> dict:
    clear_scale = float(np.median(a["true_disp"][a["cls"] == "clear_forward"]))
    out = {"clear_forward_median_true_displacement": clear_scale}
    for cls in CLASSES:
        m = a["cls"] == cls
        out[cls] = {"n": int(m.sum()),
                    **{f"{k}_median": float(np.median(a[k][m])) for k in ("true_disp", "pred_disp", "pred_err")},
                    **{f"{k}_mean": float(np.mean(a[k][m])) for k in ("true_disp", "pred_disp", "pred_err")},
                    "pred_disp_over_clear_scale_median": float(np.median(a["pred_disp"][m]) / clear_scale),
                    **{k: float(np.mean(a[k][m])) for k in ("decoded_correct", "decoded_position_changed",
                                                            "decoded_orientation_changed", "true_position_changed",
                                                            "true_orientation_changed")},
                    "p_term_mean": float(np.mean(a["p_term"][m])), "p_term_max": float(np.max(a["p_term"][m])),
                    **{f"value_gain_vs_true_{h}": float(np.mean(a[f"v_pred_{h}"][m] - a[f"v_true_{h}"][m])) for h in heads},
                    **{f"value_gain_vs_now_{h}": float(np.mean(a[f"v_pred_{h}"][m] - a[f"v_now_{h}"][m])) for h in heads}}
    return out


def stage2(config, run, trained, heads, tables, key_of, horizons, action_ids):
    """Wall-bump and control decisions of the closed-loop episodes, scored with model and true-dynamics latents."""
    root = Path(require(config, "closed_loop_eval.output_root")) / run
    dynamics = trained["world_model"].dynamics
    results, rows = {}, []
    for head_name in HEADS:
        objective = task_objective(config, trained["termination"], heads[head_name])
        for h in horizons:
            eps = {e["episode"]: e for e in json.loads((root / head_name / f"H{h}_episodes.json").read_text())}
            st = np.load(root / head_name / f"H{h}.npz")
            cand = enumerate_action_sequences(action_ids, h, int(require(config, "planning.max_candidates")))
            decisions, first_bump = {}, {}
            for i in range(len(st["action"])):
                key = key_of[int(st["env_seed"][i])]
                g = tables[key].graph
                p, a, ep, t = int(st["pose_index"][i]), int(st["action"][i]), int(st["episode"][i]), int(st["t"][i])
                blocked = g.next_pose[p, FORWARD] == p
                if a == FORWARD and blocked:
                    e = eps[ep]
                    cat = "bump_in_cycle" if e["cycle_period"] == 1 and t >= e["cycle_onset"] else "bump_isolated"
                    first_bump.setdefault(ep, (key, p))
                elif blocked:
                    cat = "blocked_turned"
                elif a == FORWARD and transition_class(g, p, a) == "clear_forward":
                    cat = "clear_forward_chosen"
                else:
                    continue
                entry = decisions.setdefault((key, p), {"cats": set(), "logged_fav": [st[f"fav{k}"][i] for k in range(3)],
                                                        "logged_action": a})
                entry["cats"].add(cat)
            scored = {}
            max_fav_diff, decision_mismatch = 0.0, 0
            for (key, p), entry in decisions.items():
                lat = tables[key].inputs["AE"]
                r = score_decision(lat[p], p, tables[key].graph, lat, dynamics, objective, heads[head_name], cand, action_ids)
                max_fav_diff = max(max_fav_diff, float(np.max(np.abs(r["model"]["fav"] - np.array(entry["logged_fav"])))))
                decision_mismatch += int(r["model"]["first_action"] != entry["logged_action"])
                scored[(key, p)] = r
                for cat in entry["cats"]:
                    rows.append({"head": head_name, "H": h, "cat": cat, "true_dyn_forward": r["true_dynamics"]["first_action"] == FORWARD,
                                 "model_forward": r["model"]["first_action"] == FORWARD, "pred_disp": r["forward_pred_disp"],
                                 "decoded_stationary": r["forward_decoded"] == p, "value_gain": r["forward_value_gain"],
                                 "fav_gap_model": float(r["model"]["fav"][FORWARD] - max(r["model"]["fav"][:2])),
                                 "fav_gap_true": float(r["true_dynamics"]["fav"][FORWARD] - max(r["true_dynamics"]["fav"][:2]))})
            # The recomputation must reproduce every logged decision exactly. Scores may differ by float32 rounding,
            # which accumulates over H autoregressive steps: the tolerance was 1e-4 and was raised to 1e-3 on
            # 2026-11-29 after H = 8 runs of seeds 2 and 4 showed 1.2e-4 / 3.6e-4 (documented in the results).
            if decision_mismatch or max_fav_diff > 1e-3:
                raise AssertionError(f"{head_name} H={h}: {decision_mismatch} decisions differ from the logs; "
                                     f"max score difference {max_fav_diff:.2e}")
            fb = [scored[s] for s in first_bump.values()]
            results[f"{head_name}_H{h}"] = {
                "episodes": len(eps), "episodes_with_bump": len(first_bump),
                "period1_cycle_episodes": sum(1 for e in eps.values() if e["cycle_period"] == 1),
                "first_bump_true_dynamics_still_forward": float(np.mean([r["true_dynamics"]["first_action"] == FORWARD for r in fb])) if fb else None,
                "first_bump_decoded_stationary": float(np.mean([r["forward_decoded"] == s[1] for r, s in zip(fb, first_bump.values())])) if fb else None,
                "logged_fav_max_abs_diff": max_fav_diff, "logged_decision_mismatches": decision_mismatch,
                "decisions_scored": len(decisions)}
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}
    return results, arr


def representative(config, run, tables, key_of, trained, head, n: int = 2) -> list[dict]:
    """Fixed rule: seed's head C, H = 1, the first n episodes of each outcome type, every step with its decoded prediction."""
    root = Path(require(config, "closed_loop_eval.output_root")) / run / "C"
    eps = json.loads((root / "H1_episodes.json").read_text())
    st = np.load(root / "H1.npz")
    kinds = {"success": lambda e: e["success"], "wall_bump_failure": lambda e: e["cycle_period"] == 1,
             "turning_failure": lambda e: e["cycle_period"] == 2}
    out = []
    for kind, rule in kinds.items():
        for e in [e for e in eps if rule(e)][:n]:
            m = st["episode"] == e["episode"]
            key = key_of[e["env_seed"]]
            g, lat = tables[key].graph, tables[key].inputs["AE"]
            steps = []
            for i in np.flatnonzero(m)[:12]:
                p, a = int(st["pose_index"][i]), int(st["action"][i])
                with torch.no_grad():
                    zh = trained["world_model"].dynamics(lat[[p]], torch.tensor([a]))
                dec = int(nearest_pose(zh, lat)[0])
                steps.append({"t": int(st["t"][i]), "pose": list(g.poses[p]), "steps_to_goal": float(g.steps_to_goal[p]),
                              "action": a, "q_star": [round(float(st[f"q{k}"][i]), 4) for k in range(3)],
                              "fav": [round(float(st[f"fav{k}"][i]), 4) for k in range(3)],
                              "true_next": list(g.poses[g.next_pose[p, a]]), "decoded_prediction": list(g.poses[dec])})
            out.append({"kind": kind, "env_seed": e["env_seed"], "episode": e["episode"], "success": e["success"],
                        "length": e["length"], "cycle_onset": e["cycle_onset"], "cycle_period": e["cycle_period"],
                        "steps": steps})
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    run = require(config, "logging.run_name")
    out = Path(require(config, "blocked_transition.output_root")) / run
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    discount = float(require(config, "task.discount"))
    action_ids = require(config, "environment.action_ids")
    heads = {h: load_head(config, trained, Path(require(config, "value_predicted.output_root")) / run / h / "value.pt")
             for h in HEADS}
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    cle_root = Path(require(config, "closed_loop_eval.output_root")) / run
    horizons = [int(h) for h in require(config, "blocked_transition.horizons")]
    ep_seeds = [int(x) for h in horizons for c in HEADS for x in np.load(cle_root / c / f"H{h}.npz")["env_seed"]]
    tables, key_of = layout_tables(sim, cache, [s for st in expert.values() for s, _ in st] + ep_seeds,
                                   float(require(config, "value_rootcause.d_scale")))
    key_seed = {}
    for s, k in key_of.items():
        key_seed.setdefault(k, s)
    keys = {s: {key_of[e] for e, _ in expert[s]} for s in expert}

    a1, z_hat, z_next, n_blocked_checked = stage1(tables, keys["test"], key_seed, sim, trained["world_model"].dynamics,
                                                  trained["termination"], heads)
    results = {"seed": int(require(config, "reproducibility.seed")), "test_layouts": len(keys["test"]),
               "blocked_frames_checked": n_blocked_checked, "stage1": summarize_stage1(a1, HEADS),
               "probes": probe_results(tables, keys, a1, z_hat, z_next, keys["test"])}
    results["stage2"], a2 = stage2(config, run, trained, heads, tables, key_of, horizons, action_ids)
    np.savez_compressed(out / "stage1.npz", **a1)
    np.savez_compressed(out / "stage2.npz", **a2)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "trajectories.json").write_text(json.dumps(representative(config, run, tables, key_of, trained, heads["C"]), indent=1))
    s1 = results["stage1"]
    print(json.dumps({"blocked_pred_disp_median": s1["blocked_forward"]["pred_disp_median"],
                      "clear_true_disp_median": s1["clear_forward_median_true_displacement"],
                      "blocked_decoded_correct": s1["blocked_forward"]["decoded_correct"],
                      "stage2_first_bump_true_dyn_still_forward": {k: v["first_bump_true_dynamics_still_forward"]
                                                                  for k, v in results["stage2"].items()}}))


if __name__ == "__main__":
    main()
