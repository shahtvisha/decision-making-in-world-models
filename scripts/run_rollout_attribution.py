"""Multi-step rollout error attribution, one training seed (docs/rollout_attribution_spec.md). Evaluation only.

Frozen: the seed's encoder, `current_K4` dynamics, termination head and value head A; the planner's candidate
enumeration and objective. Nothing is trained or modified. The simulator supplies ground truth only.

Part A  per-step rollout semantics on held-out start states (all 3^8 candidate sequences)
Part B  candidate rankings under the six rollout variants, H = 1 / 2 / 4 / 8, at the Part A states and at the
        baseline agent's closed-loop decision states
Part C  matched episodes (baseline fails, perfect-dynamics reference succeeds): the first divergent decision

Usage: python -m scripts.run_rollout_attribution --experiment configs/experiments/value_labels_topdown.yaml \
           reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <rollout_attribution.output_root>/<run_name>/{results.json, decisions.npz, layout_partA.npz}.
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
from world_model.evaluation.closed_loop_eval import first_divergence
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.rollout_attribution import (
    BLOCKED, CLASS_NAMES, FROZEN, TURN, VALID_FWD, VARIANTS, corrected_rollout, decision_metrics, persistence,
    run_lengths, score_variant, step_semantics, true_rollout)
from world_model.evaluation.value_rootcause import all_eligible, expert_label_states, layout_tables
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.checkpoint import load_checkpoint
from world_model.utils.config import load_config, require, save_config

H_MAX = 8
CLASS_KEYS = (BLOCKED, VALID_FWD, TURN)


def part_a(states, tables, dynamics, candidates, forward, layout_index):
    """Per-step sums by (step, class) for the model and teacher-forced rollouts, persistence, and per-layout accuracy."""
    stats = {v: {k: np.zeros((H_MAX, 4)) for k in ("n", "pose_correct", "position_error", "orientation_error", "latent_error")}
             for v in ("model", "teacher_forced")}
    # model pose accuracy by (class, run length of consecutive same-class transitions ending at the step)
    run_stats = {"n": np.zeros((4, H_MAX)), "pose_correct": np.zeros((4, H_MAX))}
    wrong_all = {"model": [], "teacher_forced": []}
    cls_all = []
    per_layout = {}
    cand_np = candidates.numpy()
    for key, p in states:
        t = tables[key]
        lat = t.inputs["AE"]
        tr = true_rollout(t.graph, p, cand_np, forward)
        true_lat = lat[torch.as_tensor(tr["poses"])]
        cls_all.append(tr["cls"])
        for v in ("model", "teacher_forced"):
            z = corrected_rollout(dynamics, lat[p], candidates, true_lat, tr["cls"], v)
            sem = step_semantics(z, tr["poses"], lat, t.graph)
            err = (z - true_lat).norm(dim=-1).double().numpy()
            for c in (BLOCKED, VALID_FWD, TURN):
                m = tr["cls"] == c
                cnt = m.sum(0)
                s = stats[v]
                s["n"][:, c] += cnt
                s["pose_correct"][:, c] += (sem["pose_correct"] & m).sum(0)
                s["position_error"][:, c] += np.where(m, sem["position_error"], 0).sum(0)
                s["orientation_error"][:, c] += (sem["orientation_error"] & m).sum(0)
                s["latent_error"][:, c] += np.where(m, err, 0).sum(0)
            wrong_all[v].append(~sem["pose_correct"])
            if v == "model":
                runs = run_lengths(tr["cls"])
                for c in CLASS_KEYS:
                    m = tr["cls"] == c
                    np.add.at(run_stats["n"][c], runs[m] - 1, 1)
                    np.add.at(run_stats["pose_correct"][c], runs[m] - 1, sem["pose_correct"][m].astype(float))
                live = tr["cls"] != FROZEN
                acc = per_layout.setdefault(layout_index[key], [0.0, 0.0, 0.0, 0.0])
                acc[0] += float((sem["pose_correct"][:, 0] & live[:, 0]).sum()); acc[1] += float(live[:, 0].sum())
                acc[2] += float((sem["pose_correct"][:, -1] & live[:, -1]).sum()); acc[3] += float(live[:, -1].sum())
    cls_cat = np.concatenate(cls_all)
    out = {}
    for v, s in stats.items():
        n = np.maximum(s["n"], 1)
        tot = s["n"][:, :3].sum(1)
        out[v] = {"by_class": {CLASS_NAMES[c]: {"n": s["n"][:, c].tolist(),
                                                **{m: (s[m][:, c] / n[:, c]).tolist() for m in ("pose_correct", "position_error",
                                                                                                "orientation_error", "latent_error")}}
                               for c in CLASS_KEYS},
                  "combined": {"n": tot.tolist(), **{m: (s[m][:, :3].sum(1) / np.maximum(tot, 1)).tolist()
                                                     for m in ("pose_correct", "position_error", "orientation_error", "latent_error")}},
                  "persistence": persistence(np.concatenate(wrong_all[v]), cls_cat)}
    out["model_by_run_length"] = {CLASS_NAMES[c]: {"n": run_stats["n"][c].tolist(),
                                                   "pose_correct": (run_stats["pose_correct"][c] / np.maximum(run_stats["n"][c], 1)).tolist()}
                                  for c in CLASS_KEYS}
    out["per_layout_pose_accuracy"] = {str(k): {"step1": a[0] / max(a[1], 1), "step8": a[2] / max(a[3], 1)}
                                       for k, a in per_layout.items()}
    return out


def part_b(states, tables, dynamics, objective, head, horizon, action_ids, forward, logged_action=None):
    """Per-state decision metrics of every variant (vs fix_all = perfect dynamics), as flat arrays."""
    cand = enumerate_action_sequences(action_ids, horizon, 100_000)
    cand_np = cand.numpy()
    rows = {f"{v}/{m}": [] for v in VARIANTS for m in ("agrees_with_fix_all", "optimal", "regret", "pairwise_rank_agreement",
                                                         "sequence_top1_agrees", "action")}
    mismatch = 0
    for i, (key, p) in enumerate(states):
        t = tables[key]
        lat = t.inputs["AE"]
        tr = true_rollout(t.graph, p, cand_np, forward)
        true_lat = lat[torch.as_tensor(tr["poses"])]
        scored = {v: score_variant(objective, head, lat[p], corrected_rollout(dynamics, lat[p], cand, true_lat, tr["cls"], v),
                                   cand, action_ids) for v in VARIANTS}
        j_ref, fav_ref = scored["fix_all"]
        for v, (j, fav) in scored.items():
            m = decision_metrics(fav, fav_ref, j, j_ref, t.graph.q[p], t.graph.value[p])
            for k, val in m.items():
                rows[f"{v}/{k}"].append(val)
        if logged_action is not None and rows["model/action"][-1] != logged_action[i]:
            mismatch += 1
    return {k: np.asarray(v) for k, v in rows.items()}, mismatch


def summarize_b(rows: dict) -> dict:
    out = {v: {m: float(np.mean(rows[f"{v}/{m}"])) for m in ("agrees_with_fix_all", "optimal", "regret", "pairwise_rank_agreement",
                                                            "sequence_top1_agrees")} for v in VARIANTS}
    gap = rows["model/agrees_with_fix_all"] == 0
    out["decision_gap"] = {"states": int(len(gap)), "model_differs_from_fix_all": int(gap.sum()),
                           **{f"{v}_recovers": (float(rows[f"{v}/agrees_with_fix_all"][gap].mean()) if gap.any() else None)
                              for v in VARIANTS if v not in ("model", "fix_all")}}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--dynamics-checkpoint", type=Path, default=None,
                        help="swap in a retrained dynamics model (same architecture), e.g. docs/dynamics_k8_spec.md")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default <output_root>/<run_name>)")
    parser.add_argument("--heldout-only", action="store_true",
                        help="Parts A and B on held-out states only; skip the closed-loop decision states and Part C, "
                             "which are defined by the baseline agent's runs")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    ra, run = require(config, "rollout_attribution"), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    action_ids, forward = require(config, "environment.action_ids"), int(require(config, "dynamics_blocked.forward_action"))
    out = args.out or Path(ra["output_root"]) / run
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    if args.dynamics_checkpoint is not None:  # same architecture; only the weights differ
        trained["world_model"].dynamics.load_state_dict(load_checkpoint(args.dynamics_checkpoint)["model"])
    dynamics = trained["world_model"].dynamics.eval()
    head = load_head(config, trained, Path(require(config, "value_predicted.output_root")) / run / "A" / "value.pt")
    objective = task_objective(config, trained["termination"], head)

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    base_root = Path(require(config, "closed_loop_eval.output_root")) / run / "A"
    ref_root = Path(require(config, "dynamics_blocked.output_root")) / run / "closed_loop" / "ref_all" / "A"
    # closed-loop runs exist for H = 1 / 4 / 8 only; at other horizons only the held-out states are analysed
    available_h = [h for h in ra["horizons"] if (base_root / f"H{h}.npz").exists() and (ref_root / f"H{h}.npz").exists()]
    # the layout tables (and layout indices) are built the same way with --heldout-only, so Part A is identical
    ep_seeds = [int(x) for h in available_h for x in np.load(base_root / f"H{h}.npz")["env_seed"]]
    closed_h = [] if args.heldout_only else available_h
    tables, key_of = layout_tables(sim, cache, [s for st in expert.values() for s, _ in st] + ep_seeds,
                                   float(require(config, "value_rootcause.d_scale")))
    test_keys = sorted({key_of[e] for e, _ in expert["test"]})
    layout_index = {k: i for i, k in enumerate(sorted(tables))}

    # Part A: a fixed sample of held-out start states, identical for every seed (sample_seed is not the training seed)
    pool = all_eligible(tables, set(test_keys))
    rng = np.random.default_rng(int(ra["sample_seed"]))
    states_a = [pool[i] for i in sorted(rng.choice(len(pool), size=min(int(ra["num_states"]), len(pool)), replace=False))]
    cand8 = enumerate_action_sequences(action_ids, H_MAX, 100_000)
    results = {"seed": int(require(config, "reproducibility.seed")),
               "dynamics_checkpoint": str(args.dynamics_checkpoint) if args.dynamics_checkpoint else None, "partA_states": len(states_a),
               "partA_layouts": len({k for k, _ in states_a}), "partA": part_a(states_a, tables, dynamics, cand8, forward, layout_index),
               "partB": {}, "partC": {}}
    arrays = {}
    results["closed_loop_horizons"] = closed_h
    for h in ra["horizons"]:
        rows_a, _ = part_b(states_a, tables, dynamics, objective, head, h, action_ids, forward)
        results["partB"][str(h)] = {"heldout_states": summarize_b(rows_a)}
        if h not in closed_h:
            reason = "--heldout-only" if args.heldout_only else "no closed-loop runs at this horizon"
            print(f"H={h}: held-out states only ({reason})", flush=True)
            continue
        st = np.load(base_root / f"H{h}.npz")
        first = {}
        for i in range(len(st["action"])):
            first.setdefault((key_of[int(st["env_seed"][i])], int(st["pose_index"][i])), int(st["action"][i]))
        decision_states, logged = list(first), [first[s] for s in first]
        rows_d, mismatch = part_b(decision_states, tables, dynamics, objective, head, h, action_ids, forward, logged)
        results["partB"][str(h)].update({"decision_states": summarize_b(rows_d), "decision_states_n": len(decision_states),
                                         "logged_decision_mismatches": mismatch})
        for k, v in rows_d.items():
            arrays[f"H{h}/decision/{k}"] = v
        arrays[f"H{h}/decision/layout"] = np.array([layout_index[k] for k, _ in decision_states])
        # Part C: baseline fails, perfect-dynamics reference succeeds: the first divergent decision
        index = {s: i for i, s in enumerate(decision_states)}
        eb = json.loads((base_root / f"H{h}_episodes.json").read_text())
        er = json.loads((ref_root / f"H{h}_episodes.json").read_text())
        sr = np.load(ref_root / f"H{h}.npz")
        matched = {"episodes": 0, "fix_all_matches_reference_action": 0, **{f"{v}_matches_reference": 0 for v in VARIANTS},
                   "by_failure_type": {}}
        for a, b in zip(eb, er):
            if a["success"] or not b["success"]:
                continue
            ma, mb = st["episode"] == a["episode"], sr["episode"] == b["episode"]
            sa = {k: st[k][ma] for k in st.files}
            sb = {k: sr[k][mb] for k in sr.files}
            d = first_divergence(sa, sb)
            if d is None:
                continue
            state = (key_of[a["env_seed"]], d["pose_index"])
            i = index[state]
            matched["episodes"] += 1
            ftype = "wall_bump" if a["cycle_period"] == 1 else "turning" if a["cycle_period"] == 2 else "other"
            ft = matched["by_failure_type"].setdefault(ftype, {"episodes": 0, **{v: 0 for v in VARIANTS}})
            ft["episodes"] += 1
            for v in VARIANTS:
                hit = int(rows_d[f"{v}/action"][i] == d["action_b"])
                matched[f"{v}_matches_reference"] += hit
                ft[v] += hit
        results["partC"][str(h)] = matched
        print(f"H={h}: decision states {len(decision_states)} (mismatch {mismatch}), matched episodes {matched['episodes']}, "
              f"recover {results['partB'][str(h)]['decision_states']['decision_gap']}", flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "decisions.npz", **arrays)


if __name__ == "__main__":
    main()
