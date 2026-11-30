"""Fixed-state depth diagnostics of the value heads A / B / C / D / D-true, one seed (docs/value_multistep_spec.md §4, §6).

On the same 1,000 held-out start states as the rollout attribution, for every depth H in `value_multistep.depths`, all
3^H action sequences are rolled out exactly as the planner does (frozen current_K4 dynamics; "model") and, as a
reference, replaced by the true end-state latents ("true"). Per head and input kind:
    value estimation   RMSE, bias, calibration slope, within-state spread ratio (alive sequences, end state s_H)
    action ranking     sibling ranking (|delta steps| = 1 and overall), exploratory splits and distance bins
    decisions          first-action Q*-optimality and regret of J = R_hat + gamma^H A_hat V_hat (the deployed objective)
Validation: head A on model rollouts must reproduce the rollout attribution's held-out optimality and regret exactly.
Evaluation only; privileged state is used for targets and metrics, never as a head input.

Usage (from the repository root):
    python -m scripts.eval_value_multistep --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_multistep.output_root>/<run_name>/{fixed_states.json, fixed_states.npz}.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.eval_value_ranking import load_head
from scripts.run_value_multistep import state_sha256
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.rollout_attribution import BLOCKED, heldout_sample, true_rollout
from world_model.evaluation.value_diagnostics import objective_parts
from world_model.evaluation.value_multistep import ATOL, Accumulator, sibling_pairs
from world_model.evaluation.value_rootcause import expert_label_states, layout_tables
from world_model.models.dynamics import rollout
from world_model.planning.mpc import enumerate_action_sequences, first_action_values
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.config import load_config, require

KINDS = ("model", "true")
PAIR_CLASSES = ("d1", "all", "blocked", "orientation_only", "position")


def distance_bin(steps: float, edges) -> str:
    lo, hi = edges
    return f"<={lo}" if steps <= lo else (f"{lo + 1}-{hi}" if steps <= hi else f">={hi + 1}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--heads", default=None, help="comma-separated heads (default value_multistep.heads)")
    parser.add_argument("--out", type=Path, default=None, help="output dir (default <value_multistep.output_root>/<run>)")
    parser.add_argument("--no-attribution-check", action="store_true",
                        help="skip the cross-check of head A against the rollout attribution (none exists for egocentric)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    vm, ra = require(config, "value_multistep"), require(config, "rollout_attribution")
    run = require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    action_ids = require(config, "environment.action_ids")
    forward = int(require(config, "dynamics_blocked.forward_action"))
    head_names = args.heads.split(",") if args.heads else list(vm["heads"])
    multistep_root = Path(vm["output_root"]) / run
    out = args.out or multistep_root
    out.mkdir(parents=True, exist_ok=True)
    dynamics = trained["world_model"].dynamics.eval()
    if {"D", "D_true"} & set(head_names):  # D / D-true examples were built with these exact dynamics
        train_checks = json.loads((multistep_root / "results.json").read_text())["checks"]
        if state_sha256(dynamics) != train_checks["dynamics_state_sha256"]:
            raise AssertionError("dynamics differ from those the D / D-true examples were built with")
    roots = {h: Path(require(config, "value_predicted.output_root")) / run for h in ("A", "B", "C")}
    roots.update({h: multistep_root for h in ("D", "D_true")})
    heads = {h: load_head(config, trained, roots[h] / h / "value.pt") for h in head_names}
    objective = task_objective(config, trained["termination"], heads["A"])  # reward / termination parts only

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert_test = expert_label_states(config, "test", sim, cache)
    tables, key_of = layout_tables(sim, cache, [s for s, _ in expert_test], float(require(config, "value_rootcause.d_scale")))
    test_keys = sorted({key_of[e] for e, _ in expert_test})
    states = heldout_sample(tables, test_keys, int(ra["num_states"]), int(ra["sample_seed"]))
    edges = tuple(int(x) for x in vm["distance_bins"])
    bins = [distance_bin(x, edges) for x in (edges[0], edges[0] + 1, edges[1] + 1)]

    acc = {(h, n, k): Accumulator() for h in vm["depths"] for n in heads for k in KINDS}
    rank = {(h, n, k, c): [0, 0] for h in vm["depths"] for n in heads for k in KINDS for c in PAIR_CLASSES + tuple(bins)}
    ties = {h: 0 for h in vm["depths"]}
    dec = {f"H{h}/{n}/{k}/{m}": np.zeros(len(states)) for h in vm["depths"] for n in heads for k in KINDS
           for m in ("optimal", "regret")}
    start_steps = np.zeros(len(states))
    # exploratory (docs/value_predicted_ego_spec.md): is the start state's observation shared with another pose of its
    # layout (aliasing), and the spread of V* among the poses that share it
    aliased, alias_vstar_range = np.zeros(len(states), dtype=bool), np.zeros(len(states))
    alias_layout = {}
    seed_of_key = {}
    for seed, k in key_of.items():
        seed_of_key.setdefault(k, seed)
    for s_i, (key, p) in enumerate(states):
        t = tables[key]
        g, lat = t.graph, t.inputs["AE"]
        poses_xy = np.asarray(g.poses)
        z0 = lat[p]
        start_steps[s_i] = g.steps_to_goal[p]
        if key not in alias_layout:
            sim.reset(seed_of_key[key])  # render this layout's frames (agent-visible observations; privileged grouping)
            flat = g.observation_table(sim).reshape(len(g.poses), -1)
            _, inverse = np.unique(flat, axis=0, return_inverse=True)
            alias_layout[key] = inverse.ravel()
        group = np.flatnonzero(alias_layout[key] == alias_layout[key][p])
        aliased[s_i] = len(group) > 1
        alias_vstar_range[s_i] = float(np.ptp(g.value[group]))
        sbin = distance_bin(g.steps_to_goal[p], edges)
        for h in vm["depths"]:
            cand = enumerate_action_sequences(action_ids, h, 100_000)
            tr = true_rollout(g, p, cand.numpy(), forward)
            _, _, _, alive = g.rollout(p, cand.numpy())
            end = tr["poses"][:, -1]
            v_star, steps = g.value[end], g.steps_to_goal[end]
            pairs = sibling_pairs(v_star, steps, alive, poses_xy[end][:, :2], tr["cls"][:, -1] == BLOCKED)
            ties[h] += int(pairs["ties"].sum())
            # primary: |delta steps| = 1 (also used for the distance bins); "all" and the exploratory classes use
            # every valid (both alive, not tied) sibling pair
            valid = pairs["valid"]
            masks = {"d1": valid & pairs["d1"], "all": valid, "blocked": valid & pairs["blocked"],
                     "orientation_only": valid & pairs["orientation_only"], "position": valid & pairs["position"],
                     sbin: valid & pairs["d1"]}
            with torch.no_grad():
                latents = {"model": rollout(dynamics, z0.expand(len(cand), z0.shape[0]), cand),
                           "true": lat[torch.as_tensor(tr["poses"])]}
                for kind, seq in latents.items():
                    reward, alive_hat, _ = objective_parts(objective, z0, seq, cand)
                    for name, head in heads.items():
                        v = head(seq[:, -1])
                        # the same arithmetic as rollout_attribution.score_variant / the planner's objective
                        j = reward + objective.discount ** h * alive_hat * v
                        fav = first_action_values(cand, j, action_ids).double().numpy()
                        a = int(np.argmax(fav))
                        dec[f"H{h}/{name}/{kind}/optimal"][s_i] = float(g.q[p, a] >= g.value[p] - ATOL)
                        dec[f"H{h}/{name}/{kind}/regret"][s_i] = float(g.value[p] - g.q[p, a])
                        vh = v.double().numpy()
                        acc[(h, name, kind)].add(vh[alive], v_star[alive])
                        correct = np.sign(vh[pairs["i"]] - vh[pairs["j"]]) == np.sign(v_star[pairs["i"]] - v_star[pairs["j"]])
                        for c, m in masks.items():
                            rank[(h, name, kind, c)][0] += int(correct[m].sum())
                            rank[(h, name, kind, c)][1] += int(m.sum())
        if s_i % 100 == 0:
            print(f"{run}: state {s_i}/{len(states)}", flush=True)

    results = {"seed": int(require(config, "reproducibility.seed")), "states": len(states),
               "layouts": len({k for k, _ in states}), "distance_bins": bins,
               "start_states_per_bin": {b: int(sum(distance_bin(x, edges) == b for x in start_steps)) for b in bins},
               "sibling_ties": {str(h): n for h, n in ties.items()}, "depths": {}}
    for h in vm["depths"]:
        results["depths"][str(h)] = {name: {kind: {
            "value": acc[(h, name, kind)].result(),
            "ranking": {c: (rank[(h, name, kind, c)][0] / rank[(h, name, kind, c)][1] if rank[(h, name, kind, c)][1] else None)
                        for c in PAIR_CLASSES + tuple(bins)},
            "ranking_pairs": {c: rank[(h, name, kind, c)][1] for c in PAIR_CLASSES + tuple(bins)},
            "optimal": float(dec[f"H{h}/{name}/{kind}/optimal"].mean()),
            "regret": float(dec[f"H{h}/{name}/{kind}/regret"].mean()),
            "optimal_by_bin": {b: float(dec[f"H{h}/{name}/{kind}/optimal"][[distance_bin(x, edges) == b for x in start_steps]].mean())
                               for b in bins}}
            for kind in KINDS} for name in heads}
    for h in vm["depths"]:  # exploratory: aliased vs non-aliased start states
        for name in heads:
            for kind in KINDS:
                opt = dec[f"H{h}/{name}/{kind}/optimal"]
                results["depths"][str(h)][name][kind]["optimal_aliased"] = float(opt[aliased].mean()) if aliased.any() else None
                results["depths"][str(h)][name][kind]["optimal_not_aliased"] = float(opt[~aliased].mean()) if (~aliased).any() else None
    results["aliasing"] = {"aliased_start_states": int(aliased.sum()),
                           "vstar_range_among_aliased_mean": float(alias_vstar_range[aliased].mean()) if aliased.any() else None}
    # validation against the rollout attribution (same states, head A, model rollouts, the same objective)
    validation = {}
    if args.no_attribution_check:
        validation = "skipped (--no-attribution-check)"
    attr = None if args.no_attribution_check else json.loads((Path(ra["output_root"]) / run / "results.json").read_text())
    for h in ([] if attr is None else vm["depths"]):
        if str(h) in attr["partB"]:
            ref = attr["partB"][str(h)]["heldout_states"]["model"]
            mine = results["depths"][str(h)]["A"]["model"]
            validation[str(h)] = {"optimal_diff": mine["optimal"] - ref["optimal"], "regret_diff": mine["regret"] - ref["regret"]}
            if abs(validation[str(h)]["optimal_diff"]) > 1e-12 or abs(validation[str(h)]["regret_diff"]) > 1e-12:
                raise AssertionError(f"head A at H={h} does not reproduce the rollout attribution: {validation[str(h)]}")
    results["validation_vs_rollout_attribution"] = validation
    (out / "fixed_states.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "fixed_states.npz", start_steps=start_steps, aliased=aliased,
                        alias_vstar_range=alias_vstar_range, **dec)
    print(json.dumps({h: {n: round(results["depths"][str(h)][n]["model"]["optimal"], 3) for n in heads} for h in vm["depths"]}))


if __name__ == "__main__":
    main()
