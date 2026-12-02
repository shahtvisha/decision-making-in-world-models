"""Pre-execution implementation audit for Experiment D, one seed and observation mode (spec §Audit). Evaluation only.

A  objective: the scores used for every rollout variant equal TaskObjective(z0, z, candidates) (the planner's own
   objective) with value head A; identical candidates, reward, discount, terminal treatment.
B  Q*: recomputed independently by stepping the real MiniGrid simulator from every pose of each held-out layout,
   breadth-first search over the resulting transition graph, and the closed-form discounted return of a shortest path.
G2 expert competence: the shortest-path expert, executed in the real simulator, reaches the goal from every held-out
   state within the evaluation cap, in exactly steps_to_goal actions.
E  logged actions: at a seeded sample of closed-loop visited states (head A, H = 1 / 4 / 8), the evaluation's
   learned-dynamics first action and first-action values reproduce the logged ones.
G  privilege: the perfect rollout's latents equal the encoder's latents of freshly rendered TRUE future views.

Usage: python -m scripts.audit_horizon_penalty --experiment <yaml> --logged-root <dir with H{h}.npz> --out <file.json> \
           reproducibility.seed=<s> logging.run_name=<mode>_seed<s>
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.run_horizon_penalty import VARIANTS, evaluate, setup
from world_model.evaluation.rollout_attribution import corrected_rollout, score_variant, true_rollout
from world_model.evaluation.value_rootcause import layout_tables
from world_model.planning.mpc import enumerate_action_sequences
from world_model.utils.config import load_config, require


def audit_objective(s, horizons=(1, 4, 8), num=20) -> dict:
    """A: score_variant's J equals the planner's TaskObjective on the same latents, for every variant."""
    worst = 0.0
    for h in horizons:
        cand = enumerate_action_sequences(s["action_ids"], h, 100_000)
        for key, p in s["states"][:num]:
            t = s["tables"][key]
            lat = t.inputs["AE"]
            tr = true_rollout(t.graph, p, cand.numpy(), s["forward"])
            true_lat = lat[torch.as_tensor(tr["poses"])]
            for variant in VARIANTS.values():
                z = corrected_rollout(s["dynamics"], lat[p], cand, true_lat, tr["cls"], variant)
                j, _ = score_variant(s["objective"], s["head"], lat[p], z, cand, s["action_ids"])
                with torch.no_grad():
                    j_ref = s["objective"](lat[p], z, cand).double().numpy()
                worst = max(worst, float(np.abs(j - j_ref).max()))
    o = s["objective"]
    return {"max_abs_diff_vs_TaskObjective": worst, "pass": worst <= 1e-5,
            "objective": {"goal_reward": o.goal_reward, "step_cost": o.step_cost, "discount": o.discount,
                          "value_head_is_A": o.value is s["head"], "termination": "learned head, product survival"}}


def independent_q(sim, seed: int, discount: float) -> dict:
    """B: {pose: (V*, Q* (3,))} from real-simulator transitions and BFS shortest paths (no PoseGraph)."""
    sim.reset(seed)
    cells = sim.layout_cells()
    poses = [(x, y, d) for (x, y), kind in cells.items() if kind == "empty" for d in range(4)]
    nxt, rew, term = {}, {}, {}
    for pose in poses:
        for a in range(3):
            sim.reset(seed)
            sim.place_agent(pose)
            r, terminated, _ = sim.step(a)
            nxt[pose, a], rew[pose, a], term[pose, a] = sim.pose(), r, terminated
    steps = {pose: 1 for pose in poses if any(term[pose, a] for a in range(3))}
    preds = {}
    for pose in poses:
        for a in range(3):
            if not term[pose, a]:
                preds.setdefault(nxt[pose, a], set()).add(pose)
    queue = deque(steps)
    while queue:
        u = queue.popleft()
        for w in preds.get(u, ()):
            if w not in steps:
                steps[w] = steps[u] + 1
                queue.append(w)

    def v_of(n):  # n-1 step costs, then the goal reward, discounted
        return sum(discount**k * -sim.reward.step_cost for k in range(n - 1)) + discount ** (n - 1) * sim.reward.goal_reward

    out = {}
    for pose in poses:
        if pose not in steps:
            continue
        q = np.array([rew[pose, a] + (0.0 if term[pose, a] else discount * (v_of(steps[nxt[pose, a]]) if nxt[pose, a] in steps else -np.inf))
                      for a in range(3)])
        out[pose] = (v_of(steps[pose]), q)
    return out


def audit_q_and_expert(s, discount: float, cap: int) -> dict:
    sim, tables = s["sim"], s["tables"]
    cache = {}
    worst, missing, expert_fail, length_mismatch = 0.0, 0, 0, 0
    for key, p in s["states"]:
        seed = s["seed_of_key"][key]
        if key not in cache:
            cache[key] = independent_q(sim, seed, discount)
        pose = tables[key].graph.poses[p]
        if pose not in cache[key]:
            missing += 1
            continue
        v_ind, q_ind = cache[key][pose]
        g = tables[key].graph
        worst = max(worst, abs(v_ind - g.value[p]), float(np.abs(q_ind - g.q[p]).max()))
        sim.reset(seed)
        sim.place_agent(pose)
        n = 0
        while n < cap and not sim.is_success():
            sim.step(g.expert_action(g.index[sim.pose()]))
            n += 1
        expert_fail += int(not sim.is_success())
        length_mismatch += int(sim.is_success() and n != g.steps_to_goal[p])
    return {"B_independent_Q": {"max_abs_diff": worst, "states_missing": missing, "pass": worst <= 1e-9 and missing == 0},
            "gate2_expert": {"states": len(s["states"]), "failures": expert_fail, "cap": cap,
                             "length_mismatches": length_mismatch, "pass": expert_fail == 0 and length_mismatch == 0}}


def audit_logged(s, config, logged_root: Path, per_h: int = 150) -> dict:
    """E: the learned planner's first action and first-action values at logged closed-loop visited states."""
    out = {}
    for h in (1, 4, 8):
        d = np.load(logged_root / f"H{h}.npz")
        first = {}
        for i in range(len(d["action"])):
            first.setdefault((int(d["env_seed"][i]), int(d["pose_index"][i])), i)
        keys = sorted(first)
        rng = np.random.default_rng(h)
        pick = [keys[i] for i in sorted(rng.choice(len(keys), size=min(per_h, len(keys)), replace=False))]
        tables, key_of = layout_tables(s["sim"], s["cache"], [e for e, _ in pick], float(require(config, "value_rootcause.d_scale")))
        states = [(key_of[e], p) for e, p in pick]
        rows = evaluate(states, tables, s["dynamics"], s["objective"], s["head"], h, s["action_ids"], s["forward"])
        logged_a = np.array([int(d["action"][first[k]]) for k in pick])
        logged_fav = np.array([[d[f"fav{j}"][first[k]] for j in range(3)] for k in pick])
        fav_diff = float(np.abs(rows["learned/fav"] - logged_fav).max())
        mism = int((rows["learned/action"] != logged_a).sum())
        out[str(h)] = {"unique_visited_states": len(keys), "checked": len(pick), "action_mismatches": mism,
                       "max_abs_fav_diff": fav_diff, "pass": mism == 0 and fav_diff <= 1e-4}
    return out


def audit_privileged(s, num=10) -> dict:
    """G: perfect-rollout latents = encoder(freshly rendered true future observation)."""
    worst = 0.0
    enc = s["trained"]["encoder"]
    cand = enumerate_action_sequences(s["action_ids"], 4, 100_000)[:20]
    for key, p in s["states"][:num]:
        t = s["tables"][key]
        lat = t.inputs["AE"]
        tr = true_rollout(t.graph, p, cand.numpy(), s["forward"])
        z = corrected_rollout(s["dynamics"], lat[p], cand, lat[torch.as_tensor(tr["poses"])], tr["cls"], "fix_all")
        s["sim"].reset(s["seed_of_key"][key])
        frames = np.stack([s["sim"].render_pose(t.graph.poses[q]) for q in tr["poses"][:, -1]])
        with torch.no_grad():
            fresh = enc(torch.from_numpy(frames))
        worst = max(worst, float((z[:, -1] - fresh).abs().max()))
    return {"max_abs_diff_perfect_vs_fresh_render": worst, "pass": worst <= 1e-4,
            "note": "the reference receives the encoder latent of the true future view: privileged information"}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--logged-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    s = setup(config)
    result = {"seed": int(require(config, "reproducibility.seed")), "mode": require(config, "environment.observation_mode"),
              "A_objective": audit_objective(s),
              **audit_q_and_expert(s, float(require(config, "task.discount")), int(require(config, "evaluation.max_episode_steps"))),
              "E_logged": audit_logged(s, config, args.logged_root), "G_privileged": audit_privileged(s)}
    result["all_pass"] = bool(result["A_objective"]["pass"] and result["B_independent_Q"]["pass"]
                              and result["gate2_expert"]["pass"] and all(v["pass"] for v in result["E_logged"].values())
                              and result["G_privileged"]["pass"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
