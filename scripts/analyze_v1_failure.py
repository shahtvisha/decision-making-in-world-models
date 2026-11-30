"""V1 (blocked-window oversampling) failure analysis with head A, from completed outputs only (docs/v1_failure_analysis.md).

No training and no planner re-runs: reads the mechanism results, the baseline and V1 closed-loop episodes, and
evaluates one-step V1/baseline predictions at each condition's own wall-bump states (privileged decoding).
Usage: python -m scripts.analyze_v1_failure   -> outputs/dynamics_blocked/v1_failure_analysis.json
"""
import json, copy
from pathlib import Path
import numpy as np, torch
from world_model.utils.config import load_config
from world_model.training.run import load_trained
from world_model.envs.minigrid import make_minigrid_sim, layout_key, PoseGraph
from world_model.evaluation.planning_experiment import LayoutCache
from world_model.evaluation.blocked_transition import nearest_pose, FORWARD
from world_model.evaluation.closed_loop_eval import cluster_bootstrap
from world_model.utils.checkpoint import load_checkpoint
torch.set_num_threads(1)
out = {}
for s in range(5):
    run = f"topdown_seed{s}"
    cfg = load_config("configs/experiments/value_labels_topdown.yaml", [f"reproducibility.seed={s}", f"logging.run_name={run}"])
    tr = load_trained(cfg); base_dyn = tr["world_model"].dynamics.eval()
    v1 = copy.deepcopy(base_dyn); v1.load_state_dict(load_checkpoint(f"outputs/dynamics_blocked/{run}/v1_oversample/dynamics.pt")["model"]); v1.eval()
    sim = make_minigrid_sim(cfg); cache = LayoutCache(tr["encoder"], 0.99)
    mech = json.load(open(f"outputs/dynamics_blocked/{run}/mechanism.json"))["conditions"]
    seed_out = {"mechanism": {c: {cls: {k: mech[c]["stage1"][cls][k] for k in ("decoded_correct", "pred_disp_median", "decoded_position_changed", "decoded_orientation_changed")}
                                  for cls in ("blocked_forward", "clear_forward", "turn")} for c in ("baseline", "v1_oversample")},
                "first_bump_still_forward": mech["v1_oversample"]["first_bump"], "horizons": {}}
    for h in (1, 4, 8):
        res = {}
        for cond, d, dyn in (("baseline", Path(f"outputs/closed_loop_eval/{run}/A"), base_dyn),
                             ("v1", Path(f"outputs/dynamics_blocked/{run}/closed_loop/v1_oversample/A"), v1)):
            eps = json.load(open(d / f"H{h}_episodes.json")); st = np.load(d / f"H{h}.npz")
            # own bump decisions (unique states): does this dynamics' forward prediction decode as stationary?
            stationary, n_states, n_ep = [], set(), 0
            for i in range(len(st["action"])):
                seed_e = int(st["env_seed"][i]); p = int(st["pose_index"][i])
                if st["action"][i] != FORWARD: continue
                sim.reset(seed_e); g, lat = cache.get(sim)
                if g.next_pose[p, FORWARD] != p: continue
                k = (layout_key(sim), p)
                if k in n_states: continue
                n_states.add(k)
                with torch.no_grad():
                    zh = dyn(lat[[p]], torch.tensor([FORWARD]))
                stationary.append(int(nearest_pose(zh, lat)[0]) == p)
            res[cond] = {"episodes": eps, "bump_states": len(n_states), "bump_state_prediction_stationary": float(np.mean(stationary)) if stationary else None}
        a, b = res["baseline"]["episodes"], res["v1"]["episodes"]
        assert [e["env_seed"] for e in a] == [e["env_seed"] for e in b]
        sim_lay = {}
        for e in a:
            if e["env_seed"] not in sim_lay:
                sim.reset(e["env_seed"]); sim_lay[e["env_seed"]] = layout_key(sim)
        keys = {k: i for i, k in enumerate(sorted(set(sim_lay.values())))}
        lay = np.array([keys[sim_lay[e["env_seed"]]] for e in a])
        d_succ = np.array([float(y["success"]) - float(x["success"]) for x, y in zip(a, b)])
        d_ret = np.array([y["discounted_return"] - x["discounted_return"] for x, y in zip(a, b)])
        rng = np.random.default_rng(0)
        trans = {}
        for x, y in zip(a, b):
            kx = "success" if x["success"] else f"cycle_p{x['cycle_period'] if x['cycle_period'] in (1, 2) else 'other'}"
            ky = "success" if y["success"] else f"cycle_p{y['cycle_period'] if y['cycle_period'] in (1, 2) else 'other'}"
            trans[f"{kx}->{ky}"] = trans.get(f"{kx}->{ky}", 0) + 1
        res_h = {"episodes": len(a), "layouts": len(keys),
                 "success_baseline": float(np.mean([e["success"] for e in a])), "success_v1": float(np.mean([e["success"] for e in b])),
                 "success_diff": float(d_succ.mean()), "success_diff_layout_ci": list(cluster_bootstrap(d_succ, lay, 2000, rng)),
                 "discounted_return_diff": float(d_ret.mean()),
                 "wall_bump_baseline": float(np.mean([e["cycle_period"] == 1 for e in a])), "wall_bump_v1": float(np.mean([e["cycle_period"] == 1 for e in b])),
                 "turning_baseline": float(np.mean([e["cycle_period"] == 2 for e in a])), "turning_v1": float(np.mean([e["cycle_period"] == 2 for e in b])),
                 "transitions": trans,
                 "identical_trajectories": int(sum(x["length"] == y["length"] and x["success"] == y["success"] and x["start_pose"] == y["start_pose"] and x["cycle_onset"] == y["cycle_onset"] for x, y in zip(a, b))),
                 "bump_states": {c: res[c]["bump_states"] for c in res},
                 "bump_state_prediction_stationary": {c: res[c]["bump_state_prediction_stationary"] for c in res}}
        seed_out["horizons"][str(h)] = res_h
    out[run] = seed_out
    print(run, {h: (round(v["success_diff"], 3), v["bump_state_prediction_stationary"]) for h, v in seed_out["horizons"].items()}, flush=True)
Path("outputs/dynamics_blocked/v1_failure_analysis.json").write_text(json.dumps(out, indent=2))
