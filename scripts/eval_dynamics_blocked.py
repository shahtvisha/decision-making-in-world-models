"""Mechanism evaluation of the blocked-forward dynamics variants, one seed (docs/dynamics_blocked_spec.md).

For each dynamics condition (baseline = the core-suite current_K4; the variants of scripts.train_dynamics_blocked):
    Stage 1          blocked / clear-forward / turn transition semantics on the held-out test layouts
    prediction MSE   per-horizon latent MSE (k = 1..8) on held-out test-split windows
    first-bump       at the baseline's first wall-bump state of every episode (head A, closed-loop eval, H = 1/4/8),
                     does the planner with this dynamics still choose forward? (fixed states; head A)
Evaluation only. Writes <dynamics_blocked.output_root>/<run_name>/mechanism.json.

Usage: python -m scripts.eval_dynamics_blocked --experiment configs/experiments/value_labels_topdown.yaml \
           reproducibility.seed=0 logging.run_name=topdown_seed0
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.eval_value_ranking import load_head
from scripts.run_blocked_transition import stage1, summarize_stage1
from world_model.data.dataset import ContextWindowDataset
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.blocked_transition import FORWARD, score_decision
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.value_rootcause import expert_label_states, layout_tables
from world_model.models.dynamics import rollout_with_context
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_features, load_trained
from world_model.utils.checkpoint import load_checkpoint
from world_model.utils.config import load_config, require

MAX_K = 8


def prediction_mse(dynamics, test, batch: int = 1024) -> list[float]:
    """Mean squared latent error at rollout steps k = 1..MAX_K on held-out test-split windows."""
    ds = ContextWindowDataset(test, 1, MAX_K)
    total, count = torch.zeros(MAX_K, dtype=torch.float64), 0
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            items = [ds[j] for j in range(i, min(i + batch, len(ds)))]
            b = {k: torch.stack([it[k] for it in items]) for k in items[0]}
            pred = rollout_with_context(dynamics, b["context"].float(), b["past_actions"], b["actions"])
            total += ((pred - b["targets"].float()) ** 2).mean(-1).sum(0).double()
            count += len(items)
    return (total / count).tolist()


def first_bump_states(root: Path, h: int, tables, key_of) -> list[tuple[str, int]]:
    """The first state of each episode at which the baseline planner (head A) chose a blocked forward move."""
    eps = json.loads((root / "A" / f"H{h}_episodes.json").read_text())
    st = np.load(root / "A" / f"H{h}.npz")
    out = {}
    for i in range(len(st["action"])):
        key, p = key_of[int(st["env_seed"][i])], int(st["pose_index"][i])
        if st["action"][i] == FORWARD and tables[key].graph.next_pose[p, FORWARD] == p:
            out.setdefault(int(st["episode"][i]), (key, p))
    assert len(eps) >= len(out)
    return list(out.values())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    db, run = require(config, "dynamics_blocked"), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    action_ids = require(config, "environment.action_ids")
    head_a = load_head(config, trained, Path(require(config, "value_predicted.output_root")) / run / "A" / "value.pt")
    objective = task_objective(config, trained["termination"], head_a)
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    cle_root = Path(require(config, "closed_loop_eval.output_root")) / run
    ep_seeds = [int(x) for h in (1, 4, 8) for x in np.load(cle_root / "A" / f"H{h}.npz")["env_seed"]]
    tables, key_of = layout_tables(sim, cache, [s for st in expert.values() for s, _ in st] + ep_seeds,
                                   float(require(config, "value_rootcause.d_scale")))
    key_seed = {}
    for s, k in key_of.items():
        key_seed.setdefault(k, s)
    test_keys = {key_of[e] for e, _ in expert["test"]}
    test_features = load_features(config, "test")
    bumps = {h: first_bump_states(cle_root, h, tables, key_of) for h in (1, 4, 8)}
    candidates = {h: enumerate_action_sequences(action_ids, h, int(require(config, "planning.max_candidates"))) for h in (1, 4, 8)}

    conditions = {"baseline": None, **{n: Path(db["output_root"]) / run / n / "dynamics.pt" for n in db["conditions"]
                                       if n != "baseline_retrain"}}
    results = {"seed": int(require(config, "reproducibility.seed")), "conditions": {}}
    for name, path in conditions.items():
        dynamics = copy.deepcopy(trained["world_model"].dynamics)
        if path is not None:
            dynamics.load_state_dict(load_checkpoint(path)["model"])
        dynamics.eval()
        arrays, _, _, n_checked = stage1(tables, test_keys, key_seed, sim, dynamics, trained["termination"], {"A": head_a})
        res = {"stage1": summarize_stage1(arrays, ("A",)), "blocked_frames_checked": n_checked,
               "prediction_mse_by_k": prediction_mse(dynamics, test_features), "first_bump": {}}
        for h in (1, 4, 8):
            still = [score_decision(tables[k].inputs["AE"][p], p, tables[k].graph, tables[k].inputs["AE"], dynamics,
                                    objective, head_a, candidates[h], action_ids)["model"]["first_action"] == FORWARD
                     for k, p in bumps[h]]
            res["first_bump"][str(h)] = {"episodes": len(still), "still_forward": float(np.mean(still)) if still else None}
        results["conditions"][name] = res
        s1 = res["stage1"]["blocked_forward"]
        print(f"{name}: blocked decoded correct {s1['decoded_correct']:.3f}, pred disp {s1['pred_disp_median']:.2f}, "
              f"first-bump still forward {[res['first_bump'][str(h)]['still_forward'] for h in (1, 4, 8)]}", flush=True)
    out = Path(db["output_root"]) / run / "mechanism.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
