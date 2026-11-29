"""Fixed-state evaluation of the original, A' (weight 0) and B (selected weight) value heads, one seed.

Usage (from the repository root, after scripts.train_value_ranking):
    python -m scripts.eval_value_ranking --experiment configs/experiments/value_ranking_topdown.yaml \
        --weight 0.003 --out outputs/value_ranking/topdown_seed0/fixed_state \
        reproducibility.seed=0 logging.run_name=topdown_seed0
The visited-state sets are read from outputs/value_diagnostics/<run_name>/H{h}.npz (states of the
original agent). Torch runs single-threaded, as in the core suite.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.value_ranking_eval import (
    consecutive_accuracy, evaluate_states, expert_states, sibling_ranking, value_metrics)
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, build_heads, load_trained
from world_model.utils.checkpoint import load_checkpoint
from world_model.utils.config import load_config, require


def load_head(config, trained, path: Path):
    _, value = build_heads(config, trained["encoder"].feature_shape[0], len(require(config, "environment.action_ids")))
    value.load_state_dict(load_checkpoint(path)["model"])
    return value.eval()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visited-root", type=Path, default=Path("outputs/value_diagnostics"))
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    run = require(config, "logging.run_name")
    root = Path(require(config, "value_ranking.output_root")) / run
    heads = {"original": trained["value"], "A_prime": load_head(config, trained, root / "w0" / "value.pt"),
             "B": load_head(config, trained, root / f"w{args.weight:g}" / "value.pt")}
    discount = float(require(config, "task.discount"))
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    objective = task_objective(config, trained["termination"], trained["value"])  # value unused: parts only
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"weight": args.weight, "sets": {}}
    arrays: dict[str, np.ndarray] = {}
    for split in ("val", "test"):
        ex = expert_states(config, split, sim, cache, discount)
        res = evaluate_states(ex["states"], heads, sim, cache, stored_z=ex["z"])
        sh = res["shared"]
        if np.abs(ex["labels"] - sh["v_star"]).max() > 1e-6:
            raise AssertionError(f"{split}: stored labels differ from V* of the replayed states")
        summary["sets"][f"expert_{split}"] = {"num_states": len(ex["states"]), "encode_max_abs_diff": res["max_encode_diff"],
                                              **{h: {"sibling": sibling_ranking(res[h]["succ_vhat"], sh["succ_vstar"],
                                                                                sh["succ_steps"], sh["succ_terminal"]),
                                                     "consecutive": consecutive_accuracy(res[h]["v_hat"], ex["labels"],
                                                                                         ex["next_index"]),
                                                     "value": value_metrics(res[h]["v_hat"], sh["v_star"])}
                                                 for h in heads}}
        for h in heads:
            arrays[f"expert_{split}/{h}/v_hat"] = res[h]["v_hat"]
            arrays[f"expert_{split}/{h}/succ_vhat"] = res[h]["succ_vhat"]
    for horizon in require(config, "evaluation.planning_horizons"):
        if horizon not in (1, 4, 8):
            continue
        visited = np.load(args.visited_root / run / f"H{horizon}.npz")
        keys = list(zip(visited["env_seed"].tolist(), visited["pose_index"].tolist()))
        first = {}
        for i, k in enumerate(keys):
            first.setdefault(k, i)
        states = list(first)
        logged_action = visited["action"][list(first.values())]
        candidates = enumerate_action_sequences(require(config, "environment.action_ids"), horizon,
                                                int(require(config, "planning.max_candidates")))
        res = evaluate_states(states, heads, sim, cache, trained["world_model"], objective, candidates)
        sh = res["shared"]
        match = float(np.mean(res["original"]["first_action"] == logged_action))
        summary["sets"][f"visited_H{horizon}"] = {
            "num_states": len(states), "original_reproduces_logged_actions": match,
            **{h: {"sibling": sibling_ranking(res[h]["succ_vhat"], sh["succ_vstar"], sh["succ_steps"], sh["succ_terminal"]),
                   "value": value_metrics(res[h]["v_hat"], sh["v_star"]),
                   **{k: float(np.mean(res[h][k])) for k in ("optimal", "regret", "seq_top1", "exploitation_gap")}}
               for h in heads}}
        for h in heads:
            for k in ("v_hat", "succ_vhat", "first_action", "regret", "exploitation_gap"):
                arrays[f"visited_H{horizon}/{h}/{k}"] = res[h][k]
        if match < 0.99:
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
            raise AssertionError(f"H={horizon}: the original head reproduces only {match:.3f} of logged actions")
    np.savez_compressed(args.out / "arrays.npz", **arrays)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: {"n": v["num_states"], **({"logged_action_match": v["original_reproduces_logged_actions"]}
                                                   if "original_reproduces_logged_actions" in v else {})}
                      for k, v in summary["sets"].items()}))


if __name__ == "__main__":
    main()
