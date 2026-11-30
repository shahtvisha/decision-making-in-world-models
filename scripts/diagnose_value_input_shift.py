"""Why does a better value head on real states not improve closed loop? Evaluation only, one seed.

At the unique states the original agent visited (H = 1 / 4 / 8), for value heads A' (s0), the expert-episode
head (m4) and the start-state head (s4):
    planner decision  the deployed planner's first action (learned dynamics, learned termination), Q*-optimal or not
                      (`value_ranking_eval.evaluate_states`, identical states and candidates for every head)
    H = 1 successors  V_hat at the TRUE successor latent z(s') vs. at the PREDICTED latent f(z, a):
                      sibling ranking |delta d| = 1 with each, and the mean |V_hat(f(z, a)) - V_hat(z(s'))|
Nothing is trained. Writes <value_startlabels.output_root>/<run_name>/input_shift.json.

Usage: python -m scripts.diagnose_value_input_shift --experiment configs/experiments/value_labels_topdown.yaml \
           reproducibility.seed=0 logging.run_name=topdown_seed0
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
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.value_ranking_eval import _layouts, evaluate_states, sibling_ranking
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.config import load_config, require


def successor_values(states, heads, sim, cache, dynamics) -> dict:
    """Per state and action: V_hat at the true successor latent and at the one-step predicted latent."""
    n = len(states)
    out = {h: {"true": np.zeros((n, 3)), "pred": np.zeros((n, 3))} for h in heads}
    shared = {k: np.zeros((n, 3)) for k in ("succ_vstar", "succ_steps")}
    shared["succ_terminal"] = np.zeros((n, 3), dtype=bool)
    for seed, rows in _layouts(states).items():
        sim.reset(seed)
        graph, latents = cache.get(sim)
        poses = np.array([states[i][1] for i in rows])
        succ = graph.next_pose[poses]
        shared["succ_vstar"][rows], shared["succ_steps"][rows] = graph.value[succ], graph.steps_to_goal[succ]
        shared["succ_terminal"][rows] = graph.is_terminal_pose[succ]
        z = latents[torch.as_tensor(poses)]
        with torch.no_grad():
            for a in range(3):
                predicted = dynamics(z, torch.full((len(rows),), a, dtype=torch.int64))
                true = latents[torch.as_tensor(succ[:, a])]
                for h, head in heads.items():
                    out[h]["true"][rows, a] = head(true).double().numpy()
                    out[h]["pred"][rows, a] = head(predicted).double().numpy()
    return out, shared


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
    discount = float(require(config, "task.discount"))
    roots = {"A_prime": Path(require(config, "value_startlabels.output_root")) / run / "s0",
             "m4": Path(require(config, "value_labels.output_root")) / run / "m4",
             "s4": Path(require(config, "value_startlabels.output_root")) / run / "s4"}
    heads = {h: load_head(config, trained, p / "value.pt") for h, p in roots.items()}
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    objective = task_objective(config, trained["termination"], trained["value"])  # parts only; heads swapped in
    visited_root = Path(require(config, "value_rootcause.visited_root"))
    result: dict = {"seed": int(require(config, "reproducibility.seed")), "planner_first_action_optimal": {}}
    for horizon in (1, 4, 8):
        visited = np.load(visited_root / run / f"H{horizon}.npz")
        states = sorted(set(zip(visited["env_seed"].tolist(), visited["pose_index"].tolist())))
        candidates = enumerate_action_sequences(require(config, "environment.action_ids"), horizon,
                                                int(require(config, "planning.max_candidates")))
        res = evaluate_states(states, heads, sim, cache, trained["world_model"], objective, candidates)
        result["planner_first_action_optimal"][str(horizon)] = {h: float(np.mean(res[h]["optimal"])) for h in heads}
        if horizon == 1:
            values, shared = successor_values(states, heads, sim, cache, trained["world_model"].dynamics)
            result["H1_successors"] = {}
            for h in heads:
                result["H1_successors"][h] = {
                    kind: sibling_ranking(values[h][kind], shared["succ_vstar"], shared["succ_steps"], shared["succ_terminal"])["d1"]
                    for kind in ("true", "pred")}
                live = ~shared["succ_terminal"]
                result["H1_successors"][h]["mean_abs_value_shift"] = float(np.mean(np.abs(values[h]["pred"] - values[h]["true"])[live]))
    out = Path(require(config, "value_startlabels.output_root")) / run / "input_shift.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
