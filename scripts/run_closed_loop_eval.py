"""Lean closed-loop evaluation of the A / B / C value heads, one training seed (docs/closed_loop_eval_spec.md).

Drives the deployed agent (`MPCAgent` with the value head swapped into `task_objective`) through
`rollout.run_episode` on the first N held-out evaluation episodes. Nothing is trained.

Usage (from the repository root):
    python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
    # validation: reproduce the earlier 30-episode runs action by action
    python -m scripts.run_closed_loop_eval ... --num-episodes 30 --out <dir> \
        --compare-to outputs/value_predicted/topdown_seed0/closed_loop
Writes <out or closed_loop_eval.output_root/run>/<cond>/H<h>.npz (steps) and H<h>_episodes.json.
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
from world_model.evaluation.closed_loop_eval import (
    BlockedOracleMPCAgent, LeanProbe, check_episode, episode_arrays, oscillation_stats)
from world_model.evaluation.planning_experiment import (
    LayoutCache, PerfectDynamicsAgent, _check_matches, evaluation_seeds, task_objective)
from world_model.evaluation.rollout import run_episode
from world_model.planning.mpc import MPCAgent, enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.checkpoint import load_checkpoint
from world_model.utils.config import load_config, require, save_config


def make_agent(kind: str, config, trained, head, candidates, sim):
    """The deployed MPC agent, or a privileged reference agent (evaluation only; docs/dynamics_blocked_spec.md)."""
    objective = task_objective(config, trained["termination"], head)
    if kind == "mpc":
        return MPCAgent(trained["world_model"], objective, candidates)
    if kind == "blocked_oracle":
        return BlockedOracleMPCAgent(trained["world_model"], objective, candidates, sim,
                                     float(require(config, "task.discount")), int(require(config, "dynamics_blocked.forward_action")))
    if kind == "perfect_dynamics":
        return PerfectDynamicsAgent(config, trained["termination"], head, candidates, sim,
                                    LayoutCache(trained["encoder"], float(require(config, "task.discount"))))
    raise ValueError(f"unknown agent kind {kind!r} (mpc | blocked_oracle | perfect_dynamics)")


def run_condition(config, trained, head, horizon: int, seeds: list[int], sim, agent_kind: str = "mpc") -> tuple[list[dict], dict]:
    """All episodes of one head and horizon: per-episode summaries and concatenated step arrays."""
    discount = float(require(config, "task.discount"))
    max_steps = int(require(config, "evaluation.max_episode_steps"))
    action_ids = require(config, "environment.action_ids")
    candidates = enumerate_action_sequences(action_ids, horizon, int(require(config, "planning.max_candidates")))
    agent = make_agent(agent_kind, config, trained, head, candidates, sim)
    probe = LeanProbe(discount, action_ids)
    episodes, steps = [], []
    for i, seed in enumerate(seeds):
        record = run_episode(sim, agent, seed, max_steps, step_metrics=probe)
        arr = episode_arrays(record)
        summary = check_episode(record, arr, discount, max_steps)
        sim.reset(seed)
        start = sim.pose()
        summary.update({"episode": i, "start_pose": list(start),
                        **oscillation_stats(arr["pose_index"], arr["action"],
                                            int(require(config, "closed_loop_eval.min_cycle_tail")))})
        episodes.append(summary)
        steps.append({**arr, "episode": np.full(len(arr["action"]), i), "env_seed": np.full(len(arr["action"]), seed),
                      "t": np.arange(len(arr["action"]))})
    stacked = {k: np.concatenate([s[k] for s in steps]) for k in steps[0]}
    return episodes, stacked


def compare_to_logged(episodes: list[dict], steps: dict, logged: Path, horizon: int) -> dict:
    """Exact reproduction of an earlier closed-loop run: every action, and each episode's length, success and return."""
    old_eps = json.loads((logged / f"H{horizon}_episodes.json").read_text())
    old = np.load(logged / f"H{horizon}.npz")
    if [e["env_seed"] for e in old_eps] != [e["env_seed"] for e in episodes]:
        raise AssertionError("episode seeds differ from the logged run")
    mismatch = sum(1 for a, b in zip(old_eps, episodes)
                   if (a["success"], a["length"]) != (b["success"], b["length"]) or abs(a["return"] - b["return"]) > 1e-9)
    same_actions = (len(old["action"]) == len(steps["action"]) and np.array_equal(old["action"], steps["action"])
                    and np.array_equal(old["pose_index"], steps["pose_index"]))
    return {"episodes": len(episodes), "episode_mismatches": mismatch, "steps": int(len(steps["action"])),
            "actions_and_poses_identical": bool(same_actions)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--conditions", default="A,B,C")
    parser.add_argument("--horizons", default="1,4,8")
    parser.add_argument("--num-episodes", type=int, default=None, help="default: closed_loop_eval.num_episodes")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare-to", type=Path, default=None, help="earlier closed-loop dir with <cond>/H<h> logs")
    parser.add_argument("--dynamics-checkpoint", type=Path, default=None, help="swap in a retrained dynamics model")
    parser.add_argument("--agent", default="mpc", choices=("mpc", "blocked_oracle", "perfect_dynamics"))
    parser.add_argument("--heads-root", type=Path, default=None,
                        help="directory with <cond>/value.pt (default <value_predicted.output_root>/<run>)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    cle = require(config, "closed_loop_eval")
    n = int(args.num_episodes or cle["num_episodes"])
    config["evaluation"]["num_eval_episodes"] = n
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    if args.dynamics_checkpoint is not None:  # same architecture; only the weights differ
        trained["world_model"].dynamics.load_state_dict(load_checkpoint(args.dynamics_checkpoint)["model"])
        trained["world_model"].dynamics.eval()
    run = require(config, "logging.run_name")
    out = args.out or Path(cle["output_root"]) / run
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    sim = make_minigrid_sim(config)
    seeds = evaluation_seeds(config, sim)
    heads_root = args.heads_root or Path(require(config, "value_predicted.output_root")) / run
    report = {}
    for cond in args.conditions.split(","):
        head = load_head(config, trained, heads_root / cond / "value.pt")
        (out / cond).mkdir(exist_ok=True)
        for h in [int(x) for x in args.horizons.split(",")]:
            episodes, steps = run_condition(config, trained, head, h, seeds, sim, args.agent)
            np.savez_compressed(out / cond / f"H{h}.npz", **steps)
            (out / cond / f"H{h}_episodes.json").write_text(json.dumps(episodes, indent=1))
            entry = {"episodes": len(episodes), "success": float(np.mean([e["success"] for e in episodes])),
                     "head": str(heads_root / cond / "value.pt")}
            if args.compare_to is not None:
                entry["reproduction"] = compare_to_logged(episodes, steps, args.compare_to / cond, h)
            report[f"{cond}_H{h}"] = entry
            print(cond, h, json.dumps(entry), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
