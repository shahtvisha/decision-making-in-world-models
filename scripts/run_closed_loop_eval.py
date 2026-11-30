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


def compare_to_core_log(episodes: list[dict], steps: dict, logged: Path, horizon: int) -> dict:
    """Reproduction of a core-suite planning log (docs/value_predicted_ego_spec.md, gate 4).

    The core log records no actions, so every quantity it does record is compared: per episode env seed, success,
    length and return; per step steps-to-goal (exact) and regret V*(s) - Q*(s, a) (|diff| <= 1e-12), which
    together fingerprint the pose path and each action's value.
    """
    old_eps = json.loads((logged / f"H{horizon}_episodes.json").read_text())
    rows = [json.loads(line) for line in (logged / f"H{horizon}_steps.jsonl").read_text().splitlines()]
    if [e["env_seed"] for e in old_eps] != [e["env_seed"] for e in episodes]:
        raise AssertionError("episode seeds differ from the core log")
    episode_mismatch = sum(1 for a, b in zip(old_eps, episodes)
                           if (a["success"], a["length"]) != (b["success"], b["length"]) or abs(a["return"] - b["return"]) > 1e-9)
    q = np.stack([steps[f"q{a}"] for a in range(3)], axis=1)
    regret = steps["v_star"] - q[np.arange(len(q)), steps["action"]]
    same_count = len(rows) == len(regret)
    steps_equal = same_count and bool(np.array_equal([r["steps_to_goal"] for r in rows], steps["steps_to_goal"]))
    regret_diff = float(np.max(np.abs(np.array([r["regret"] for r in rows]) - regret))) if same_count else None
    return {"episodes": len(episodes), "episode_mismatches": episode_mismatch, "steps": int(len(regret)),
            "logged_steps": len(rows), "steps_to_goal_identical": steps_equal, "max_regret_diff": regret_diff,
            "reproduced": bool(episode_mismatch == 0 and steps_equal and regret_diff is not None and regret_diff <= 1e-12)}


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
    parser.add_argument("--core-value-head", action="store_true",
                        help="evaluate the core-suite value head (heads.pt) as condition 'core' (reproduction gate)")
    parser.add_argument("--compare-to-core", type=Path, default=None,
                        help="core-suite planning cell dir with H<h>_episodes.json / H<h>_steps.jsonl (with --core-value-head)")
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
    conditions = ["core"] if args.core_value_head else args.conditions.split(",")
    for cond in conditions:
        head = trained["value"] if cond == "core" else load_head(config, trained, heads_root / cond / "value.pt")
        (out / cond).mkdir(exist_ok=True)
        for h in [int(x) for x in args.horizons.split(",")]:
            episodes, steps = run_condition(config, trained, head, h, seeds, sim, args.agent)
            np.savez_compressed(out / cond / f"H{h}.npz", **steps)
            (out / cond / f"H{h}_episodes.json").write_text(json.dumps(episodes, indent=1))
            entry = {"episodes": len(episodes), "success": float(np.mean([e["success"] for e in episodes])),
                     "head": "core heads.pt" if cond == "core" else str(heads_root / cond / "value.pt")}
            if args.compare_to_core is not None:
                entry["core_reproduction"] = compare_to_core_log(episodes, steps, args.compare_to_core, h)
            if args.compare_to is not None:
                entry["reproduction"] = compare_to_logged(episodes, steps, args.compare_to / cond, h)
            report[f"{cond}_H{h}"] = entry
            print(cond, h, json.dumps(entry), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
