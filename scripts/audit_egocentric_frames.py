"""Gate 1 of docs/value_predicted_ego_spec.md: per-pose rendered egocentric frames equal the stored dataset frames.

The value-head pipeline encodes observations rendered per pose (`PoseGraph.observation_table`), while the world model
was trained on the frames stored in the dataset. This audit replays stored trajectories and checks, at every step, that
the rendered frame of the agent's current pose is identical (exact uint8 equality) to the stored observation.
Evaluation only; reads the dataset under `data/` and the config, nothing under `outputs/`.

Usage (from the repository root):
    python -m scripts.audit_egocentric_frames --experiment configs/experiments/value_predicted_egocentric.yaml \
        --out outputs/value_predicted/ego_gates/frame_audit.json
Exits with status 1 if any frame differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import PoseGraph, make_minigrid_sim
from world_model.training.run import dataset_dir
from world_model.utils.config import load_config, require


def audit_split(sim, path: Path, num_trajectories: int, num_steps: int, discount: float) -> dict:
    """Compare rendered and stored frames for the first trajectories / steps of one split."""
    trajectories = load_trajectories(path)[0][:num_trajectories]
    checked = mismatched = 0
    for t in trajectories:
        sim.reset(t.env_seed)
        graph = PoseGraph(sim, discount)
        table = graph.observation_table(sim)
        for k, action in enumerate(t.actions[:num_steps]):
            checked += 1
            mismatched += int(not np.array_equal(table[graph.index[sim.pose()]], t.observations[k]))
            sim.step(int(action))
    return {"trajectories": len(trajectories), "frames_checked": checked, "mismatched": mismatched}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_predicted_egocentric.yaml"))
    parser.add_argument("--trajectories", type=int, default=60, help="trajectories per split")
    parser.add_argument("--steps", type=int, default=25, help="steps per trajectory")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report path")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    config = load_config(args.experiment, args.overrides)
    if require(config, "environment.observation_mode") != "egocentric":
        raise ValueError(f"expected an egocentric config, got {require(config, 'environment.observation_mode')!r}")
    sim = make_minigrid_sim(config)
    discount = float(require(config, "task.discount"))
    report = {s: audit_split(sim, dataset_dir(config) / f"{s}.npz", args.trajectories, args.steps, discount)
              for s in ("train", "val", "test")}
    report["passed"] = all(r["mismatched"] == 0 for r in report.values())
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
