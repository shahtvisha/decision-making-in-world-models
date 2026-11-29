"""Run the core experiment matrix for one observation setting (resumable).

For each training seed (in parallel worker processes, one torch thread each):
    base (encoder + heads)  ->  4 dynamics conditions {current, history-4} x {K=1, K=4}
    -> prediction + planning evaluation per model -> probes + base diagnostics.
Data is collected once (fixed collection seed) and shared by all seeds.
Every stage is skipped if its output already exists, so the suite can be
resumed or split across machines (e.g. one SLURM array task per seed).

Usage (from the repository root):
    python -m scripts.run_core_suite --observation egocentric --seeds 0 1 2 3 4 --workers 5
    python -m scripts.run_core_suite --observation egocentric --seeds 0 --dry-run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CONDITIONS = {
    "current_K1": ["dynamics.history_length=1", "training.dynamics.rollout_steps=1"],
    "current_K4": ["dynamics.history_length=1", "training.dynamics.rollout_steps=4"],
    "history_K1": ["dynamics.history_length=4", "training.dynamics.rollout_steps=1"],
    "history_K4": ["dynamics.history_length=4", "training.dynamics.rollout_steps=4"],
}
ROOT = Path("outputs/core")


def _run(stage: str, script: str, experiment: str, overrides: list[str], done: Path, log_dir: Path,
         dry_run: bool) -> None:
    if done.exists():
        print(f"skip  {stage} ({done} exists)", flush=True)
        return
    command = [sys.executable, "-m", f"scripts.{script}", "--experiment", experiment, *overrides]
    print(f"run   {stage}: {' '.join(command)}", flush=True)
    if dry_run:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}  # one thread per worker process
    with open(log_dir / f"{stage}.log", "w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"stage {stage} failed (exit {result.returncode}); see {log_dir / f'{stage}.log'}")


def run_seed(observation: str, seed: int, extra: list[str], dry_run: bool) -> str:
    experiment = f"configs/experiments/core_{observation}.yaml"
    run_name = f"{observation}_seed{seed}"
    run = ROOT / run_name
    logs = ROOT / "logs" / run_name
    common = [f"reproducibility.seed={seed}", f"logging.run_name={run_name}", *extra]
    for name, condition in CONDITIONS.items():
        overrides = [*common, f"logging.model_name={name}", *condition]
        model = run / "models" / name
        _run(f"{name}_train", "train_world_model", experiment, overrides, model / "dynamics.pt", logs, dry_run)
        _run(f"{name}_prediction", "evaluate_prediction", experiment, overrides, model / "prediction.json", logs,
             dry_run)
        _run(f"{name}_planning", "evaluate_planning", experiment, overrides, model / "planning" / "summary.json",
             logs, dry_run)
    _run("diagnostics", "evaluate_diagnostics", experiment, [*common, *CONDITIONS["current_K1"]],
         run / "diagnostics" / "summary.json", logs, dry_run)
    return run_name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--observation", choices=("egocentric", "topdown"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*", help="extra key.path=value overrides for every stage")
    args = parser.parse_args(argv)
    experiment = f"configs/experiments/core_{args.observation}.yaml"
    from world_model.training.run import dataset_dir
    from world_model.utils.config import load_config

    data = dataset_dir(load_config(experiment, args.overrides))
    _run("collect", "collect_data", experiment, args.overrides, data / "test.npz", ROOT / "logs", args.dry_run)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_seed, args.observation, s, args.overrides, args.dry_run) for s in args.seeds]
        for future in futures:
            print(f"done  {future.result()}", flush=True)


if __name__ == "__main__":
    main()
