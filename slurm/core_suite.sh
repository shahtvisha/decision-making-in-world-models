#!/bin/bash
#SBATCH --job-name=wm-core
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x-%A_%a.out
# One array task = one (observation, training seed) of the core suite. CPU only:
# MiniGrid simulation and small MLPs gain little from a GPU.
#
# Usage (from the repo root, after collecting data once locally or in a first job):
#   sbatch -p <cpu_partition> --array=0-9 slurm/core_suite.sh
# Tasks 0-4: egocentric seeds 0-4; tasks 5-9: topdown seeds 0-4.
# Set the partition with -p; it is intentionally not hard-coded here.
set -euo pipefail
mkdir -p slurm_logs
observations=(egocentric topdown)
observation=${observations[$((SLURM_ARRAY_TASK_ID / 5))]}
seed=$((SLURM_ARRAY_TASK_ID % 5))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.run_core_suite --observation "$observation" --seeds "$seed" --workers 1
