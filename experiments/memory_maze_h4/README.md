# Memory Maze H = 4 closed-loop experiment (2026-12-01)

Code, pre-registration, audits and results for the paired H = 4 closed-loop comparison: learned dynamics vs true
rendered futures, with a frozen random-shooting planner. Also included: the follow-up mechanism diagnostic and the
research synthesis. These are development-stage results on the development mazes; no fresh-maze confirmation exists.

**Primary result** (pre-registered; `closed_loop_pair/results.json`):
- Targets per episode: 2.075 (learned) vs 1.125 (true futures).
- P − L = −0.950; maze-cluster 95% CI [−1.475, −0.325]; seed-level t interval [−1.804, −0.096].
- 40 pairs, 20 mazes, 5 training seeds (2 per maze). Pair outcomes: 27 favour learned, 11 tie, 2 favour true futures.

| Folder | Contents |
|---|---|
| `closed_loop_pair/` | Driver `mm_cl_h4pair.py`, schedule, pre-registered analysis `analyze_h4cl.py` (sha256 in `analysis_script_sha256.txt`), `proposal.md` / `launch_plan.md` (pre-launch, unchanged), append-only `execution_audit.md`, pairing audit, results and report, Slurm accounting |
| `closed_loop_pair/objective_audit/` | Terminal-objective (H_eff) audit and its test |
| `mechanism_diag/` | Exploratory diagnostic: three hypotheses tested, none supported (`report.md`) |
| `research_synthesis/` | Claim audit, evidence matrix, reviewer objections, follow-up assessment, recommendation |

**Not committed** (repository policy: no model weights or large generated data):
- the 80 episode logs (12 MB; sha256 in `closed_loop_pair/episode_logs_sha256.txt`);
- the model exports and diagnostic inputs (sha256 in `mechanism_diag/input_sha256.txt`).

They remain in the local `outputs/memory_maze_dev/` tree. The driver imports helpers (`m1_common`, `np_model`) that
live in `outputs/cross_environment_mission/memory_maze/code/`. As committed, this folder documents the experiment; it
is not standalone runnable.
