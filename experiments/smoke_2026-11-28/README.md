# Smoke runs, 2026-11-28 (milestone 5): logs and metadata only

Checkpoints (`*.pt`), cached features, collected data, and per-step logs are
not versioned; they remain in the local `outputs/` and `data/` directories.
None of these runs is an established result. They are pipeline and
feasibility checks with one training seed.

| Run | Status | Why |
|---|---|---|
| `smoke_s9n2_ego_seed0` | **INVALID** | Egocentric autoencoder collapsed to an all-black output: validation MSE 0.0364 vs. 0.0366 for predicting black (FVU ≈ 1.6). Fixed with a residual-target linear decoder and an FVU guard. |
| `smoke_s9n2_top_seed0` | **INVALID (stopped)** | Trained with the pre-fix decoder; stopped and rerun as v2 for code consistency. |
| `smoke_s9n2_ego_seed0_v2` | valid pipeline check, with caveats | 3/20 evaluation episodes had unreachable starts (bug fixed afterwards: random starts are now restricted to goal-connected cells). The dynamics best epoch was the last (not converged). Code: commit dda9d0a plus uncommitted changes (dirty). |
| `smoke_s9n2_top_seed0_v2` | valid pipeline check, with caveats | Same caveats as the egocentric v2 run. |

`log_*_v2.txt` are the stage logs of the v2 runs. `outputs_*.log` are the
logs of the first (invalid) attempt. See research_log.md, "Clarified
Direction and MiniGrid Pipeline", for the numbers and the corrections.
