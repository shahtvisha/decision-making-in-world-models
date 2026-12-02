# Evidence matrix: MiniGrid vs Memory Maze (2026-12-01)

- **Sources:** paths below; hashes in `source_sha256.txt`.
- **CI convention:** 95% t-interval over 5 training seeds unless marked "maze-cluster" (bootstrap over mazes).
- **"Dev" = development evidence:** Memory Maze development mazes and the pilot seeds; no fresh confirmation exists.

## Setting differences that limit comparability (read first)

| | MiniGrid S9N2 (`docs/`) | Memory Maze 9×9 (`outputs/memory_maze_dev/`, `outputs/cross_environment_mission/`) |
|---|---|---|
| Observation | top-down (main) and egocentric | first-person 3D, 64×64 |
| Planner | **exhaustive enumeration** of all action sequences up to H = 8 (`world_model/planning/mpc.py`) | **random shooting:** 8 random sequences per first action (48), re-drawn per step |
| Reference | **exact Q\*/V\*** (BFS, deterministic grid) | **Q_R1**, a fixed-continuation value of a privileged controller (not optimal) |
| "Perfect dynamics" | true latent of the true next state (the encoder of the true view) | encoder of the true rendered next observation(s) from restored simulator states |
| Value heads | several (A–D; dense V\* labels) | V0 (sparse R1 labels); D5 matrix V1t–V4t (dense R1 labels, H = 1 fixed-state only) |
| Closed-loop metric | success within a step budget (200 episodes / seed) | targets per 1,000-step episode |

## Matrix

| Dimension | MiniGrid | Memory Maze | Comparable? |
|---|---|---|---|
| **Prediction quality** | AR pose accuracy 0.83 → 0.24 over 8 steps; teacher-forced flat 0.84 (`docs/rollout_attribution_results.md`) | latent MSE about 3× below the persistence / mean-delta baselines (k = 1: 0.160 vs 0.54); AR error ×3.7 over 8 steps; decoded target lost by k ≈ 3–4 (`selected_environment/model_report.md`) | qualitatively (both drift) |
| **Latent / representation errors** | blocked moves mispredicted (decoded 0.66 vs 0.82); accumulated drift dominates at H ≥ 4 (teacher forcing recovers 61% / 76% of the decision gap) | learned leaves **atypically central** (k-NN: 0% beyond the null 95th percentile vs about 5% expected; 5 / 5 seeds), true leaves in-distribution (3.3–4.0%) (`h4_mechanism_diag/`); exploratory, approximate reference | no |
| **Action ranking** | sibling rank depth 1: A 0.66, B 0.75; depth 8 about 0.53 (near chance) | fixed-state H = 1: best κ_P 0.24 (GRU), FF 0.12–0.14 (`d5_h1_analysis.json`); H = 4 proxy: Spearman(J, Q_R1) L 0.165 vs P 0.184 (n.s.) | no (different references) |
| **Fixed-state regret** | A, H = 8: 0.0128 vs R-all 0.0008; Exp. D Δ_top +0.0076, Δ_ego −0.0030 (`research_prep/observability_horizon/report.md`) | H = 1 P_1 ≤ 0.2 steps (cap 20), entirely from 3 wedge anchors (`catastrophe_diag/`); H ≥ 4 candidate-limited | no |
| **Value estimation** | value limited by label coverage and representation; fixing the value at the believed state recovers 0.96 optimal vs 0.38 for fixing the input (H = 1) | V0 R² about 0.4; no model passes G-comp (κ ≥ 0.5); coverage / capacity / exposure ≈ 0 | **yes, qualitatively: the value side limits decisions in both** |
| **Horizon effects** | exploitation gap grows with H (confirmatory); top-down penalty grows (Δ_top +0.0076, 5 / 5 seeds) | **not testable:** G-cand fails at H = 4 / 8 for N = 32, N = 128 and the structured set (`d2_report.md`, `d2_struct_summary.json`) | no |
| **Closed loop: perfect vs learned** | perfect (R-all) ≫ learned: success H = 8 0.856 vs 0.129 (A) | H = 1: 0.035 vs 0.025, +0.010 [0.000, 0.025] (floor; both noop-trapped); **H = 4: 1.125 vs 2.075, −0.950 [−1.475, −0.325] (maze-cluster)** | **no:** opposite signs, different planners |
| **Closed loop: value interventions** | B / C (value trained on predicted latents) +0.13 at H = 1 (confirmatory; egocentric replication +0.116) | not run in closed loop | — |
| **Partial observability** | egocentric replication of B − A; Exp. D ego vs top −0.0106 (separate models, privileged reference: non-causal) | memory models descriptively better (PO2 +0.27 [−0.03, +0.60]); visibility strata from validated segmentation | no |
| **Dynamics interventions** | V1 / V2 improve blocked decoding (+0.065 / +0.071), no closed-loop gain; K8 worse prediction and worse decisions | the dynamics-source swap (learned vs perfect) is the only intervention; no dynamics retraining | partially (both show prediction gains ≠ decision gains) |
