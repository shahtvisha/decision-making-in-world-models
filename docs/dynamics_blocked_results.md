# Targeted dynamics intervention for blocked forward moves: results

Spec (written before implementation and any result): `docs/dynamics_blocked_spec.md`.
Tables: `docs/dynamics_blocked_tables.md`. Figures: `docs/dynamics_blocked_figures/*.svg`.
V1 failure analysis and audit: `docs/v1_failure_analysis.md`. Raw outputs (git-ignored): `outputs/dynamics_blocked/`.

## Result

- **The pre-registered primary criterion is not met for either variant.**
  - Both V1 (window oversampling) and V2 (step loss weight) improve blocked-move semantic
    accuracy (mechanism criterion met).
  - Neither improves closed-loop success with head A at H = 4 or H = 8.
- **The blocked-only oracle explains little of the dynamics-related gap.** At H = 4 and 8, exact
  correction of blocked transitions alone (R-blocked, privileged) recovers **10% and 6%** of the
  gain obtained by correcting all dynamics (R-all, privileged).
  - The difference R-all − R-blocked is +0.39 [+0.30, +0.48] (H = 4) and +0.69 [+0.48, +0.90]
    (H = 8), positive in 5/5 seeds.
  - The pre-stated hypothesis "non-blocked transition errors dominate the remaining
    dynamics-related gap" is **supported**.
- **Even a perfect blocked fix mostly substitutes one failure for another.** R-blocked reduces
  wall-bump episodes from 0.38 to 0.15 (H = 4) and from 0.32 to 0.10 (H = 8), but turning loops
  rise from 0.40 to 0.57 and from 0.51 to 0.63. Success rises only by +0.045 and +0.040.
- **R-all is an oracle diagnostic,** using encoded true future observations at every step. Its
  success (0.63 at H = 4, 0.86 at H = 8) is **not achievable by the current learned system**. It
  bounds what perfect dynamics would allow with head A and the learned termination head.
- **Head C is harmed by new dynamics at H = 1** (V1 −0.075, V2 −0.070, 0/5 seeds each). This is
  consistent with C being fitted to the baseline dynamics' errors, the reason head A was
  preselected as primary.

## Setup

- **Frozen:** encoder, termination head, value heads A and C, planner, evaluation starts; 5
  training seeds × 200 matched episodes (63 test layouts) × H = 1 / 4 / 8.
- **Baseline:** the core-suite `current_K4`. Its retrain with the same code is bit-identical
  (5/5 seeds), and closed loop reproduces the existing runs action for action (5/5 seeds, H = 1).
- **V1:** windows with a blocked-forward step sampled with weight 4 (61.9% of sampled windows,
  from 28.8%).
- **V2:** blocked-forward steps weighted 4 in the K-step loss (31.5% of the loss weight, from
  10.3%).
- **Training controls:** identical data, architecture (99,648 parameters), optimizer and budget;
  checkpoint selection on the unweighted validation loss. Most variant trainings stopped at the
  300-epoch cap (see the audit).
- **References (privileged, head A):**
  - **R-blocked:** the baseline rollout with true blocked steps replaced by an exact copy of the
    previous predicted latent;
  - **R-all:** perfect dynamics.
- **Statistics:** mean [95% t-CI over 5 seeds] (signs +/−); paired episode differences within
  seed; layout-cluster bootstrap within seed in the tables.

## 1. Mechanism (held-out layouts, nearest-pose decoding)

| condition | blocked decoded correct | clear forward | turn | blocked predicted displacement |
|---|---|---|---|---|
| baseline | 0.656 | 0.823 | 0.856 | 1.10 |
| V1 | 0.722 (+0.065 [+0.034, +0.096], 5/0) | 0.764 (−0.059, 0/5) | 0.821 (−0.036) | 0.78 |
| V2 | 0.728 (+0.071 [+0.052, +0.091], 5/0) | 0.778 (−0.045 [−0.075, −0.015], 0/5) | 0.808 (−0.049, 0/5) | 0.80 |

- Both variants partly fix blocked moves and degrade the other classes.
- The 8-step prediction MSE is slightly worse (4/5 seeds, CIs include 0).
- Neither variant adds information: the same blocked examples are reweighted.

## 2. First-bump persistence

At the baseline's first-bump states, head A, fixed states, the planner still chooses forward in:

| condition | H = 1 | H = 4 | H = 8 |
|---|---|---|---|
| V1 | 0.629 [0.552, 0.707] | 0.524 [0.417, 0.631] | 0.386 [0.300, 0.473] |
| V2 | 0.625 [0.555, 0.695] | 0.475 [0.345, 0.605] | 0.413 [0.280, 0.545] |

The baseline is 1.0 by construction.

## 3–4. Closed loop, head A (primary)

| H | baseline | V1 − baseline | V2 − baseline | R-blocked − baseline | R-all − baseline |
|---|---|---|---|---|---|
| 1 | 0.145 | −0.025 [−0.092, +0.042] (2/2) | −0.000 [−0.058, +0.058] (3/2) | −0.010 [−0.033, +0.013] (1/4) | +0.161 [+0.028, +0.294] (5/0) |
| 4 | 0.198 | +0.014 [−0.066, +0.094] (4/1) | −0.028 [−0.088, +0.032] (2/3) | +0.045 [+0.001, +0.089] (5/0) | +0.433 [+0.332, +0.534] (5/0) |
| 8 | 0.129 | +0.009 [−0.059, +0.077] (3/2) | +0.019 [−0.080, +0.118] (3/2) | +0.040 [+0.014, +0.066] (5/0) | +0.727 [+0.532, +0.922] (5/0) |

**Per-seed reference gains (success):**

| H | R-blocked, seeds 0–4 | R-all, seeds 0–4 | blocked share of the R-all gain, seeds 0–4 |
|---|---|---|---|
| 1 | −0.03, −0.01, +0.02, −0.01, −0.02 | +0.265, +0.025, +0.205, +0.240, +0.070 | (R-all gain small in seeds 1 and 4; not meaningful) |
| 4 | +0.10, +0.01, +0.055, +0.04, +0.02 | +0.465, +0.44, +0.52, +0.44, +0.30 | 0.22, 0.02, 0.11, 0.09, 0.07 |
| 8 | +0.05, +0.02, +0.04, +0.07, +0.02 | +0.875, +0.835, +0.795, +0.50, +0.63 | 0.06, 0.02, 0.05, 0.14, 0.03 |

- **Blocked share of the R-all gain** (ratio of seed means): −0.06 (H = 1), 0.10 (H = 4), 0.06 (H = 8).
- **Gap R-all − R-blocked:** +0.171 [+0.037, +0.305] (H = 1), +0.388 [+0.300, +0.476] (H = 4),
  +0.687 [+0.479, +0.895] (H = 8), 5/5 seeds at each.
- **Consistency:** the gap grows with H, and the blocked share stays below 0.25 in every seed
  at H = 4 and 8.

**Failure types (share of episodes):**

| H | condition | wall-bump loop | turning loop |
|---|---|---|---|
| 4 | baseline | 0.382 | 0.395 |
| 4 | R-blocked | 0.149 | **0.565** |
| 4 | R-all | 0.168 | 0.170 |
| 8 | baseline | 0.320 | 0.513 |
| 8 | R-blocked | 0.101 | **0.632** |
| 8 | R-all | 0.052 | 0.068 |

**Head C (secondary):** V1 − baseline −0.075 [−0.121, −0.029] and V2 −0.070 [−0.134, −0.006] at
H = 1 (0/5 seeds each); at H = 4 and 8 the changes are small and negative, with CIs including 0.

## Interpretation

- **The blocked-transition hypothesis was right about the error, but wrong about its
  importance.** The model does mispredict blocked moves, and fixing them removes most wall-bump
  loops. But the same episodes then mostly fail as turning loops: the planner is still trapped
  locally, now by turning in place. The diagnostic's counterfactual (forward stops being chosen
  at 82–96% of first bumps with true dynamics) corrected *all* dynamics, which also fixes what
  the agent does next. That is why it overstated the benefit of a blocked-only fix, as cautioned
  in its own limitations.
- **The dynamics-related gap is dominated by non-blocked errors:**
  - correcting everything gives +0.43 / +0.73 at H = 4 / 8; correcting blocked moves gives
    +0.045 / +0.040;
  - which of valid forward moves, turns or accumulated rollout drift carries the gap is not
    determined here. That is the question of the prepared rollout-attribution analysis
    (`docs/rollout_attribution_spec.md`).
- **At H = 1 even perfect dynamics reaches only 0.31.** This is consistent with the earlier
  finding that H = 1 failures are dominated by value ranking (a one-step lookahead cannot rank
  actions with a value margin of about 0.001).
- **The learned interventions are weaker than R-blocked** and trade other transition classes.
  With an oracle ceiling of +0.04 to +0.045 success, even a perfect learned blocked fix would not
  justify this direction.

## Limitations

- **Privileged references:** R-blocked uses oracle knowledge of *when* a move is blocked; R-all
  uses true future latents. Both are diagnostics, not deployable agents.
- **The R-all gain mixes several fixes:** errors on valid forward moves, turns and drift. Their
  separation is pending (rollout attribution).
- **Unconverged training:** most variant trainings stopped at the epoch cap. A longer budget was
  not tested.
- **Scope:** top-down only; one dynamics architecture; one weight (4) per variant, fixed in
  advance; head A primary; uncorrected secondary comparisons.
- **Retained record:** the earlier score-reproduction tolerance change (1e-4 → 1e-3 after
  observing failures; all 20,953 decisions reproduced exactly) stays in
  `docs/blocked_transition_diagnostic.md` and the research log.
