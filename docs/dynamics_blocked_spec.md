# Targeted dynamics intervention for blocked forward moves: specification

Status: written 2026-11-29, before implementation and before any result (approved).
Motivation: `docs/blocked_transition_diagnostic.md`.
- The frozen `current_K4` dynamics mispredicts blocked forward moves on held-out layouts.
- That error is concentrated at the planner's wall-bump decisions.
- Correcting *all* dynamics predictions would remove 82–96% of first bumps at H ≥ 4, but only
  about half at H = 1.

## Question

Does training pressure on blocked-forward self-transitions fix the prediction error, stop the
planner from selecting forward at those states, and improve closed-loop success? And how much of
the full-dynamics counterfactual effect is due to blocked moves alone?

## Facts that shape the design (measured before design)

- **Blocked moves are already common in training:** 2,012 of 20,049 training transitions (10.0%;
  22% of forward moves), present in 29% of the K = 4 training windows. The model is not short of
  examples; it fails to generalize "wall ahead, so no move" to held-out layouts.
- **For a blocked move the true target is exact:** the frame is unchanged, so z_{t+1} = z_t
  exactly. The existing K-step MSE already asks for ẑ′ = z on those steps. An "explicit
  self-transition objective" therefore has **the same target**, with more weight; it is a
  reweighting, not new information.
- **Blocked moves are identifiable from agent-visible data alone:** forward action and an
  unchanged next observation. In cached features, unchanged frames give identical features;
  this is verified against raw-frame equality (2,012 training transitions).

## Conditions (dynamics only; architecture, encoder, data, optimizer, budget and seeds identical)

| condition | training change | blocked share |
|---|---|---|
| **baseline** | the existing `current_K4`. Retraining it with the same code is checked to reproduce the checkpoint bit for bit | windows 28.8%; loss weight on blocked steps 10.0% |
| **V1, oversampling** | windows that contain at least one blocked-forward step are sampled with weight 4 (with replacement; epoch size unchanged) | about 62% of sampled windows |
| **V2, step weight** | uniform sampling; each blocked-forward *step* in the K-step loss has weight 4, i.e. loss = mean(w ⊙ squared error) | about 31% of the loss weight |

- **Weight 4 is fixed here,** with no tuning on any split.
- **Training:** both variants otherwise use the core-suite dynamics training exactly:
  `train_dynamics`, K = 4, early stopping on the same (unweighted) validation loss, ≤ 300
  epochs, patience 15, `seed_everything(seed)`.
- **The validation loss stays unweighted,** so early stopping does not reward the weighting itself.
- **Outputs:** `outputs/dynamics_blocked/<run>/<condition>/dynamics.pt`. The core suite is not touched.

**Privileged reference agents** (evaluation only; they bound what a dynamics fix can do):
- **R-blocked:** baseline dynamics, but every rollout step whose true transition is a blocked
  forward is replaced by an exact copy of the previous predicted latent. Everything else stays
  the model's prediction. This is the effect of fixing blocked moves *alone*.
- **R-all:** perfect dynamics (the encoded true future observations), the existing
  `PerfectDynamicsAgent`. This is the effect of fixing *all* dynamics.

## Value head: one primary comparison, preselected

- **Primary: head A** (trained on true successor latents). It is independent of the dynamics
  model, so a change of dynamics is not confounded with a head that was fitted to the baseline
  dynamics' errors.
- **Secondary: head C**, reported, not used for the primary claim. B and C were trained on the
  *baseline* model's predictions, so with new dynamics they may mismatch.
- Other combinations are not run.

## Evaluation, in the prescribed order

1. **Blocked-move semantic accuracy** (Stage 1 of the diagnostic, held-out layouts): the
   nearest-pose decoded-correct rate of blocked forward predictions.
   - Also clear forward and turns (to detect regressions), predicted displacement, and per-horizon
     prediction MSE on the held-out test windows (k = 1…8).
2. **First-bump persistence:**
   - at the baseline's first-bump states of head A's closed-loop episodes (fixed states), the
     share at which the planner with the new dynamics still chooses forward;
   - in closed loop, the share of episodes that end in a wall-bump (period-1) cycle.
3. **Closed-loop success at H = 4 and H = 8** (primary), head A, the same 200 episodes per seed.
4. **Closed-loop success at H = 1** (secondary).
- **Also:** return, timeout, cycle types; head C; R-blocked and R-all.

## Pre-registered criteria

- **Mechanism (necessary):** V − baseline blocked decoded-correct rate > 0, with the seed-level
  95% CI excluding 0. Without this the intervention did not fix the error, and its closed-loop
  result is not attributed to blocked moves.
- **Primary outcome:** V − baseline closed-loop success with head A at H = 4 and at H = 8,
  seed-level 95% CI. "Improves" requires a CI excluding 0 at both horizons. V1 and V2 are two
  pre-specified comparisons, and both are reported.
- **Secondary:** H = 1; head C; V1 vs V2.
- **Attribution:**
  - R-blocked − baseline is the upper bound of a perfect blocked-only fix; R-all − baseline is
    the upper bound of a perfect dynamics fix.
  - The share of the R-all gain obtained by R-blocked tells how much of the counterfactual
    effect is blocked moves.
- **Statistics:**
  - seeds are the replication unit (n = 5), with paired within-seed episode differences;
  - mean [95% t-CI over seeds], plus layout-cluster bootstrap intervals within seed;
  - no significance claims from uncorrected comparisons beyond the pre-registered ones.

## Caveats stated in advance

- **Neither variant adds information.** If held-out blocked accuracy does not improve, the
  likely remedy is *new*, diverse blocked examples (more layouts or poses facing walls), which
  is a different data intervention.
- **Possible regressions:** reweighting can trade accuracy on other transitions for blocked ones.
  Clear-forward and turn accuracy and per-horizon MSE are monitored for that.
- **H = 1 is limited:** the diagnostic found about half of the H = 1 bumps, and all turning
  loops, to be value-ranking errors that a dynamics fix cannot reach.
- **Retained records:** the earlier score-reproduction tolerance change (1e-4 → 1e-3, after
  failures, with all decisions reproduced exactly) remains recorded in
  `docs/blocked_transition_diagnostic.md` and the research log. The same decision-reproduction
  check (exact) is used here.
