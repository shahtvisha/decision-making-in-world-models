# V1 failure analysis, with an audit of the intervention experiment

Status: 2026-11-30.
- **Source data:** the completed V1 (blocked-window oversampling) / head A outputs only, while the
  remaining V1/C, V2 and reference evaluations were still running. Nothing running was touched.
- **Analysis:** `scripts/analyze_v1_failure.py`, run single-threaded at the lowest CPU priority.
  It reads the existing outputs and evaluates one-step predictions at bump states. It trains
  nothing and re-runs no planner. Output: `outputs/dynamics_blocked/v1_failure_analysis.json`.
- **Spec:** `docs/dynamics_blocked_spec.md` (pre-registered).

## Part 1: audit of the specification and implementation

Answers come from the code, not the names.

1. **V1** (`dynamics_blocked.conditions.v1_oversample: [4.0, 1.0]`):
   - `train_dynamics(..., blocked_window_weight=4)` samples training windows with a
     `WeightedRandomSampler` (with replacement, seeded generator, epoch size = number of windows);
   - windows containing at least one blocked-forward step get weight 4, others 1;
   - this raises the blocked-window share from 28.8% to 61.9% of sampled windows;
   - the loss is the unchanged K = 4 rollout MSE.
2. **V2** (`v2_stepweight: [1.0, 4.0]`):
   - uniform shuffled sampling, as the baseline;
   - the loss is `weighted_rollout_loss` = mean(w ⊙ (ẑ − z)²) over (batch, K, D), with w = 4 on
     blocked-forward steps and 1 elsewhere;
   - this raises the blocked steps' share of the loss weight from 10.3% to 31.5%.
3. **What distinguishes them:** both add pressure on the **same targets**. For a blocked step the
   target is z_{t+1} = z_t exactly, and the baseline loss already contains it.
   - V1 changes *which windows* are seen (sampling, per window, so the other steps of those
     windows are upweighted too);
   - V2 changes *how much each blocked step counts* (loss, per step).
   - Neither adds new examples or information.
   - **Shared settings:** both select the checkpoint on the **unweighted** validation rollout
     loss (`fit(..., val_loss_fn=rollout_loss)`), with identical architecture (99,648 parameters),
     data, optimizer, epochs cap (300), patience (15) and seed.
   - **Agent-visible detection:** blocked steps are found from the data as "forward action and
     an identical next observation". This matches raw-frame detection exactly (2,012 / 2,012
     training steps).
4. **The two reference agents** (`world_model/evaluation/closed_loop_eval.py`, `planning_experiment.py`):
   - **R-blocked** (`BlockedOracleMPCAgent`, via `blocked_oracle_rollout`):
     - the baseline dynamics' own autoregressive rollout;
     - at every rollout step whose **true** transition (computed from the simulator's true pose
       and `PoseGraph.rollout`) is a valid blocked forward move, the predicted latent is replaced
       by an exact copy of the previous predicted latent;
     - all other steps, including steps *after* a replaced step, use the model's prediction
       from the (copied) latent.
     - Privileged: it knows *when* a move is blocked.
   - **R-all** (`PerfectDynamicsAgent`): every candidate is scored on the encoder's latents of
     the true future states (the latents of the rendered true poses), with z₀ = the latent of
     the true current pose.
   - Both use head A and the learned termination head inside the same `TaskObjective`.
5. **What each establishes:**
   - **R-blocked − baseline:** the planning effect of correcting blocked transitions *alone*
     (perfectly, and with oracle knowledge of where they occur). It is an upper bound for any
     blocked-only fix of this dynamics model.
   - **R-all − baseline:** the planning effect of correcting *all* dynamics errors (the full
     counterfactual of the diagnostic).
   - Their difference separates the blocked-move contribution from all other dynamics errors.
     Neither is a deployable agent.
6. **Pairing:**
   - every condition uses `evaluation_seeds` with 200 episodes, the identical start (layout,
     position, orientation) per episode, and the same horizon, candidates and 60-step cap;
   - the baseline runs are the existing `closed_loop_eval` runs;
   - the retrained baseline checkpoint is bit-identical to the core-suite checkpoint (5/5 seeds),
     and with it the head-A H = 1 run reproduces the existing run action for action (5/5 seeds);
   - the report asserts matched `env_seed` lists for every comparison.
7. **Consistency with the pre-registration:**
   - **Implemented as specified:**
     - the primary outcome is head A closed-loop success at H = 4 and H = 8, seed-level
       t-interval, both required;
     - the mechanism criterion is the blocked decoded-correct rate;
     - first-bump persistence and the wall-bump-cycle share are reported;
     - head C is secondary.
   - **Statistics:** seeds are the replication unit; layout-cluster bootstrap within seed is
     reported separately.
8. **Deviations and caveats found:**
   - **Unconverged training:** most variant trainings (and 3 of 5 baseline trainings, as in the
     core suite) stopped at the 300-epoch cap, not by early stopping. The budget is equal across
     conditions, but some runs were still improving.
   - **CLI override:** a command-line override meant to train only the baseline for seed 0 had no
     effect, since YAML mappings merge rather than replace, so all three conditions were trained.
     Harmless: the same conditions were planned.
   - **Launcher location:** the per-seed evaluation launcher was a scratchpad shell script. The
     exact commands are recorded in the research log and README; no result depends on the script.
   - **Bootstrap labels:** the report's layout-cluster bootstrap first used Python `hash()`
     (salted per process) for cluster labels. It was changed to CRC32 before any results were
     reported, so the intervals are reproducible.
   - No deviation affects the primary comparison.

## Part 2: why V1 does not improve closed-loop success (head A)

Samples: 5 training seeds × 200 matched episodes (63 distinct test layouts) per horizon.
Mechanism metrics use all eligible transitions of the 50 labelled held-out layouts:
- 2,241 blocked, 4,586 clear-forward and 13,808 turn transitions per seed.

Uncertainty is reported at two levels:
- **training seed:** the t-interval over 5 seeds (the replication unit);
- **episodes within a seed:** a layout-cluster bootstrap. This is the precision of that seed's
  estimate only.

### Outcomes

| H | success, baseline → V1 | V1 − baseline (seeds) | per-seed differences [layout-bootstrap 95%] | discounted return |
|---|---|---|---|---|
| 1 | 0.145 → 0.120 | −0.025 [−0.092, +0.042] (2/2) | +0.015 [−0.07, +0.10], **−0.115 [−0.23, −0.03]**, +0.010, 0.000, −0.035 | −0.036 [−0.125, +0.052] |
| 4 | 0.198 → 0.212 | +0.014 [−0.066, +0.094] (4/1) | +0.025, +0.005, **+0.100 [+0.03, +0.17]**, +0.020, −0.080 | +0.019 [−0.088, +0.125] |
| 8 | 0.129 → 0.138 | +0.009 [−0.059, +0.077] (3/2) | +0.060, **+0.040 [+0.01, +0.08]**, +0.045, −0.040, −0.060 | +0.011 [−0.082, +0.103] |

- **The pre-registered primary criterion is not met for V1** at either H = 4 or H = 8.
- **Within single seeds the effects are real but disagree in sign:** one seed is worse at H = 1,
  one better at H = 4, one better at H = 8.
- The seed-level intervals are wide; they do not establish "no effect", they establish **no
  reliable effect**.

### Mechanism, per seed (held-out layouts; nearest-pose decoding)

| seed | blocked: baseline → V1 | clear forward: baseline → V1 | turn: baseline → V1 | first-bump still forward H = 1 / 4 / 8 |
|---|---|---|---|---|
| 0 | 0.772 → 0.857 | 0.963 → 0.955 | 1.000 → 1.000 | 0.60 / 0.66 / 0.41 |
| 1 | 0.598 → 0.637 | 0.707 → 0.648 | 0.802 → 0.766 | 0.55 / 0.49 / 0.38 |
| 2 | 0.636 → 0.699 | 0.864 → 0.824 | 0.901 → 0.872 | 0.61 / 0.49 / 0.46 |
| 3 | 0.678 → 0.773 | 0.883 → 0.833 | 0.968 → 0.970 | 0.68 / 0.55 / 0.41 |
| 4 | 0.598 → 0.642 | 0.699 → **0.560** | 0.611 → **0.496** | 0.71 / 0.43 / 0.27 |

- **Mean differences:** blocked +0.065 [+0.034, +0.096] (5/0); clear forward −0.059
  [−0.120, +0.001] (0/5); turn −0.036 [−0.095, +0.024] (1/4).
- **Latent displacement of blocked predictions** (median per seed, mean over seeds): 1.10 → 0.78
  (V2: 0.80). Seed 0 alone falls from 0.97 to 0.49.
- **8-step prediction MSE:** +0.023 [−0.002, +0.048] (4/1), slightly worse.

### At the planner's actual wall-bump states

Each condition is examined at its **own** bump states (unique states where its planner chose a
blocked forward move; 39–77 per seed and horizon):

| H | share of own bump states whose forward prediction decodes as stationary: baseline / V1 |
|---|---|
| 1 | 0.526 [0.334, 0.719] / **0.646** [0.546, 0.746] |
| 4 | 0.448 [0.348, 0.547] / 0.535 [0.384, 0.686] |
| 8 | 0.513 [0.380, 0.645] / 0.592 [0.479, 0.705] |

**Episode-level outcome transitions, baseline → V1** (summed over 5 seeds; 1,000 episodes per
horizon):

| H | unchanged outcome | wall bump → turning loop | turning loop → wall bump | gained successes | lost successes |
|---|---|---|---|---|---|
| 1 | 507 cycle→same cycle, 67 success→success | 129 | 114 | 53 | 78 |
| 4 | 412, 115 | 142 | 98 | 97 | 83 |
| 8 | 404, 79 | 148 | 171 | 59 | 50 |

- **Wall-bump episode share,** baseline → V1: 0.331 → 0.317 (H = 1), 0.382 → 0.332 (H = 4),
  0.320 → 0.337 (H = 8).
- **Turning-loop share:** 0.502 → 0.531, 0.395 → 0.423, 0.513 → 0.463.

### Which explanation fits

- **A. The fix is too weak: yes.**
  - Blocked decoding improves by only +0.065 on held-out layouts, still far below clear-forward
    accuracy.
  - At V1's own bump states, 35% (H = 1) to 46% (H = 4) of forward predictions still move.
- **B. Other transition classes are damaged: yes, seed-dependent.** Clear forward falls in 5/5
  seeds and turns in 4/5. Seed 4 is the most damaged (turn 0.611 → 0.496, clear 0.699 → 0.560)
  and loses success at H = 4 (−0.080).
- **C. The improvement misses the actual failure states: not supported.** At V1's own bump states
  the stationary rate rises by a similar amount (+0.08 to +0.12) as on held-out layouts.
- **D. Corrected transitions without changing the action ranking: yes, for most remaining bumps.**
  - At about 54–65% of V1's own bump states, the forward prediction *already* decodes as
    stationary, yet the planner still chooses forward.
  - There, the bump is a value-ranking (or termination) error, consistent with the diagnostic:
    about half the H = 1 bumps survive even with true dynamics.
- **E. A different mechanism, too: yes, outcome churn.**
  - V1 changes the outcome of many episodes in both directions; failures are mostly reshuffled
    between wall bumps and turning loops.
  - The planner's trajectory changes wherever any prediction changes, and with value margins as
    small as about 0.001, small dynamics changes flip decisions at unrelated states.
  - The net effect is near zero.

**Summary:**
- V1 fixes blocked predictions only partly (A) and degrades other predictions (B).
- The remaining wall bumps are mostly value-ranking failures with correct predictions (D).
- The changes it does make reshuffle failures rather than remove them (E).
- Together these give no reliable closed-loop gain.
- *Interpretation, not tested:* this pattern (many changed outcomes, near-zero net change)
  suggests that, at this level of value precision, improving the dynamics alone cannot raise
  success much. The near-tied action values let any perturbation re-route failures.

## Limitations

- V1 / head A only. V2 and head C were not yet complete.
- **Correlational:** the outcome-transition counts describe how outcomes change; they do not
  establish why a given episode changed.
- **Privileged readouts:** nearest-pose decoding and Q\* are evaluation-only. Bump states are
  defined by the true transition.
- **Unconverged checkpoints:** most variant checkpoints stopped at the epoch cap.
