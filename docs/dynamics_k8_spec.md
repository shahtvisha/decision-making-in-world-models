# K = 8 vs K = 4 multi-step rollout training of the dynamics model: specification

Written and fixed **before** any K = 8 model was trained. Motivation:
`docs/rollout_attribution_results.md` (accumulated autoregressive drift dominates the
model-vs-perfect-dynamics decision gap at H = 4 / 8).

## Question and hypothesis

- **Question:** does training the dynamics model through 8 of its own predictions (rollout loss
  horizon K = 8) instead of 4 reduce accumulated drift, and does that improve closed-loop
  decisions at long planning horizons?
- **Hypothesis (not established):** K = 8 reduces step-8 decoded pose error and improves
  closed-loop success at H = 8 (and H = 4) with value head A. It may cost one-step accuracy and
  H = 1 performance.

## The single change

Only the rollout-loss horizon changes: `training.dynamics.rollout_steps` 4 → 8. The loss is the
existing `rollout_loss` (mean squared latent error over the K autoregressive steps).

| Component | Requirement |
|---|---|
| Encoder | frozen, the seed's core-suite encoder (cached features) |
| Termination head | frozen, unchanged |
| Value head | A (`outputs/value_predicted/<run>/A/value.pt`), frozen |
| Planner | unchanged (exhaustive receding-horizon MPC, same objective) |
| Training seeds | the same 5 (0–4) |
| Training data | the same dataset (`core_s9n2_topdown_mixed_v2`) and splits |
| Architecture | the same MLP dynamics, [256, 256], residual |
| Initialization | identical to K = 4: `seed_everything(seed)` then `build_dynamics` (the procedure that reproduces the core `current_K4` checkpoint bit for bit). The initial-weight hash is recorded and must equal the K = 4 one. |
| Optimizer | Adam, lr 1e-3, weight decay 0, batch size 256 |
| Evaluation | the same 200 paired closed-loop episodes per seed (50 held-out layouts), H = 1 / 4 / 8 |

**Baseline:** the existing K = 4 checkpoints (`outputs/core/<run>/models/current_K4`) and their
existing closed-loop runs (`outputs/closed_loop_eval/<run>/A`), unchanged.

## Training budget: matched optimizer updates

K = 8 has fewer windows per pass over the data (14,963 vs 17,820; 59 vs 70 batches of 256), so
"same epochs" would mean fewer updates. For the primary controlled comparison the budget is
matched **in optimizer updates**:

- **One training "epoch" = 70 updates** (the K = 4 count per epoch), drawn by cycling through
  successive reshuffled passes over the K = 8 windows (seeded generator, as before).
- The early-stopping rule is therefore identical in update units: validation after every 70
  updates, patience 15, minimum relative improvement 0.1%, cap 300 epochs = 21,000 updates,
  restore the parameters with the lowest validation loss.
- **Validation objective:** the model's own training objective, the unweighted rollout loss on
  K = 8 validation windows. (Changing K necessarily changes the selection objective too; this is
  part of the intervention.) Both models' validation losses on K = 4 *and* K = 8 windows are
  reported for comparison.
- **Reported separately:** updates actually used, epochs run, convergence, wall-clock time and
  compute (K = 8 does about twice the dynamics forward/backward work per update).
- Three of five K = 4 baseline seeds hit the 300-epoch cap. K = 8 gets the same cap; it is not
  extended if it also hits it.

**Validation of the code path:** the same script with K = 4 must reproduce the core-suite
`current_K4` checkpoint bit for bit (every seed) before the K = 8 model is used. With K = 4, one
"epoch" of 70 updates is exactly one pass, so the new loop reduces to the old one.

## Outcomes, in a fixed hierarchy (all with value head A)

1. **Primary:** closed-loop success at **H = 8**, K8 − K4, paired episodes.
2. **Secondary:** closed-loop success at **H = 4**.
3. **Mechanism checks** (held-out layouts, the rollout-attribution Part A states and procedure,
   same 1,000 states):
   - step-8 decoded pose accuracy of the autoregressive rollout;
   - autoregressive error accumulation: pose accuracy by step k = 1…8, and the accumulation gap
     (teacher-forced − autoregressive pose accuracy at step 8);
   - teacher-forced gap on held-out decisions (share of model ≠ perfect-dynamics first actions).
4. **Guardrail:** **H = 1** closed-loop success; step-1 decoded pose accuracy (one-step
   prediction); H = 1 held-out first-action optimality.

Also reported, not used for claims: return, timeout, wall-bump and turning-loop rates;
per-step latent error.

## Pre-registered criteria

Seeds are the replication unit (n = 5). Each seed's difference is a paired mean over the same
200 episodes; uncertainty is the 95% t-CI over the 5 seed differences. Layout-cluster bootstrap
intervals within seed are reported per seed. Thousands of episodes are not treated as
independent training runs.

- **Primary met:** K8 − K4 H = 8 success, seed-level 95% CI lower bound > 0.
- **Secondary met:** the same rule at H = 4.
- **Mechanism improved:** K8 − K4 step-8 autoregressive pose accuracy, CI lower bound > 0.
- **Guardrail violated:** K8 − K4 H = 1 success with CI upper bound < 0, or step-1 pose
  accuracy with CI upper bound < 0. A violation is reported alongside any primary result.

## Reading, fixed in advance

- **A. Primary met and mechanism improved:** supports "training on longer self-generated
  rollouts improves long-horizon decisions" in this setting.
- **B. Mechanism improved, primary not met:** reducing accumulated prediction error is not
  sufficient by itself; value estimation or action ranking remains a bottleneck.
- **C. Neither improves, or performance is damaged:** extending the rollout-loss horizon is not
  an effective remedy here; next questions are optimization difficulty, error compounding during
  training, or representation limits, not a longer horizon.
- **Primary met without mechanism improvement:** the gain is not attributed to reduced drift.

## Boundaries

- No other hyperparameter, loss weighting, architecture or budget is changed, before or after
  seeing results. If K = 8 fails, the result is preserved and any next intervention is designed
  and specified separately.
- No QRL, HIQL, Value-Guided JEPA or architecture change.
- The perfect-dynamics and teacher-forced quantities are privileged diagnostics, not achievable
  targets.
- Privileged simulator state is used only by the evaluator.

## Deliverables

- `scripts/train_dynamics_k8.py` (K4 reproduction check + K8, per seed), outputs
  `outputs/dynamics_k8/<run>/{k4_check,k8}/`;
- closed-loop runs (existing `run_closed_loop_eval --dynamics-checkpoint`), head A, H = 1 / 4 / 8;
- mechanism runs (existing `run_rollout_attribution`, held-out parts, with the K = 8 checkpoint);
- `scripts/report_dynamics_k8.py` → `outputs/dynamics_k8/{summary.json, tables.md, figures/}`;
- `docs/dynamics_k8_results.md`, research-log entry, tests.

## Expected runtime (CPU, single-threaded)

About 2–4 min training per seed and condition, about 10–15 min closed loop per seed, and about
the earlier per-seed rollout-attribution time for the held-out mechanism parts.
