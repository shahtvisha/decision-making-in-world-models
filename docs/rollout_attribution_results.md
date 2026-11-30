# Multi-step rollout error attribution: results

Spec (written and reviewed before launch): `docs/rollout_attribution_spec.md`.
Tables: `docs/rollout_attribution_tables.md`. Figures: `docs/rollout_attribution_figures/*.svg`.
Raw outputs (git-ignored): `outputs/rollout_attribution/`.

**Diagnostic only.** Nothing was trained or modified. Every corrected rollout is a privileged
counterfactual built from simulator ground truth. In particular, "fix_all" (perfect dynamics) is an
oracle, **not performance the learned system can achieve**.

## Result

**Pre-registered reading at H = 4 and H = 8: accumulated autoregressive drift dominates.**
- **One-step errors are moderate and do not grow:** teacher-forced pose accuracy stays at about
  0.83–0.84 at every step.
- **Autoregressive accuracy collapses:** from 0.83 at step 1 to **0.24 at step 8**. Accumulation
  costs −0.60 [−0.68, −0.53] in pose accuracy by step 8.
- **Errors do not recover:** once a rollout's decoded pose is wrong, the next step is wrong with
  probability **0.87**, against 0.30 after a correct step.
- **Teacher forcing recovers most of the decision gap:** at the planner's actual decision states,
  removing accumulation restores the perfect-dynamics first action in **61% (H = 4) and 76%
  (H = 8)** of the states where the model disagrees with it.
  - No single transition-class correction reaches 50%: turns 45%, valid forward 37–39%,
    blocked 25–30%.
  - Teacher forcing raises first-action Q\*-optimality by +0.12 (H = 4) and +0.25 (H = 8).
- **In the matched failure episodes** (baseline fails, perfect dynamics succeeds): at the first
  divergent decision, teacher forcing reproduces the perfect-dynamics choice in **68% (H = 4)
  and 80% (H = 8)**, for wall-bump and turning failures alike. The uncorrected model never does.
- **At H = 1 there is no accumulation to remove** (teacher forcing equals the model). The
  one-step errors that matter are **turn transitions**: correcting them recovers 55% of the H = 1
  decision gap and raises optimality by +0.048 [+0.016, +0.080].
- **Single-class corrections can hurt.** At H = 4 and 8, correcting valid-forward steps *lowers*
  first-action optimality (−0.033 and −0.050) even though it recovers about 37% of gap states.
  Adding a true displacement to an already drifted latent fixes some decisions and breaks others.

## Setup

- **Models:** 5 training seeds; per seed the core-suite encoder, `current_K4` dynamics,
  termination head and value head A; the planner's exhaustive candidate sets and objective.
- **Part A:**
  - the same 1,000 eligible start states in every seed (fixed `sample_seed`), from 50 held-out
    test layouts;
  - all 6,561 eight-step candidate sequences per state, so H = 1 / 2 / 4 / 8 are prefixes;
  - about 52M rollout steps per variant per seed.
- **Part B:**
  - the same rollouts scored with the unchanged objective at H = 1 / 2 / 4 / 8;
  - on the Part A states, and on the baseline agent's unique closed-loop decision states
    (655–762 per seed and horizon; H = 1 / 4 / 8 only, since no closed-loop runs exist at
    H = 2).
- **Part C:** the matched episodes of the 200-episode runs where the baseline (head A) fails and
  the perfect-dynamics reference succeeds: 21–59 (H = 1), 65–106 (H = 4) and 101–175 (H = 8)
  episodes per seed.
- **Intervention semantics:**
  - a corrected step uses the **true latent displacement**, ẑ_{k+1} = ẑ_k + (z_{k+1} − z_k),
    and the rollout **continues from the corrected latent**;
  - earlier drift is kept, and the uncorrected model rollout is the baseline;
  - correcting every step gives the true latents (perfect dynamics); correcting blocked steps
    reproduces the earlier blocked-only reference exactly;
  - **teacher forcing** predicts each step from the true latent (one-step errors, no accumulation).
- **Statistics:**
  - training seeds are the replication unit: mean [95% t-CI over 5 seeds];
  - layout-level variation is reported separately (a within-seed layout-cluster bootstrap and the
    spread across layouts);
  - states and sequences are never replications.

## Validation

- **Exact identities (tests):**
  - fix_blocked equals `blocked_oracle_rollout` bit for bit;
  - fix_all equals the true latents;
  - the "model" variant equals the planner's rollout;
  - teacher forcing predicts from the true latent;
  - the float64 nearest-pose decoding equals exact `cdist` decoding.
- **Planner reproduction:** at every decision state, the "model" variant's argmax equals the
  baseline planner's logged action. **0 mismatches** over 3,441 (H = 1), 3,503 (H = 4) and
  3,463 (H = 8) states.
- **Reference reproduction:** fix_all reproduces the perfect-dynamics agent's logged action at
  100% (H = 1) and 98% (H = 4 / 8) of the Part C decisions.
  - The 2% come from float rounding: z + (z_true − z_prev) differs from z_true by about 1e-7,
    which flips near-tied candidates.
- **Tests:** 8 new tests; the full suite passes.

## Results

### Part A: error at every rollout step (held-out layouts)

**Decoded pose accuracy by step k** (class of the true transition at step k):

| | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---|---|---|---|---|---|---|---|
| model, blocked forward | 0.680 | 0.581 | 0.498 | 0.425 | 0.358 | 0.300 | 0.249 | 0.205 |
| model, valid forward | 0.823 | 0.708 | 0.563 | 0.452 | 0.351 | 0.274 | 0.210 | 0.162 |
| model, turn | 0.856 | 0.792 | 0.680 | 0.586 | 0.489 | 0.406 | 0.331 | 0.268 |
| **model, combined** | **0.829** | 0.748 | 0.632 | 0.538 | 0.444 | 0.366 | 0.296 | **0.239** |
| teacher-forced, combined | 0.829 | 0.831 | 0.833 | 0.835 | 0.837 | 0.839 | 0.839 | 0.841 |

- **Model, combined errors along the rollout:**
  - position error (Manhattan cells): 0.10 → 1.96 [1.64, 2.28];
  - orientation error: 0.15 → 0.61;
  - latent error: 1.14 → 3.09.
- **Accumulation (model − teacher-forced):** pose accuracy −0.08 at k = 2, −0.30 at k = 4 and
  −0.60 [−0.68, −0.53] at k = 8; latent error +1.98 at k = 8.
- **Persistence (model):**
  - P(wrong | previous wrong) = 0.868 [0.847, 0.890]; P(wrong | previous right) = 0.296
    [0.123, 0.468];
  - 84% of eight-step sequences contain an error; the first error occurs at step 3.8 on average.
- **First-error class:** turn 0.52, valid forward 0.26, blocked forward 0.22.
- **Consecutive transitions:** accuracy falls with the length of a run of consecutive valid
  forward moves (0.47 after one, 0.25 after five or more). It is flat for runs of turns
  (about 0.55) and of blocked moves (about 0.37).
- **One-step (teacher-forced) accuracy by class:** blocked 0.68, valid forward 0.84, turn 0.87.
  Blocked moves are the worst single transition, but the least frequent.
- **Layout-level variation** (step-8 model accuracy): p10 0.19, median 0.24, p90 0.28 across
  layouts (mean over seeds). Accuracy is uniformly low across layouts, not driven by a few.

### Part B: decision quality under each rollout (the baseline's decision states)

**First action Q\*-optimal** (Δ vs the model, within seed):

| H | model | fix_blocked | fix_valid_forward | fix_turn | teacher-forced | fix_all (oracle) |
|---|---|---|---|---|---|---|
| 1 | 0.664 | +0.011 [+0.003, +0.020] | +0.030 [+0.010, +0.051] | **+0.048 [+0.016, +0.080]** | +0.000 | +0.114 [+0.077, +0.151] |
| 4 | 0.658 | +0.062 [+0.055, +0.069] | −0.033 [−0.085, +0.019] | +0.021 [−0.035, +0.077] | **+0.123 [+0.092, +0.154]** | +0.240 [+0.206, +0.274] |
| 8 | 0.612 | +0.077 [+0.061, +0.093] | −0.050 [−0.117, +0.018] | +0.022 [−0.031, +0.076] | **+0.250 [+0.215, +0.284]** | +0.361 [+0.303, +0.418] |

**Share of the decision gap (model ≠ fix_all) recovered:**

| H | gap share | fix_blocked | fix_valid_forward | fix_turn | teacher-forced |
|---|---|---|---|---|---|
| 1 | 0.331 | 0.111 [0.068, 0.153] | 0.256 [0.178, 0.335] | **0.555 [0.466, 0.644]** | 0.000 |
| 4 | 0.408 | 0.248 [0.197, 0.299] | 0.372 [0.314, 0.430] | 0.453 [0.425, 0.481] | **0.606 [0.549, 0.662]** |
| 8 | 0.473 | 0.299 [0.244, 0.354] | 0.387 [0.340, 0.435] | 0.452 [0.397, 0.508] | **0.765 [0.682, 0.848]** |

- **Regret** follows the same pattern. At H = 8: model 0.0127, teacher-forced 0.0045, fix_all 0.0007.
- **Per seed** (layout-cluster bootstrap, 54–63 layouts): teacher-forced recovery at H = 8 is
  0.87, 0.76, 0.74, 0.76 and 0.69, with every seed's 95% interval above 0.6. At H = 1, the
  turn-fix recovery is 0.48–0.62 in every seed.
- **Held-out states** (not visited by the planner) give the same ordering: teacher-forced recovery
  0.64 (H = 4) and 0.80 (H = 8). At H = 2: teacher-forced 0.39, turn 0.49.

### Part C: the first divergent decision of matched failure episodes

Share reproducing the perfect-dynamics reference's action:

| H | fix_blocked | fix_valid_forward | fix_turn | teacher-forced | by baseline failure type (teacher-forced) |
|---|---|---|---|---|---|
| 1 | 0.050 | 0.428 | **0.532** | 0.000 | – |
| 4 | 0.252 | 0.483 | 0.583 | **0.678** | wall bump 0.66, turning 0.69 |
| 8 | 0.294 | 0.430 | 0.504 | **0.798** | wall bump 0.83, turning 0.79 |

At H = 1, fix_turn reproduces 0.62 of the wall-bump and 0.50 of the turning failures' choices.

## Answers to the questions

- **Where does the remaining dynamics-related gap come from?** At H ≥ 4, mainly from **accumulated
  drift**.
  - One-step errors exist in every class, but are moderate (accuracy 0.68–0.87).
  - The model feeds its own predictions back in, without recovery: about 87% of errors persist to
    the next step.
  - Accuracy after 8 steps is 0.24, against 0.84 without accumulation.
- **Which class is worst?** For one step, blocked forward moves are worst, but they are rare.
  Turns are the most common first error (52%) and the most decision-relevant single class. Long
  runs of valid forward moves degrade fastest.
- **Do the errors change candidate rankings?** Yes. At H = 8 the model's first action agrees with
  perfect dynamics at only 53% of decision states, its sequence-level top-1 at 7%.
- **Which correction gives the largest decision improvement?**
  - At H = 4 and 8, **removing accumulation** (teacher forcing): +0.12 / +0.25 optimality.
  - At H = 1, **correcting turn transitions** (+0.048).
  - Single-class corrections at H ≥ 4 recover parts of the gap but can lower net optimality.
- **Does this explain the blocked-only result?** Yes. A blocked-only fix leaves the drift from all
  other steps in place. That is why it recovers only 6–10% of the perfect-dynamics *closed-loop*
  gain, and 25–30% of the decision gap here.

## What this establishes, and what it does not

**Established (diagnostic, 5 seeds):**
- With the frozen `current_K4` dynamics, multi-step rollout error is dominated by accumulation,
  not by any single transition class.
- Removing the accumulation restores most of the perfect-dynamics decisions at H = 4 / 8,
  including at the failure states of real episodes.

**Not established:**
- That a *learned* model with less drift would gain this much in closed loop. Teacher forcing
  uses the true latent at every step, which no deployable model has.
- How the drift could be reduced: multi-step training, latent re-projection, or a different
  representation. These are hypotheses.
- Closed-loop effects of any counterfactual: Parts A–C are fixed-state analyses.

## Limitations

- **Privileged readouts:** nearest-pose decoding, true transition classes and Q\* are
  evaluation-only.
- **The single-class Δ-correction is an approximation for moving transitions:** a true
  displacement added to a drifted latent. Its occasional negative net effect is partly a property
  of the correction itself.
- **fix_all reproduction:** 98% (not 100%) of the perfect-dynamics agent's Part C choices, from
  float rounding at near-ties.
- **No closed-loop runs at H = 2;** that horizon is held-out states only.
- **Scope:** top-down only; one dynamics model and value head (A).

## Recommended next experiment (exactly one; not implemented)

**Multi-step rollout training length, K = 8 vs K = 4.**
- **Design:** retrain only the dynamics model with the existing K-step rollout loss at K = 8,
  against the existing K = 4 baseline. The architecture, data, budget, encoder, termination,
  value head A, planner and evaluation starts are identical. 5 seeds.
- **Rationale:**
  - the dominant error is accumulation, and the K-step loss is the existing, controlled lever that
    trains the model through its own predictions;
  - the core suite already showed that going from K = 1 to K = 4 shrinks the exploitation gap
    3–20×;
  - K = 8 matches the planning horizon.
- **Primary outcome:** closed-loop success with head A at H = 8 (and H = 4), on the same 200 matched
  episodes.
- **Mechanism checks first:** step-8 pose accuracy, and the teacher-forced vs autoregressive gap.
- **Risk:** one-step accuracy or H = 1 decisions may get worse. The H = 1 turn errors would need a
  separate, value- or turn-focused intervention.
