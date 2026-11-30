# Multi-step rollout error attribution: specification (prepared, NOT launched)

Status: written 2026-11-30, while the last V2 / reference runs were finishing. **Do not launch until
the full reference results have been reviewed.** Nothing is trained, and the planner is unchanged.

## Motivation

- In seed 0 (preliminary), correcting only blocked-forward transitions (R-blocked) gives a small
  part of the improvement obtained by correcting all dynamics (R-all): H = 8 success
  0.090 → 0.140 vs 0.965.
- R-all is an **oracle diagnostic** (true future latents). It is **not** achievable by the learned
  system and is not described as such anywhere.
- The question is *which* dynamics errors make up the remaining gap:
  - valid forward moves;
  - turns;
  - autoregressive accumulation (drift), where small one-step errors compound because the model
    predicts from its own predictions.

## Frozen

Per training seed (5), the existing models:
- encoder;
- `current_K4` dynamics (baseline);
- termination head;
- value head A (the primary head of the intervention experiment);
- the planner's candidate enumeration and `TaskObjective`.

Also the held-out test layouts, and the closed-loop outputs of `closed_loop_eval` (baseline,
head A) and `dynamics_blocked` (R-blocked, R-all).

## Rollout variants (one function, exact by construction)

For a start state s₀ (latent z₀) and an action sequence a₀..a_{H−1}, the true poses come from
`PoseGraph.rollout` and the true latents z_k are the encodings of the rendered true poses. The
model rollout is ẑ_{k+1} = f(ẑ_k, a_k). Variants, each a **displacement correction** on a set C of
transition classes (classes are those of the *true* transition at step k):

| variant | rule at step k | meaning |
|---|---|---|
| model | ẑ_{k+1} = f(ẑ_k, a_k) | the deployed rollout |
| Δ-blocked | if blocked: ẑ_{k+1} = ẑ_k + (z_{k+1} − z_k) = ẑ_k | **identical to R-blocked** (test) |
| Δ-forward | if valid forward: ẑ_{k+1} = ẑ_k + (z_{k+1} − z_k) | perfect valid-forward steps, drift kept |
| Δ-turn | if turn: ẑ_{k+1} = ẑ_k + (z_{k+1} − z_k) | perfect turning steps, drift kept |
| Δ-all | every step corrected | ẑ_k = z_k: **identical to R-all** (test) |
| teacher-forced | ẑ_{k+1} = f(z_k, a_k) (from the *true* latent) | one-step errors only, no accumulation |

- Steps after termination are frozen, as in the planner.
- The Δ-variants keep accumulated error from earlier steps, so they isolate *transition-class*
  errors. Teacher forcing isolates *accumulation*. Comparing them separates the two.

## Part A: rollout semantics on held-out layouts

- **States:** a fixed, seeded sample of 1,000 eligible start states per seed, drawn uniformly over
  the 50 labelled held-out layouts (or all of them if fewer; about 6.9k eligible).
- **Sequences:** all 3^8 = 6,561 candidate sequences of the H = 8 planner. Steps 1..k of these give
  every H ≤ 8, so H = 1 / 2 / 4 / 8 are prefixes and the per-step error at step k is
  H-independent.
- **Per step k = 1..8, for the model and teacher-forced rollouts:**
  1. latent error ‖ẑ_k − z_k‖;
  2. **semantic pose accuracy:** the nearest-pose decoding of ẑ_k within the layout equals the
     true pose;
  3. **position error:** the Manhattan distance in cells between the decoded and the true cell;
  4. **orientation error:** decoded direction ≠ true direction;
  5. **by transition class** of step k: blocked forward, valid forward, turn.
- **Accumulation:**
  - autoregressive − teacher-forced error at each step k;
  - P(pose wrong at k | wrong at k−1) vs P(pose wrong at k | correct at k−1): persistence and
    recovery of errors;
  - the class of the transition at which a rollout's decoded pose *first* becomes wrong
    (first-error attribution);
  - error as a function of the number of consecutive transitions of each class.

## Part B: do the errors change candidate rankings?

For H ∈ {1, 2, 4, 8} and each rollout variant, score all 3^H candidates with the unchanged
objective J = R̂ + γ^H Â V̂_A(ẑ_H), with learned termination on the variant's latents.

**Reported per variant:**
- agreement of the argmax first action with R-all's first action (Δ-all);
- Q\*-optimality of the argmax first action;
- Spearman correlation of the three first-action values with those of R-all;
- the sequence-level top-1 agreement with R-all.

**State sets:**
1. the Part A held-out states;
2. **closed-loop decision states:** the unique states the baseline agent (head A) visited in its
   200-episode runs at each H, which include the failure states.

**Attribution of the decision gap:** at states where the model's choice differs from R-all's, the
share that each single-class correction (Δ-blocked, Δ-forward, Δ-turn) or teacher forcing brings
back to R-all's choice. Shares need not sum to 1 (interactions are reported).

## Part C: connection to the closed-loop failures

- **Matched episodes** (same start): baseline (head A) fails and R-all succeeds. At the first
  divergence step (where the actions differ), report:
  - which variants reproduce R-all's choice;
  - the true transition classes along the model's selected sequence;
  - whether the model's decoded rollout of that sequence is wrong, and at which step and class
    it first goes wrong.
- **Wall-bump vs turning-loop failures:** the same, split by the failure type of the baseline
  episode.
- **Representative examples:** a fixed rule (the first 3 matched episodes per seed and H in
  evaluation order) gives step tables: decoded predicted vs true pose for the selected sequence,
  and first-action values under each variant.

## Reference attribution (computed from the existing runs when all seeds finish; analysis only)

- **Per seed and H:**
  - R-blocked − baseline and R-all − baseline success (paired over the 200 episodes, with
    layout-cluster bootstrap);
  - the ratio of seed means (R-blocked gain) / (R-all gain).
- **Across seeds:** mean [95% t-CI].
- **Gap consistency:** the gap (R-all − R-blocked) at H = 1 / 4 / 8.
- **The hypothesis "non-blocked transition errors dominate the remaining dynamics-related gap"**
  is supported if R-blocked's share of the R-all gain is below 0.5 at H = 4 and 8, with the
  R-all − R-blocked difference CI excluding 0 at both.

## Pre-registered reading (for Parts A–C)

- **Accumulation dominates if:**
  - teacher forcing recovers most of R-all's decisions at H = 4 / 8 (≥ 50% of the decision gap);
  - P(wrong at k | wrong at k−1) ≫ P(wrong at k | correct at k−1);
  - single-class Δ-corrections each recover little.
- **A transition class dominates if** its single Δ-correction recovers ≥ 50% of the decision gap
  and is the most common first-error class.
- **Otherwise:** mixed, reported as fractions.
- **No causal claim about closed-loop success is made** from Parts A–C. Per-class closed-loop
  oracle agents (Δ-forward, Δ-turn) would be a separate, optional stage after review.

## Code plan (following the existing architecture)

- **`world_model/evaluation/rollout_attribution.py`** (evaluation-only; privileged):
  - `corrected_rollout(dynamics, z0, candidates, graph, start, latents, classes, teacher_forced=False)`
    returns (N, H, D) for any class set; shares the class logic with `blocked_transition`;
  - `step_semantics(z_hat, true_poses, latents, graph)`: decoded pose, position and orientation
    errors (reuses `nearest_pose`);
  - `persistence_stats(wrong: (N, H) bool)`: conditional error probabilities, first-error step and
    class;
  - `decision_under_variants(...)`: scoring with `objective_parts`, first-action values and
    agreement metrics.
- **`scripts/run_rollout_attribution.py`:** per seed; Parts A–C; writes
  `outputs/rollout_attribution/<run>/`.
- **`scripts/report_rollout_attribution.py`:** across seeds; tables, figures, the reference
  attribution and the pre-registered reading.
- **Tests (`tests/integration/test_rollout_attribution.py`):**
  - Δ-blocked equals `blocked_oracle_rollout` exactly;
  - Δ-all equals the true latents (and R-all's scores) exactly;
  - teacher-forced step 1 equals the model's step 1;
  - with a perfect lookup dynamics, every variant equals the truth and every error is 0;
  - persistence statistics on synthetic error masks;
  - the decoding metrics on a toy layout.

## Expected runtime (CPU; no GPU is used or needed)

Profiled earlier: an H = 8 rollout of 6,561 candidates takes about 15 ms single-threaded.

- **Part A:**
  - per state: model plus teacher-forced rollouts (2 × 15 ms), plus nearest-pose decoding of
    2 × 52k latents against about 150 poses (about 20 ms);
  - 1,000 states take about 1 min per seed.
- **Part B:**
  - 6 variants × 4 horizons (dominated by H = 8, about 6 × 20 ms per state);
  - 1,000 held-out states plus about 300–500 unique closed-loop decision states per H;
  - about 5–10 min per seed.
- **Part C:** seconds; it reads existing outputs and reuses Part B scoring.
- **Total:** about 10–15 min per seed; about 15–20 min wall-clock for 5 seeds in parallel on the
  10-core CPU, once the current runs have finished.
- **Memory:** under 2 GB per process.
- **Optional later stage:** closed-loop Δ-forward and Δ-turn oracle agents (head A, 200 episodes,
  H = 1 / 4 / 8): about 1.5–2 h, like the R-blocked runs.
