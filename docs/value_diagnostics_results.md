# Value diagnostics on planner-visited states: results

Spec: `docs/value_diagnostics_spec.md`. Per-seed tables: `docs/value_diagnostics_tables.md`.
Figures: `docs/value_diagnostics_figures/*.svg` (line charts). The combined page and the seed-0 predicted-vs-actual scatter are in `outputs/value_diagnostics/figures/index.html`.
Raw outputs (git-ignored): `outputs/value_diagnostics/topdown_seed{0..4}/`.

**Setup:**
- top-down observations, `current_K4` dynamics, base encoder/heads of core-suite seeds 0–4;
- the 30 held-out evaluation episodes, H ∈ {1, 4, 8};
- nothing was trained or collected.

**Statistics:**
- Numbers are mean [95% Student-t CI] over the 5 training seeds. Each seed
  contributes one number per metric.
- Paired tests are one-sample t-tests on within-seed differences, n = 5,
  uncorrected.

## Implementation and validation

- **Reproduction.** For every seed and horizon (15 runs), the re-run of
  the deployable agent reproduces the logged per-step regret, top-1
  agreement and exploitation gap exactly.
- **Encoder consistency.**
  - The real latent of each visited state equals the agent's own encoding (≤ 1e-4).
  - The stored validation features equal a re-encoding of the raw frames.
- **Score recompute.** The planner's scores are reproduced by the split
  J = R̂ + γ^H Â_H V̂ (relative difference ≤ 1e-4).
- **Labels.** Expert validation labels equal V\* (|Δ| ≤ 1e-9; the audit result holds in every seed).
- **Oracle check.** The argmax of G_sim is Q\*-optimal at every step (asserted).
- **Independent cross-check.** At H = 1, candidates are single actions.
  "Sequence ranking with real latents, smallest gap bin" therefore must equal
  "per-visit successor ranking, |Δd| = 1". The two are computed by different
  code and agree exactly in all 5 seeds.
- **No privileged inputs (integration test).** Every value-head input during
  a diagnostic run is either an encoding of a rendered observation or a
  latent predicted by the dynamics model.
- **Deviations from the spec,** recorded there:
  - per-candidate detail uses a 128-candidate subset instead of 512 (storage);
  - successor ranking on B is also reported per unique state.

## Findings

### 1. Value accuracy differs across the three distributions

| distribution | MAE | bias | n per seed |
|---|---|---|---|
| A expert validation | 0.044 [0.041, 0.047] | +0.001 [−0.004, +0.006] | 1,121 |
| B visited, H = 8, per unique state | 0.057 [0.050, 0.064] | (per visit) +0.025 [+0.012, +0.039] | ~119 unique / ~1,500 visits |
| B visited, H = 8, per visit | 0.067 [0.057, 0.077] | | |
| C predicted ẑ_H, H = 8 | 0.080 [0.067, 0.092] | +0.010 [−0.012, +0.032] | 128-candidate subset per step |

- **B − A (per unique state)** is +0.013 to +0.016 MAE at every H (p ≤ 0.012).
  - About half of this comes from the planner visiting more states far from
    the goal: weighting A's error-by-distance by B's distance distribution
    predicts 0.051 at H = 8, against an observed 0.057.
  - At equal distance to the goal, A and B errors are similar up to d ≈ 12
    (figure "MAE by steps-to-goal").
- **On visited states the head overestimates** (bias +0.025 to +0.056
  per visit), and more so per visit than per unique state. Oscillating
  episodes revisit exactly the states whose value is overestimated.
  - **Hypothesis:** this is an optimizer's-curse effect. The planner is
    drawn to states the head overvalues.
- **Calibration is compressed.** The slope of V̂ on V\* is **0.71 on A and
  0.50 on B** (mean over seeds). Beyond d ≈ 9, V̂ flattens at about 0.8,
  while V\* falls to about 0.63 at d = 20 (calibration figure).
  - Consequence: true one-step differences of about 0.02 appear as about 0.01,
    well below the head's error.
- **C: errors along imagined rollouts.**
  - The error grows mildly with rollout step k: MAE 0.068 → 0.080 from k = 1 to 8, at H = 8.
  - The signed bias is small and shrinks with k.

**Decomposition at k = H,** over all candidates (V̂(ẑ_H) − V\*(s_H) = input shift + real-state error):

| H | \|input shift\| | \|real-state error\| | shift (signed) | real-state (signed) | Spearman(\|shift\|, latent MSE) |
|---|---|---|---|---|---|
| 1 | 0.018 | 0.068 | −0.003 | +0.032 | 0.35 |
| 4 | 0.034 | 0.065 | −0.006 | +0.023 | 0.38 |
| 8 | 0.049 | 0.065 | −0.009 | +0.018 | 0.33 |

- **Real-state error** is the larger term at every horizon and roughly constant.
- **Input shift** grows with H, and at H = 8 it is about three quarters of
  the real-state error. It is noise-like (signed mean ≈ 0) and only
  moderately related to the latent prediction error (Spearman 0.33–0.38).
  - Part of it is therefore the head's sensitivity to small representation
    differences, not dynamics error alone.

### 2. Local ranking is weak even on the head's own validation states

- **Successor-state ranking** (pairwise, ties excluded):
  - **On A (expert validation states):**
    - 0.66 [0.61, 0.72] at |Δd| = 1 (≈ 0.02 apart);
    - 0.72 at |Δd| = 2;
    - 0.67 at |Δd| ≥ 3.
  - **On B, per unique state:** 0.57–0.61 at |Δd| = 1, i.e. near chance for one-step differences.
  - **On B per visit at H = 1:** 0.43 [0.28, 0.58], below chance. That is
    the oscillation states again.
- **Candidate-sequence ranking against G_sim** (pairwise accuracy):

  | H | J_model | J_realV | J_V\*believed | J_V\*actual |
  |---|---|---|---|---|
  | 4 | 0.60 | 0.63 | 0.76 | 0.99 |
  | 8 | 0.57 | 0.64 | 0.60 | 0.97 |

  - In the smallest gap bin (|ΔG| < 0.02), J_model is at 0.55 (H = 4) and
    0.52 (H = 8): roughly every other close pair is reversed.
- **Sequence-level top-1** (the argmax is a G_sim-optimal sequence):
  J_model achieves it in only **0.07 (H = 4) and 0.04 (H = 8)** of steps;
  J_V\*actual in 0.96 and 0.76.

### 3. Coverage

- **Labels:** 5,525 labelled training states (27.6% of transitions).
- **Feature-space support:** planner-visited states lie outside it at
  about the same rate as the expert validation states (B per unique 5–8%,
  against 5% for A by construction). Predicted ẑ_H lie outside it at 2–7%.
- **Where support matters, it is rare.** Outside support, B's MAE is
  roughly 0.10, against 0.063–0.072 inside, but these states are only 5–8%
  of the visited set.
- **Revisits:** the planner visits about 100–130 unique states per 30
  episodes, and 94–96% of its visits go to states it sees 5 or more times.
- **Distance to goal:** labelled states concentrate near the goal, while
  visited states spread out to d ≈ 20. The coverage that matters is
  therefore *distance-to-goal* coverage (thin labels at large d, where
  calibration is compressed), not novelty in feature space.

### 4. Decision-level decomposition (predicted termination held fixed)

**Fraction of steps whose argmax first action is Q\*-optimal:**

| H | J_model | J_realV (fix input) | J_V\*believed (fix value at believed state) | J_V\*actual (fix both) |
|---|---|---|---|---|
| 1 | 0.31 | 0.38 | 0.96 | 1.00 |
| 4 | 0.36 | 0.69 | 0.65 | 0.97 |
| 8 | 0.34 | 0.65 | 0.61 | 0.86 |

**Sequential attribution** of suboptimal executed actions (input shift → real-state value → termination/reward):

| H | input shift | real-state value | termination/reward |
|---|---|---|---|
| 1 | 0.21 [0.10, 0.32] | 0.79 [0.68, 0.90] | 0.00 |
| 4 | 0.65 [0.56, 0.75] | 0.34 [0.25, 0.43] | 0.01 |
| 8 | 0.60 [0.50, 0.70] | 0.27 [0.19, 0.35] | 0.13 [0.04, 0.22] |

- **The order of the chain matters at H ≥ 4.** The single-replacement columns
  of the first table are order-free. Fixing *either* the input (0.69/0.65)
  *or* the value at the believed state (0.65/0.61) recovers a similar amount.
  The chain gives the credit to input shift only because it comes first.
  The order-free reading is that **both errors contribute comparably at
  H ≥ 4, and fixing both is needed** (0.97/0.86).
- **At H = 1 the order does not matter:** value approximation dominates
  (0.96 vs. 0.38).
- **Termination** is a minor but growing source of error:
  - survival Brier 0.0001 / 0.006 / 0.016 at H = 1 / 4 / 8;
  - it accounts for 13% of suboptimal steps at H = 8;
  - J_V\*actual is not 1.0 at H = 8 (0.86) for this reason.

### 5. Failed vs. successful episodes

- **Failures** (about 24 of 30 per seed): the model's candidate almost never
  coincides with the J_V\*actual choice (0.01–0.04 at H ≥ 4, against
  0.54–0.74 in successes).
- **Error growth along the selected sequence:** in failures, the value error
  grows along the imagined rollout of the selected sequence (slope +0.014
  per step at H = 4, +0.016 at H = 8, with all 5 seeds positive). In
  successes it is flat or negative.
  - **Hypothesis:** the planner selects sequences whose imagined values drift upward.
- **Support:** failures visit slightly more out-of-support states than
  successes (about 8% vs. about 0%), but the effect is small and varies
  across seeds.
- **Examples:** representative validated episodes are in
  `outputs/core/topdown_seed0/models/current_K4/inspection/H{1,4,8}/index.html`.
  They were selected by the fixed rule and all consistency checks passed.

## Recommendation

**Ranking by strength of evidence:**

1. **Local ranking: strongest evidence.** It is the dominant cause at
   H = 1 (79% of suboptimal steps; fixing the value at the believed state
   recovers 0.96 optimal first actions vs. 0.38 when fixing the input).
   It contributes comparably to input shift at H ≥ 4.
   - Successor ranking is only 0.66 on the head's own validation states at
     |Δd| = 1.
   - Calibration is compressed (slope 0.50–0.71), so one-step value
     differences are halved.
   - The labels are exact, so this is an approximation and generalization
     problem of the head on these features.
   - Consistent with this, the earlier probes found goal-relative position
     only weakly linearly decodable from top-down features (R² 0.06–0.16).
2. **Input distribution shift: real, H-dependent, second.** It is
   negligible at H = 1 and comparable to value error at H ≥ 4. It is
   noise-like, not biased, and only moderately tied to latent prediction
   error.
3. **Coverage: weakest, in its feature-space form.** Visited states are in
   support at the expert-validation rate. What does matter is the
   *distance-to-goal* mix: labels are thin far from the goal, where the head
   is most compressed. This accounts for about half of the B − A gap.

**Next intervention to test (not implemented; needs approval):**
- **Main arm:** a value-learning change aimed at local ranking that uses
  only the existing data. Add a pairwise ranking term on *consecutive states
  of expert segments* (their V\* differ by exactly one step) to the MSE
  loss. Keep the architecture, features and labels.
  - Success criterion: |Δd| = 1 successor ranking and first-action
    optimality with J_realV improve on planner-visited states. MSE alone does not count.
- **Second arm** (for H ≥ 4): train the head additionally on dynamics-predicted
  latents, labelled with the V\* of the actual reached state, which is
  available from the expert trajectories.
- **Alternative:** the A error itself (0.044 on held-out layouts) points
  to generalization across layouts. The deferred data-scaling experiment
  tests that directly.

## Limitations

- **Scope:** top-down only, one dynamics condition (`current_K4`), 5 seeds,
  30 episodes per seed, uncorrected tests.
- **Support criterion:** the nearest-labelled-latent distance is one choice
  of support measure.
- **Counterfactuals are per-step:** they do not show downstream consequences.
- **Order dependence:** the sequential attribution depends on the order;
  read it together with the order-free single replacements.
- **The believed-state counterfactual** depends on nearest-pose retrieval,
  which is unambiguous in top-down but would not be in egocentric.
