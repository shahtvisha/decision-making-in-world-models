# Next experiment: decision memo and plan

Status: drafted 2026-11-29 **while V2 and the reference agents were still running**. The branch
rules below were written before those results were seen. The selected branch is recorded at the
end, together with the results that triggered it.

## Decision branches (fixed before the V2 / reference results)

Definitions:
- Δ means a seed-level mean [95% t-CI] with head A, 200 matched episodes per seed.
- **R-blocked:** baseline dynamics with blocked-forward steps replaced exactly.
- **R-all:** perfect dynamics.
- "Substantial" means Δ success ≥ +0.05 with the CI excluding 0.

| observed | interpretation | next step |
|---|---|---|
| V2 improves blocked decoding **and** H = 4 / 8 success (pre-registered criterion met) | the targeted fix works | confirmatory evaluation of V2: a new evaluation-episode permutation, the same 5 seeds, the same primary outcome |
| V2 improves blocked decoding but **not** success | blocked moves are not the binding error at the planner's decisions | identify the dominant remaining error with the references: R-blocked vs R-all vs baseline at H = 1 / 4 / 8 |
| V2 harms clear-forward or turn transitions (as V1 did) | reweighting trades classes | transition-class-balanced training **with new diverse blocked examples**, not reweighting of the same ones |
| **R-blocked substantial** at H = 4 / 8 | blocked errors matter causally; the learned fix is too weak | quantify the gap (R-blocked − V); next is a stronger *learned* blocked fix (diverse new blocked data on training layouts, class-balanced) |
| **R-blocked not substantial** at H = 4 / 8 (while R-all is) | blocked-only correction is not what drives the counterfactual | the full-dynamics counterfactual effect comes from other transitions (multi-step drift); reassess, and test value robustness to multi-step predictions |
| R-blocked and R-all both small at H = 1 | value ranking dominates at H = 1 | a value-head experiment on frozen latents (below) |

## Recommended next experiment (default; independent of the dynamics branch)

The H = 1 failures are the clearest open problem:
- about half of the wall bumps persist with correct dynamics (blocked-transition diagnostic);
- all turning loops occur with correct predictions and value margins near 0.001.

These are **value-ranking errors at the action level**, the failure that HIQL's signal-to-noise
argument and QRL's local structure address. This experiment needs no change to the encoder,
dynamics, termination or planner.

### Hypothesis

A value head trained with the **QRL quasimetric objective** on the frozen latents, using all
agent-visible transitions of the training data, ranks one-step successors better than head A.
QRL uses local consistency d(s, s′) ≤ step cost plus global separation, and needs no V\* labels.
This holds in particular for "stay" (blocked) vs "turn" and for turning choices, and the better
ranking improves H = 1 closed-loop success.

### Single primary comparison

**Q (quasimetric head) vs A (MSE head on true successor latents)**, both on the same frozen
latents; closed-loop success at H = 1, head swapped into the same planner.
- **Asymmetry:** A uses privileged V\* labels on start states; Q uses only transitions and
  hindsight goals. That is a deliberate asymmetry in Q's disfavour, reported as such.

### Frozen

- encoder (conv-AE, 64-d) and dynamics (`current_K4`);
- termination head;
- planner (exhaustive MPC, J = R̂ + γ^H Â V̂(ẑ_H));
- task and reward;
- data splits; the evaluation starts (the 200-episode permutation of `closed_loop_eval`);
- the A / B / C heads (for reference).

### Training

- **Data:** all train-split transitions (expert and random-walk, about 20k), encoded with each
  seed's frozen encoder. Validation transitions are used for early stopping and λ dynamics only.
- **Model:** an IQE quasimetric head on the 64-d latent (an MLP projector to an IQE latent, then
  an IQE distance), at a parameter count matched to head A's capacity (or reported).
- **Objective (QRL, Wang et al. 2023, Eq. 12):**
  min_θ max_{λ≥0} −E_{s,g}[φ(d_θ(s, g))] + λ(E_{(s,s′)}[relu(d_θ(s, s′) − 1)²] − ε²)
  - unit step cost; φ an affine softplus as in the paper;
  - ε and the φ constants taken from the paper (not tuned on test);
  - goals g are random training states of the same layout (hindsight).
- **Conversion to the planner's value scale:** V̂(z) = f(d_θ(z, z_goal)), with f the known
  monotone map from steps-to-goal to V\* under R = 1, c = 0.01, γ = 0.99.
- **The goal latent** z_goal is the encoding of the goal-state frame of the layout. It is
  **agent-visible**: the goal cell is drawn in the top-down frame.
  - The planner then needs a goal latent per layout. This requires an implementation decision
    (e.g. the latent of the agent standing next to the goal cell). It must be fixed in the spec
    before training.

### Held-out data and pairing

- Test layouts are never used in training or selection.
- Evaluation: the identical 200 starts per seed of `closed_loop_eval`, H = 1 / 4 / 8.

### Metrics

1. Fixed states (held-out layouts):
   - sibling ranking |Δd| = 1 and one-step greedy optimality, on true and on predicted
     successors;
   - the blocked-"stay"-vs-turn decision at blocked states.
2. **Primary:** closed-loop success at H = 1, Q − A.
3. **Secondary:**
   - H = 4 / 8; return; turning-loop and wall-bump rates;
   - Q − C (the current best head);
   - a mixed-input Q, if the primary result is positive.

### Statistics

- Seeds are the replication unit (n = 5); paired episode differences within seed.
- Mean [95% t-CI over seeds], with layout-cluster bootstrap intervals within seed reported
  separately.
- Only the primary comparison is confirmatory.

### Runtime and compute

- **Hardware:** CPU only. No CUDA device; Apple MPS was profiled as slower for these model sizes.
- **Head training:** an MLP and IQE head on 64-d latents with about 20k transitions; minutes per seed.
- **Fixed-state evaluation:** minutes per seed.
- **Closed loop:** 200 episodes × 3 horizons × 1 head per seed. H = 1 / 4 take about 1 min each,
  and H = 8 about 10–25 min depending on concurrency.
- **Total:** about 1.5–2.5 h wall-clock for 5 seeds in parallel, once the current jobs have finished.

### Automated tests (before any run)

- **IQE quasimetric:** d(x, x) = 0, the triangle inequality and non-negativity on random inputs.
- **Objective:** a toy chain with known shortest paths, where the trained d recovers the step
  distances.
- **Conversion:** steps → V\* reproduces the PoseGraph V\* exactly.
- **Information separation:** inputs are latents of rendered frames and the goal latent only.
- **Reproducibility:** retraining with the same seed is bit-identical.

## Selected branch (filled in 2026-11-30, after all V2 and reference results)

**Results** (head A, 5 seeds × 200 matched episodes):
- V2 improves blocked decoding (+0.071, 5/5) but **not** success (H = 4 −0.028, H = 8 +0.019; CIs include 0), and harms clear-forward and turn decoding (−0.045 / −0.049).
- **R-blocked is not substantial:** +0.045 [+0.001, +0.089] (H = 4) and +0.040 [+0.014, +0.066] (H = 8). Both are below the pre-set +0.05 threshold, although positive in 5/5 seeds.
- **R-all is large:** +0.433 (H = 4), +0.727 (H = 8). The blocked share of the R-all gain is 0.10 / 0.06.

**Branches triggered:**
- "V2 improves blocked accuracy but not success";
- "V2 harms other transitions";
- "R-blocked not substantial while R-all is", hence: reassess the causal importance of blocked errors, and identify which other dynamics errors carry the counterfactual gap.

**Decision:**
1. **First (diagnostic, no training):** the multi-step rollout error attribution, `docs/rollout_attribution_spec.md`. It identifies whether valid-forward errors, turn errors or accumulated drift carry the R-all gap at H = 4 / 8. It is cheap (about 15–20 min of CPU) and decides the next *dynamics* intervention. It runs only after the full reference results are reviewed.
2. **The value-ranking experiment above** (QRL quasimetric head on frozen latents) remains the recommended intervention for **H = 1**:
   - there even perfect dynamics reaches only 0.31;
   - value ranking dominates the H = 1 failures;
   - it is independent of the dynamics question.
3. **Not pursued further:** blocked-transition reweighting, and class-balanced reweighting of the same examples. The oracle ceiling of a perfect blocked-only fix is about +0.04 success, so even a perfect learned version would not justify it.
