# Local value ranking: implementation specification

Status: written 2026-11-29, before implementation. Motivation:
`docs/value_diagnostics_results.md`, which found that local ranking is the
strongest value bottleneck.

## What the existing data contain (verified)

- **Labelled states.** The value head is trained on the states of expert
  segments: `Trajectory.observations[value_label_start : num_steps]` of
  *terminated* goal-directed episodes, with labels
  `discounted_returns(rewards, γ)[value_label_start:]`. These equal V\*
  exactly (replay audit). Features are the cached, standardized encoder
  outputs (`outputs/core/<run>/features/{train,val}.npz`).
- **Consecutive pairs.** Within a segment, states t and t+1 are separated
  by exactly one executed transition and are both labelled. The terminal
  observation after the last action is not labelled (V\* = 0, never trained
  on) and is excluded. Per seed: **4,968 training pairs and 1,006
  validation pairs**, identical across seeds because the data are shared.
- **Ordering.** Along an expert segment V\*(s_{t+1}) − V\*(s_t) = c + (1 − γ)V\*(s_{t+1}) > 0
  (reward −c on non-terminal steps), so the later state is always better.
  - Observed ΔV\* lies in [0.0157, 0.0200].
  - **There are no ties.** Tie handling is implemented and unit-tested, but
    it is inactive on this data.
- **What the data do *not* contain:** observations of non-executed
  successors. The primary metric, successor ranking, compares *siblings*
  (the left/right/forward children of one state). The training pairs are
  *parent → optimal child*. Whether one transfers to the other is an
  empirical question this experiment answers; it is not assumed.
- **Existing head on these pairs:** pair accuracy is 0.80–0.84 on train and
  **0.61–0.69 on validation** (5 seeds), a generalization gap.

## Objective

For a labelled state i with labelled successor j = i + 1 in the same segment:

- Δ̂ = V̂(z_j) − V̂(z_i) and Δ\* = G_j − G_i (exact V\* labels).
- Target p = 1 if Δ\* > τ_tie, p = 0 if Δ\* < −τ_tie, p = ½ otherwise
  (ties: the loss pulls Δ̂ toward 0 rather than imposing an arbitrary order).
- L_rank = BCEWithLogits(Δ̂ / σ, p), averaged over the pairs in the batch.
  This is the RankNet pairwise cost (Burges et al., "Learning to Rank using
  Gradient Descent", ICML 2005, Eq. 1–3), with the score difference scaled
  by a temperature σ.
- **Total:** L = MSE(V̂(z_i), G_i) + λ · L_rank.

The regression term is computed on exactly the same states, batches and
order as the baseline: the pair dataset has the same items in the same
order, and the partner is an extra field. With λ = 0 the arithmetic is the
baseline's.

**Fixed constants (not tuned):**
- σ = 0.01, half the one-step gap. At the true gap, p̂ = sigmoid(2) ≈ 0.88,
  so the term keeps pushing compressed differences apart, and MSE limits
  the expansion.
- τ_tie = 1e-6. Labels are exact; the smallest real gap is 0.0157.

## Training protocol (identical across conditions)

- **What is retrained:** the value head only, on the cached features of the
  existing train split. Fixed: encoder, termination head, dynamics
  (`current_K4`), planner, task.
- **Initialization:** `seed_everything(seed)` immediately before building
  the head, so every λ starts from the same initialization and sees the
  same batch order.
- **Training settings:** architecture and optimizer settings from
  `heads` / `training.heads` (epochs 300, patience 15, batch 256, lr 1e-3).
- **Early stopping** uses each condition's own validation objective (MSE + λ·L_rank).
- **Baseline A′** = this pipeline with λ = 0. It differs from the original
  core-suite head only in initialization RNG state. The original head
  enters the report as a reference, alongside A′.

## λ selection: validation data only, rule fixed in advance

- **Grid:** λ ∈ {0.001, 0.003, 0.01, 0.03, 0.1}. With MSE ≈ 0.003 and
  L_rank ≈ 0.4–0.7, this spans the rank term from smaller than to much
  larger than the regression term.
- **Rule:** one λ for all seeds. Choose the λ with the highest mean (over
  seeds) *validation consecutive-pair accuracy*, subject to mean validation
  MSE ≤ 1.10 × that of A′.
- **What is never used for selection:** test episodes, planner-visited
  states, sibling ranking, and any planning metric.
- The selection table is reported in full.

## Evaluation

Use the existing value-diagnostics pipeline, with the value head swapped in
for A′ and B:
- the same 30 held-out episodes, H ∈ {1, 4, 8}, 5 seeds;
- `current_K4`, top-down.

There are no logs for the new heads, so reproducibility is checked by an
identical re-run of one seed and horizon.

**Primary metrics, in the order prescribed:**
1. successor (sibling) ranking on expert validation states (A), |Δd| = 1;
2. successor ranking on unique planner-visited states (B), |Δd| = 1;
3. optimal first-action agreement of the executed action;
4. regret;
5. exploitation gap;
6. closed-loop success.

**Secondary:**
- value RMSE and MAE on A and B;
- calibration slope;
- the decomposition at k = H;
- the share of failures, and oscillation (the share of visits to states visited 5 or more times).

**Comparison:** B − A′, paired within seed; mean and 95% Student-t interval
over 5 seeds; per-seed tables. The original head is shown for reference.

**Success criterion (fixed in advance):** B improves |Δd| = 1 successor
ranking on planner-visited states *and* the agreement of the executed action
with the optimal first action at H = 1, both with 95% intervals excluding 0.
Lower RMSE alone does not count.

## Caveats stated in advance

- The validation split is used for early stopping and λ selection, so
  metrics on A (also validation layouts) are mildly optimistic for both
  conditions. Metrics on B are computed on test-split episodes.
- No claim is made about the H ≥ 4 input-shift problem.
