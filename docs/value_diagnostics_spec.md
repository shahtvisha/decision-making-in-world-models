# Value diagnostics on planner-visited states: specification

Status: agreed 2026-11-28, before implementation.
Scope: diagnosis only. **No new value heads, no new data, and no changes** to
the encoder, dynamics, planner, value architecture or training targets.

## Question

The value head is trained on exact V\* labels: Monte Carlo returns of the
optimal expert, verified by replay. Its held-out RMSE is 0.058. Which of the
following accounts most for its errors and for bad decisions?

1. **coverage**: the planner visits states unlike the labelled training states;
2. **input distribution shift**: the head is queried on predicted latents, not on encodings of real frames;
3. **local ranking**: errors comparable to the differences between neighbouring states or candidates.

## Setup

| item | value |
|---|---|
| observation | top-down |
| models | existing `current_K4` dynamics and the base encoder/heads, seeds 0–4 |
| episodes | the existing 30 held-out evaluation episodes (`evaluation_seeds`) |
| horizons | H ∈ {1, 4, 8} (all already logged) |
| agent | the deployable MPC agent (learned dynamics, learned value), re-run |
| replication unit | training seed (n = 5); per-state numbers stay within a seed |

The re-run must reproduce the logged per-step `regret`, `top_agreement` and
`exploitation_gap` (`H{h}_steps.jsonl`) for every step, or the seed's
diagnostics are invalid.

## Notation

All value quantities use the task objective (R = 1, c = 0.01, γ = 0.99). V\*
depends on the state only through its steps-to-goal d:
V\*(d) = −c (1 − γ^{d−1}) / (1 − γ) + γ^{d−1} R.
Adjacent d differ by about 0.0199.

For a visited state s_t, candidate c = (a_0..a_{H−1}), and k = 1..H:

| symbol | meaning | source |
|---|---|---|
| z_t | agent's encoding of its observation | `MPCAgent._encode` (deployable input) |
| ẑ_k | predicted latent after k actions | the agent's planning-time predictor |
| s_k, z_k | actual state after k actions; encoding of its actual observation | `PoseGraph.rollout` + the same encoder (privileged, labels only) |
| p̂_k | predicted termination of step k | termination head on (ẑ_{k−1}, a_{k−1}) |
| R̂ | Σ_k γ^k Â_k [p̂_k R − (1 − p̂_k) c] | as in `TaskObjective` |
| Â_H | predicted alive probability after H steps, Π_k (1 − p̂_k) | as in `TaskObjective` |

**Encoder consistency (hard check).** z_k comes from the same encoder object
and preprocessing as the agent's z_t. At every visited state,
‖encode(render(s_t)) − z_t‖_∞ ≤ 1e-4. On the expert validation states, the
stored features must equal a re-encoding of the raw frames.

## 1. Value accuracy on three distributions (reported separately, never pooled)

The error is e = V̂(input) − V\*(state). Terminal (goal) states are excluded:
V\* = 0 there, and the head is never trained or used on them.

- **A. Expert-labelled validation states.** The value head's validation set
  (features of held-out layouts, labels = V\*).
- **B. Planner-visited real states.** V̂(z_t) vs. V\*(s_t), for every step of
  the deployable agent's episodes. Reported **per visit** and **per unique
  state** (each (layout, pose) counted once). Oscillating failures repeat a
  few states up to 60 times.
- **C. Predicted latents in imagined rollouts.** V̂(ẑ_k) vs. V\*(s_k) along the
  same action sequence, for k = 1..H. Steps after the actual episode end are
  excluded. The planner uses V̂ only at k = H, weighted by Â_H, so **k = H is
  the primary quantity**; intermediate k is descriptive.
  - All candidates enter the decisions, the selection counterfactuals and the
    per-step decomposition aggregates.
  - Per-candidate, per-k arrays are stored for a fixed random subset of 128
    candidates (seed 0) when 3^H > 128, plus the selected and oracle-best
    candidates.
  - *Deviation, decided during implementation:* 512 was planned, but storage
    at H = 8 would be ≈ 180 MB per seed. The subset is uniform over
    candidates.

For each: MSE, MAE, signed bias, error quantiles (5/25/50/75/95%), error by
steps-to-goal, a calibration curve (mean V̂ per bin of true V\*) and a
predicted-vs-actual scatter (seed 0). For C, also error by rollout step k and
by H.

**Decomposition at k = H** (exact identity):

V̂(ẑ_H) − V\*(s_H) = [V̂(ẑ_H) − V̂(z_H)] + [V̂(z_H) − V\*(s_H)]

- The first term is the **input-shift effect**: how the head's output changes
  when it is given the predicted latent instead of the real one. It mixes
  dynamics error with the head's sensitivity to small representation
  differences, so it is *not* a pure measure of dynamics error.
- The second term is the **real-state value error** at the reached state.
- Each term is reported as a signed mean and as a mean absolute value.
- The input-shift term is related to the latent prediction error
  ‖ẑ_H − z_H‖² via Spearman correlation and binned means.

## 2. Local ranking

**State-value ranking** (no sequences):
- At each state, the successors s'_a for a ∈ {left, right, forward} are
  compared pairwise. A pair counts as correct if sign(V̂(z(s'_a)) − V̂(z(s'_b)))
  = sign(V\*(s'_a) − V\*(s'_b)).
- Exact V\* ties are excluded from the accuracy and reported separately (mean |ΔV̂|).
- Terminal successors are excluded: their V\* is 0, but the planner scores
  reaching the goal through termination, not through value.
- Pairs are binned by |Δd| ∈ {1, 2, ≥3} steps. These correspond to
  |ΔV\*| ≈ 0.02, 0.04 and ≥ 0.06, the thresholds requested.
- Computed on distributions A and B (the same metric on both). For B it is
  reported per visit and **per unique state**.
  - *Added during implementation:* per visit, the states where the head
    misranks successors are exactly where an oscillating agent stays, so
    they are over-weighted. Seed 0, H = 1, per visit: 0.35.
- With a constant step cost and no termination, successor ranking *is*
  first-action ranking.

**Candidate-sequence ranking**:
- Pairs of candidates come from a fixed random sample of up to 2,000 pairs
  per step, drawn from the candidate subset.
- Correct if the score order matches the G_sim order. Pairs with exact G_sim
  ties are excluded and counted.
- Binned by |ΔG_sim| ∈ [0, 0.02), [0.02, 0.04), [0.04, 0.06), ≥ 0.06.
- Reported for each score defined in section 4.
- Reversal frequency = 1 − accuracy on non-tied pairs.

**Top-1** (over *all* candidates):
- *first-action*: whether the argmax's first action is Q\*-optimal;
- *sequence*: whether G_sim(argmax) = max G_sim.

## 3. Coverage

- **Labelled support.** These are the 5,525 labelled training states (27.6%
  of 20,049 training transitions) and their latents. For any latent x, the
  support distance is δ(x) = min distance to a labelled training latent.
  The threshold τ is the 95th percentile of δ over distribution A (held-out
  layouts, same state distribution as training). A state is **outside
  support** if δ > τ.
- **Why a feature-space criterion:** every evaluation state comes from a
  held-out layout, so "unseen" in the exact sense applies to all of them.
  Comparing A with B isolates the shift in the state distribution.
- Report:
  - the steps-to-goal and V\* distributions of the labelled training states, A and B;
  - B per visit and per unique state, with the visit-count distribution;
  - the fraction outside support for A (5% by construction), B and C (at k = H);
  - error vs. δ.

## 4. Decision-level decomposition (termination held fixed)

Every score uses the **same predicted rewards and survival** (R̂, Â_H from ẑ),
so only the terminal value changes:

| score | terminal value | isolates |
|---|---|---|
| J_model | V̂(ẑ_H) | what the planner maximizes (must equal the logged plan scores) |
| J_realV | V̂(z_H) | removes the input shift |
| J_V\*actual | V\*(s_H), the actual state reached | removes value error entirely; residual = termination/reward prediction |
| J_V\*believed | V\*(nearest pose of ẑ_H), the existing `ExactValueFromLatent` | value at the state the model *believes* it reached |
| G_sim | true rewards, true termination, V\*(s_H) | oracle |

Telescoping identity:

J_model − G_sim = (J_model − J_realV) + (J_realV − J_V\*actual) + (J_V\*actual − G_sim)

The three terms are the input shift, the real-state value error and the
termination/reward error, each weighted by γ^H Â_H where it applies.
**Termination error** is reported separately: Â_H vs. the true alive
indicator (Brier score; calibration) and R̂ vs. the true discounted reward sum.

**Selection counterfactuals at each step.** For every score: the argmax over
all candidates, whether its first action is Q\*-optimal, its regret, and
whether it is the same candidate as the model's selection.

**Per-step attribution of a suboptimal executed action.** Walk the chain
J_model → J_realV → J_V\*actual → G_sim and assign the first replacement whose
argmax is Q\*-optimal:

| fixed by | attribution |
|---|---|
| J_realV | input shift |
| J_V\*actual | real-state value error |
| G_sim (always optimal by construction) | termination/reward prediction |

The order matters: this is a sequential attribution, not a Shapley
decomposition, and the report says so. J_V\*believed is reported alongside
and is not part of the chain.

## 5. Failure analysis

- Episodes are classified by success. Successes are the controls.
- Per episode:
  - fraction of visited steps outside support;
  - growth of |V̂(ẑ_k) − V\*(s_k)| along the selected sequence (slope in k);
  - number of suboptimal steps and their attribution (section 4);
  - whether the model's candidate equals the J_V\*actual and J_V\*believed selections.
- Representative episodes come from the existing viewer with the fixed rule
  (`scripts.inspect_episodes`, H = 8, seed 0). They are all validated against
  the logs.

## Statistics and outputs

- **Per-seed summaries,** then mean ± 95% Student-t interval across the 5
  seeds. Paired differences (e.g. B − A) are computed within a seed and then
  tested across seeds.
- **Outputs:** `outputs/value_diagnostics/` (git-ignored) and
  `docs/value_diagnostics_results.md`.

## Interpretation rules (fixed in advance)

| evidence | points to |
|---|---|
| B error ≫ A error and grows with δ / B is often outside support | coverage |
| \|input-shift term\| ≫ \|real-state term\| at k = H, and J_realV fixes most suboptimal steps | input distribution shift |
| Real-state errors comparable to the 0.02 one-step spacing, with \|Δd\| = 1 accuracy near chance on A and B | local ranking |

These are not exclusive. The report states which has the strongest evidence
by the size of each attribution share, not by p-values alone.

## Tests

- The telescoping identity and the error decomposition hold exactly on the stored arrays.
- The ranking metric handles ties and bins correctly (synthetic).
- Support-threshold computation.
- Encoder consistency.
- **No privileged inputs to the value head:** a recording hook on the value
  head during a diagnostic run checks that every input equals either an
  encoding of a rendered observation or a predicted latent. Each has the
  latent dimension, and no pose, map or simulator field enters it.
- The re-run reproduces the logged metrics (integration test on the smoke pipeline).
