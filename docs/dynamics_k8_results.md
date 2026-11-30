# K = 8 vs K = 4 multi-step rollout training of the dynamics model: results

Spec (written before any K = 8 model was trained): `docs/dynamics_k8_spec.md`.
Tables: `docs/dynamics_k8_tables.md`. Figures: `docs/dynamics_k8_figures/*.svg`.
Raw outputs (git-ignored): `outputs/dynamics_k8/`.

## Result

**Pre-registered reading: C.** Under the matched-update protocol, K = 8 did not improve closed-loop success or
drift, and it damaged one-step prediction and short-horizon performance. The result is negative.

| pre-registered criterion (head A, 5 seeds) | K8 − K4 | met? |
|---|---|---|
| Primary: H = 8 success | −0.040 [−0.101, +0.021] (1 seed +, 4 −) | no |
| Secondary: H = 4 success | −0.124 [−0.242, −0.006] (0/5 +) | no (significantly worse) |
| Mechanism: step-8 autoregressive pose accuracy | −0.177 [−0.360, +0.007] (0/5 +) | no |
| Guardrail: H = 1 success | −0.093 [−0.179, −0.007] (0/5 +) | **violated** |
| Guardrail: step-1 pose accuracy | −0.614 [−0.944, −0.284] (0/5 +) | **violated** |

Mean [95% t-CI over the 5 seed-level paired differences] (seeds with a positive difference).

Everything above is the pre-registered evaluation. What follows is a **post hoc explanation**, not pre-registered
and not tested by a separate experiment.

- **Established:** K = 8 training under the K = 4 training protocol degraded model accuracy and planning performance.
- **Supported explanation (post hoc):** early stopping and optimization difficulty appear to be major contributors.
- **Not established:** whether a well-optimized K = 8 model, or a K = 8 refinement initialized from a trained
  K = 4 model, can reduce accumulated drift.

Evidence for the supported explanation:
- **4 of 5 K = 8 runs early-stopped after 25–36 epochs** (1,750–2,520 of the 21,000 allowed updates). Their
  training loss kept falling, but the K = 8 validation loss stopped improving by 0.1% within the 15-epoch patience,
  from about epoch 14.
- **Those four models are badly undertrained.** One-step decoded pose accuracy is 0.03–0.17 (K = 4: 0.63–0.97),
  and they reach a *worse* K = 8 validation loss than the K = 4 model does on the same K = 8 windows.
- **Seed 3 ran the full budget** (300 epochs, not converged). It is also worse than its K = 4 counterpart at every
  rollout step (step 1: 0.75 vs 0.92; step 8: 0.21 vs 0.28) and at H = 1 / 4 / 8 closed loop (−0.015, −0.010,
  −0.055; layout CIs include 0). This is one seed, so anecdotal.

So the experiment answers "K = 8 under the K = 4 protocol" (same budget, patience and selection rule). It does not
show that a well-optimized K = 8 model cannot reduce drift.

## Setup (as pre-registered)

- **Only change:** rollout-loss horizon 4 → 8. Encoder, termination head, value head A, planner, data, splits,
  architecture, initialization, Adam settings, batch size, patience and epoch cap are unchanged.
- **Budget matched in optimizer updates:** each epoch is 70 updates (one K = 4 pass; K = 8 has 59 batches per pass
  and cycles through reshuffled passes). Validation every 70 updates on the K = 8 objective, patience 15, cap
  21,000 updates, best-validation restore.
- **Code-path validation:** with K = 4 the new loop reproduces the core-suite `current_K4` checkpoint **bit for
  bit in all 5 seeds**. K = 4 and K = 8 start from **identical initial weights** in every seed (hash checked).
- **Evaluation:**
  - closed loop: the same 200 paired held-out episodes per seed (50 held-out layouts), head A, H = 1 / 4 / 8,
    against the existing K = 4 runs;
  - mechanism: the rollout-attribution procedure on the same 1,000 held-out start states (all 6,561 sequences),
    held-out parts only (`--heldout-only`), against the existing K = 4 attribution runs. The states, layouts and
    layout indices were checked to be identical.
- **Statistics:** seeds are the replication unit (n = 5). Per seed, the paired episode difference, with a
  layout-cluster bootstrap CI. Thousands of episodes are not treated as independent runs.

## Training

| | epochs | updates | early-stopped | train time (s) | val loss, K = 4 windows | val loss, K = 8 windows |
|---|---|---|---|---|---|---|
| K = 4 (reproduced) | 264–300 | 18,480–21,000 | 2/5 | 96–197 | 0.053 [0.031, 0.074] | 0.104 [0.067, 0.141] |
| K = 8 | 25–36; seed 3: 300 | 1,750–2,520; seed 3: 21,000 | 4/5 | 14–27; seed 3: 157 | 0.149 [0.071, 0.226] | 0.169 [0.097, 0.241] |

Per seed (from `outputs/dynamics_k8/<run>/<condition>/summary.json`; per-epoch losses in `train_metrics.jsonl`):

| seed | condition | epochs run | best epoch | updates | early-stopped |
|---|---|---|---|---|---|
| 0 | k4_check | 272 | 257 | 19,040 | yes |
| 0 | k8 | 30 | 29 | 2,100 | yes |
| 1 | k4_check | 300 | 294 | 21,000 | no (hit the cap) |
| 1 | k8 | 25 | 10 | 1,750 | yes |
| 2 | k4_check | 300 | 297 | 21,000 | no (hit the cap) |
| 2 | k8 | 36 | 21 | 2,520 | yes |
| 3 | k4_check | 264 | 250 | 18,480 | yes |
| 3 | k8 | 300 | 299 | 21,000 | no (hit the cap) |
| 4 | k4_check | 300 | 296 | 21,000 | no (hit the cap) |
| 4 | k8 | 34 | 21 | 2,380 | yes |

- **Compute:** K = 8 does about twice the dynamics work per update. Seed 3 (full budget) took 157 s against 174 s
  for K = 4 on the same seed. Wall-clock times were measured on a loaded machine and are indicative only.
- **K = 4 is better on the K = 8 objective in every seed**, the objective K = 8 was trained on.

## Closed loop (head A, 200 paired episodes per seed)

| H | success K = 4 | success K = 8 | K8 − K4 | wall-bump loop K8 − K4 | turning loop K8 − K4 |
|---|---|---|---|---|---|
| 1 | 0.145 | 0.052 | −0.093 [−0.179, −0.007] | +0.165 | −0.147 |
| 4 | 0.198 | 0.074 | −0.124 [−0.242, −0.006] | +0.105 | −0.054 |
| 8 | 0.129 | 0.089 | −0.040 [−0.101, +0.021] | +0.148 | −0.165 |

- **Per seed, H = 8:** −0.035, −0.010, +0.015, −0.055, −0.115 (only seed 4's layout CI excludes 0).
- **Per seed, H = 4:** 4 of 5 seeds are significantly worse by layout bootstrap; seed 3 (full budget) is −0.010.
- **Failures shift toward wall-bump loops** at every horizon. This is consistent with the undertrained models
  mispredicting where walls are.

## Mechanism (held-out states; same states as K = 4)

| quantity | K = 4 | K = 8 | K8 − K4 |
|---|---|---|---|
| step-1 pose accuracy | 0.829 | 0.216 | −0.614 [−0.944, −0.284] |
| step-8 pose accuracy (autoregressive) | 0.239 | 0.062 | −0.177 [−0.360, +0.007] |
| step-8 teacher-forced pose accuracy (privileged) | 0.841 | 0.224 | −0.616 |
| accumulation gap at step 8 (teacher-forced − autoregressive) | 0.602 | 0.162 | −0.440 [−0.729, −0.150] |
| P(wrong ∣ previous wrong) | 0.868 | 0.910 | +0.042 |
| first-action optimality, H = 1 / 4 / 8 (held-out) | 0.676 / 0.651 / 0.594 | 0.440 / 0.459 / 0.449 | −0.24 / −0.19 / −0.15 |

- **The smaller accumulation gap is not reduced drift.** The early-stopped K = 8 models are mostly wrong from step
  1 (one-step accuracy 0.03–0.17), so there is little left to lose. In seed 3 (full budget) the gap is 0.566 vs
  0.636, from a lower starting accuracy. Accumulation was not measurably reduced at a fixed one-step accuracy.
- **Teacher forcing still recovers most of the model-vs-perfect-dynamics decision gap** with K = 8 (0.63 at
  H = 4, 0.72 at H = 8, vs 0.64 / 0.80 for K = 4). Teacher forcing and perfect dynamics are privileged diagnostics,
  not achievable performance.

## Limitations

- **The protocol, not only K, determines the outcome here.** Early stopping on a K = 8 validation plateau ended
  4 of 5 runs at about 10% of the budget. The budget and selection rule were fixed in advance and were not changed
  after seeing this.
- **One full-budget K = 8 run is anecdotal.** It suggests that K = 8 is not better even when it trains to the cap,
  but n = 1.
- **The validation objective changes with K** (part of the intervention, stated in the spec). Both models' losses
  on K = 4 and K = 8 windows are reported, and K = 4 is lower on both.
- **Scope:** top-down S9N2, one architecture, value head A only.

## What this does not change

The rollout-attribution finding stands: accumulated autoregressive drift of the *K = 4* model dominates its
decision gap at H = 4 / 8. This experiment shows that extending the rollout-loss horizon under the same training
protocol does not reduce that drift.
