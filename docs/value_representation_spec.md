# Value representation: specification

Status: written 2026-11-29, before implementation (approved: option (c) of
`docs/value_labels_results.md`).

## Question

With labels on every pose, the value head generalizes to new layouts from the full symbolic state
(0.943), but much less from the conv-AE latent (0.801). The AE head fits the training layouts
(0.952), so the AE latent supports memorizing layouts, not transferring values to new ones.

**Is that a property of the 64-d bottleneck, or of the convolutional features themselves?**
And which representation should the value head use?

## Stage 1: the pre-bottleneck grid (no retraining)

The encoder's last conv layer outputs a 64 × 9 × 9 map. With 72-pixel top-down frames and three
stride-2 layers, **each spatial position corresponds to one grid cell (8 × 8 pixels)**. The 64-d
latent is a linear map of this grid.

- **New input AEGRID:** the frozen conv map of the seed's encoder, flattened (5,184-d), standardized
  per dimension with mean and std over the training-layout DENSE poses of that seed (train layouts
  only).
- **Protocol:** exactly the root-cause protocol (`docs/value_rootcause_spec.md`):
  - the same value-head architecture and training;
  - label sets EXP and DENSE (exact V\*);
  - 5 seeds;
  - one-step greedy optimality on held-out test layouts (primary), in-sample on training layouts,
    visited states.
- **Pre-registered reading:**

  | outcome | reading |
  |---|---|
  | AEGRID × DENSE ≥ 0.90 | the **bottleneck** loses value-relevant, layout-general information; the fix is a wider or spatial latent |
  | AEGRID × DENSE about the same as AE × DENSE (within ±0.03) | the **conv features themselves** do not transfer; the fix needs a different training signal (stage 2) or pretrained features |
  | in between | both contribute; reported as measured |

  "Sufficient" uses the same rule as the root cause: mean ≥ 0.90 and the CI of the difference to
  AE × EXP above 0.

- **Confound stated in advance:** the input is 81× wider, so the first layer has about 660k
  parameters instead of about 8k. A failure from overfitting would show as a large in-sample gap.

## Stage 2 (after stage 1; planned, not yet fixed in detail)

Depending on stage 1:
- **(i) A retrained encoder** with the existing reconstruction loss plus an auxiliary value
  regression on the agent-visible expert labels, with the weight chosen on validation only.
  Outputs go to a new directory; the core-suite encoders are not touched.
- **(ii) DINOv2 features.** This needs downloading pretrained weights (a network access and package
  decision for the user), and its open choices (variant, CLS vs patch tokens, resolution) must be
  recorded first (see `world_model/models/encoder.py`).

The stage-2 protocol will be written into this spec before it runs.

## Scope

- Value head only. A representation change for the planner would also need retrained dynamics and
  termination in the new space; that is a later step, if a representation wins here.
- Top-down only.

## Addendum (2026-11-29, before stage 1 ran; requested by the user): capacity control

The primary stage-1 cells (AEGRID × {EXP, DENSE}) are unchanged. Added cells separate *preserved
spatial information* from *head capacity*.

**Trainable parameter counts** (computed, not estimated):

| head | input | hidden | parameters |
|---|---|---|---|
| AE (root cause) | 64 | [128, 128] | 24,961 |
| SYM (root cause) | 247 | [128, 128] | 48,385 |
| **AEGRID** (primary) | 5,184 | [128, 128] | **680,321** |
| **AE-wide** (control) | 64 | [792, 792] | **680,329** (+8) |

- **Control:** AE-wide × {EXP, DENSE}. It uses the same bottleneck input as AE, with capacity
  matched to AEGRID; all other settings are identical.
- **Reading:**
  - AE-wide ≈ AE while AEGRID > AE: the gain is preserved spatial information.
  - AE-wide ≈ AEGRID: capacity explains it.
- **Reporting:** in-sample (training layouts) and held-out results are reported separately,
  per seed and with 95% t-intervals over seeds. Poses are never replications.

Not part of stage 1: DINOv2 (weights download authorized, but launch only after reviewing these
results together with the start-state labels) and auxiliary-loss encoder retraining (not authorized).
