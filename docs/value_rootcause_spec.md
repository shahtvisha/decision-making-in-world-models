# Value bottleneck root cause: specification

Status: written 2026-11-29, before implementation; approved direction (Phase 1 of the roadmap).
Motivation: `docs/value_diagnostics_results.md` and `docs/value_ranking_experiment_results.md`.

## Question

The deployable agents are near random because the value head cannot resolve one-step
differences. V\* changes by about 0.02 per step, while held-out RMSE is about 0.058 and
one-step sibling ranking is about 0.66. Changing the value *loss* did not help.

Which of these limits the head?

1. **Representation:** the conv-AE features do not separate the states that matter.
2. **Label distribution:** labels sit on expert segments near the goal.
3. **Label quantity.**
4. **Layout generalization:** an MLP value head cannot learn V\* on unseen layouts from the
   available layouts, *whatever* the input or labels.

## Facts established before design (top-down S9N2 data, `core_s9n2_topdown_mixed_v2`)

- **Layouts are few:**
  - train: 746 trajectories, **244 distinct layouts**, 219 of them with value labels;
  - val: 54 distinct layouts; test: 54;
  - the splits are layout-disjoint (no shared layout key).
- **Labels:** 5,525 labelled training states (expert segments), exact V\*.
- **Poses:** a layout has about 112 goal-connected non-terminal poses, so dense labels give
  about 27k training states. Rendering a layout's poses takes about 0.05 s.
- V\* is a function of the full state (layout and pose), not of the pose alone, so a pose-only
  input would be invalid across layouts.

## Design: a 3 × 3 factorial plus one sanity cell, value head only

Fixed in every cell:
- value-head architecture and optimizer (`heads.hidden_dims` [128, 128], Adam lr 1e-3,
  batch 256, at most 300 epochs, patience 15);
- MSE to exact V\*;
- `seed_everything(seed)` before building the head;
- 5 seeds.

Nothing else is trained or collected. Encoder, termination head, dynamics and planner are untouched.

### Inputs

- **AE:** the seed's frozen conv-AE features (64-d, standardized). This is what the agent uses.
- **SYM** (privileged): the full symbolic state, a 247-d binary vector: wall map (81) + goal map
  (81) + agent cell one-hot (81) + direction one-hot (4). It carries the same information as the
  top-down image in a clean form.
  - If SYM fails, the problem is not the representation.
- **D** (sanity, privileged): steps-to-goal d / 20 (scalar). V\* is a deterministic function of d,
  so this cell checks that the head and optimizer can fit the V\*(d) curve. Expected to be near
  perfect.

### Label sets (all with exact V\* labels; all on the *same* training layouts)

- **EXP:** the existing labelled expert states (5,525). These are agent-visible labels:
  MC return = V\*.
- **UNI** (privileged): goal-connected, non-terminal poses sampled uniformly within each training
  layout, with the **same count per layout** as EXP. Same quantity and layouts as EXP; only the
  distribution over states differs.
- **DENSE** (privileged): every goal-connected, non-terminal pose of every training layout that
  has EXP labels (219 layouts, about 25k states). More states, same layouts.

Validation (early stopping) uses the matching scheme on the validation layouts. UNI and DENSE are
diagnostics: they use simulator labels and are not a deployable training method.

### Cells

SYM × {EXP, UNI, DENSE}, AE × {EXP, UNI, DENSE}, and D × EXP: 7 cells × 5 seeds = 35 heads.

## Evaluation (held-out test layouts only; never used for any decision)

- **TestAll:** every goal-connected non-terminal pose of every labelled test layout (uniform over
  states).
- **TestExpert:** the labelled expert test states (comparable with earlier experiments).
- **Visited:** the unique states the original agent visited at H = 1 / 4 / 8
  (`outputs/value_diagnostics/topdown_seed*/H*.npz`).

**Metrics:**
- **Primary: one-step greedy optimality.** The share of states where
  argmax_a [ r(s,a) + γ (1 − term(s,a)) V̂(s') ] is Q\*-optimal. It uses the true reward,
  termination and successor states, so it isolates the value. This is the H = 1 planner with
  perfect dynamics and termination.
- Sibling ranking at |Δd| = 1 (as in the ranking experiment).
- RMSE and MAE, overall and by steps-to-goal; calibration slope.
- The same metrics on the training layouts (in-sample), to separate fitting from generalization.

**References:**
- exact V\* (greedy optimality 1.0 by construction);
- a constant value (the greedy choice is then decided by reward and tie-breaking only);
- the original core-suite head (AE × EXP as deployed).

## Pre-registered reading

Threshold: "sufficient" means mean greedy optimality on TestAll ≥ 0.90 with a 95% CI lower bound
above the AE × EXP mean.

| Outcome | Reading |
|---|---|
| SYM × EXP sufficient, AE × EXP not | **representation** limits the head |
| SYM × EXP not, SYM × UNI sufficient | **label distribution** (where labels lie) |
| only SYM × DENSE sufficient | **label quantity / coverage** within layouts |
| SYM fails even with DENSE | **layout generalization** of an MLP from about 220 layouts: needs more layouts or a spatial inductive bias, not better labels or features |
| AE × DENSE sufficient | the conv-AE features suffice when labels cover the states |

Outcomes may combine; all cells are reported. D × EXP must reach ≥ 0.99, otherwise the training
setup itself is broken and the other cells are not interpreted.

## What follows (not part of this experiment; needs approval)

- **Representation:** DINOv2 features (needs a package install), or the AE plus an auxiliary
  reward/value loss (retrains the encoder).
- **Labels:** collect expert segments from starts spread over steps-to-goal (deployable).
- **Layout generalization:** more layouts (data scaling) or a convolutional value head.

## Caveats stated in advance

- Top-down only; it is Markov, so V\*(s) is well defined. Egocentric needs E[V\* | o] and is a
  separate question.
- SYM is a different input *format*, not just more information: an MLP on one-hot maps has no
  spatial inductive bias either. "SYM fails" is therefore a statement about this head.
- Greedy optimality ignores termination-head error; this is deliberate, to isolate the value.
