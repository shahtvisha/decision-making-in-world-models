# Value bottleneck root cause: results

Spec (written before any run): `docs/value_rootcause_spec.md`. Tables: `docs/value_rootcause_tables.md`.
Figures: `docs/value_rootcause_figures/*.svg`. Raw outputs (git-ignored): `outputs/value_rootcause/`.

## Result

- **Pre-registered reading:** *label quantity / within-layout coverage limits the head*.
  - Only the symbolic input with labels on every pose passes the 0.90 threshold
    (one-step greedy optimality 0.943 [0.919, 0.968] on held-out layouts, ≥ 0.909 in every seed).
- **The representation is a second, independent limit, though not the one the rule picks out:**
  - at every label set, the symbolic input beats the conv-AE features by 0.14–0.25;
  - with dense labels, the AE head fits the training layouts (0.952) but drops to 0.801 on new
    layouts. The symbolic head drops only from 0.981 to 0.943.
  - So the AE features do not carry value across layouts.
- **Redistributing the same number of labels uniformly does not help** the AE head
  (−0.016 [−0.068, +0.036]). It improves calibration but not decisions.
- **Reframing of earlier results:** a *constant* value already makes the optimal one-step choice
  in 0.476 of test states, because many states have several optimal actions and ties go to the
  first action. The deployed head reaches 0.57, only about 0.09 above "no value at all".

## Setup

- The value-head architecture and optimizer are those of the core suite. Targets are exact V\*,
  training uses MSE, and there are 5 seeds.
- **Inputs:**
  - AE: the seed's frozen conv-AE features (what the agent uses);
  - SYM: the full symbolic state (wall map, goal map, agent cell, direction), privileged;
  - D: steps-to-goal, a sanity check.
- **Labels, all on the same 219 training layouts:**
  - EXP: the dataset's expert states (5,525), whose labels are agent-visible;
  - UNI: the same count per layout, drawn uniformly over poses;
  - DENSE: every goal-connected pose (29,992).
- **Metric: one-step greedy optimality.** argmax_a r + γ(1 − term) V̂(s′), with the true
  successor, reward and termination, scored against Q\*. It isolates the value: it is the H = 1
  planner with perfect dynamics and termination.
- **Evaluation:** held-out test layouts (all 6,904 eligible poses of the 50 labelled test layouts), never used for any choice.
  Also expert test states, the states the original agent visited at H = 1 / 4 / 8, and the
  training layouts (in-sample).
- **Statistics:** mean [95% t-interval over 5 seeds]; differences are taken within seed.

## Validation

- **Sanity cell:** D × EXP reaches 1.000 in every seed (RMSE ≤ 2e-4), so the head and optimizer can
  represent V\*(d) exactly. Exact V\* gives greedy optimality 1.0 (asserted).
- **Labels:** EXP targets equal the dataset's own Monte Carlo labels for every state of train / val / test (≤ 1e-6).
- **Training:** all 35 heads met the early-stopping criterion.
- **Tests:** symbolic state (one-hot, unique per pose); label sets (UNI matches EXP counts per
  layout; DENSE covers every eligible pose; only EXP layouts are used); the greedy metric
  (exact V\* is optimal, noise is not, and goal-pose values are masked); the decision rule.

## Results (TestAll, held-out layouts)

| head | greedy optimal | sibling \|Δd\| = 1 | RMSE | calibration slope | Δ greedy vs AE × EXP |
|---|---|---|---|---|---|
| constant value | 0.476 | – | – | – | −0.089 [−0.168, −0.010] |
| original core-suite head | 0.572 [0.507, 0.637] | 0.599 | 0.081 | 0.46 | +0.006 [−0.013, +0.025] |
| **AE × EXP** (deployed setting) | 0.566 [0.486, 0.645] | 0.602 | 0.082 | 0.45 | – |
| AE × UNI | 0.549 [0.494, 0.604] | 0.583 | 0.070 | 0.64 | −0.016 [−0.068, +0.036] |
| AE × DENSE | 0.801 [0.759, 0.843] | 0.766 | 0.037 | 0.90 | +0.235 [+0.129, +0.341] |
| SYM × EXP | 0.755 [0.733, 0.776] | 0.752 | 0.043 | 0.77 | +0.189 [+0.120, +0.258] |
| SYM × UNI | 0.794 [0.756, 0.833] | 0.789 | 0.035 | 0.92 | +0.229 [+0.159, +0.299] |
| **SYM × DENSE** | **0.943 [0.919, 0.968]** | 0.932 | 0.026 | 0.95 | +0.378 [+0.321, +0.434] |
| D × EXP (sanity) | 1.000 | 1.000 | 0.0001 | 1.00 | +0.434 |

All "Δ" values are positive in 5/5 seeds except AE × UNI (2/3), the original head (3/2) and the constant (1/4).

**The same ordering holds on every state set** (greedy optimality):

| head | expert test | visited H = 1 | visited H = 4 | visited H = 8 | train layouts (in-sample) |
|---|---|---|---|---|---|
| constant | 0.230 | 0.403 | 0.387 | 0.371 | 0.483 |
| AE × EXP | 0.588 | 0.609 | 0.612 | 0.637 | 0.566 |
| AE × DENSE | 0.780 | 0.793 | 0.780 | 0.810 | **0.952** |
| SYM × EXP | 0.842 | 0.821 | 0.802 | 0.832 | 0.746 |
| SYM × DENSE | 0.949 | 0.952 | 0.950 | 0.952 | 0.981 |

## Interpretation

1. **Coverage and quantity of labels are the largest lever.** Going from EXP to DENSE adds
   +0.19 (SYM) and +0.24 (AE).
   - With EXP labels, even in-sample performance on the training layouts is low (AE 0.566,
     SYM 0.746). Most poses of a training layout carry no label, and the head does not
     interpolate to them.
   - That is a within-layout coverage failure, not overfitting: the AE × EXP gap between
     train and test layouts is 0.000.
2. **The representation limits generalization across layouts.**
   - With dense labels, the AE head reaches 0.952 on training layouts and 0.801 on new ones
     (gap 0.15). The symbolic head's gap is 0.04.
   - The conv-AE features let the head memorize layouts it has seen, but not transfer values to
     unseen ones. This matches the earlier probes, where goal-relative position was weakly
     decodable.
3. **Where labels sit matters for calibration, not decisions** (UNI vs EXP at equal count).
   - The slope rises from 0.45 to 0.64 (AE) and from 0.77 to 0.92 (SYM), so the compression found
     in the diagnostics is caused by labels concentrating near the goal.
   - Greedy optimality does not improve for AE and improves by only +0.04 for SYM.
4. **Two separate factors, not one.** Neither dense labels alone (AE × DENSE, 0.80) nor a perfect
   representation alone (SYM × EXP, 0.76) reaches 0.9. Only together do they (0.94).
   - The pre-registered rule reports the first matching pattern. The second factor is clear from
     the factorial.

*These are statements about this value head (an MLP) on this data.* A head with a spatial
inductive bias could change the representation result; that is not tested.

## Consequences for the roadmap

- **Fixing the value head needs both:**
  - **(a) many more labelled states per layout, away from the goal.** The deployable route is
    Monte Carlo labels from expert continuations started at many states of each layout. The
    labels then remain reward-derived, not V\*.
  - **(b) features that transfer across layouts:** DINOv2 (needs a package install), or the AE
    with an auxiliary value/reward loss (retrains the encoder).
- **Recommended order:** (a) first. It is the larger effect, it needs only a data-collection
  change, and it is the precondition for measuring (b): with EXP labels, AE and SYM differ less
  than either does from DENSE.
- **Earlier ideas, deprioritized:** branching data collection and the predicted-latent arm.
  Branching is a special case of (a).
- **Reporting:** the constant-value baseline (0.48 on test poses, 0.37–0.40 on visited states)
  should be reported next to every first-action-optimality number from now on. Some earlier
  deployed-agent numbers (0.31–0.36 at visited states) are *below* it.

## Limitations

- **DENSE has 5.4× more states than EXP,** so it changes quantity and coverage together. UNI
  isolates the distribution at equal count, but there is no count-matched "all poses of fewer
  layouts" cell.
- **Scope:** top-down only (Markov); one MLP head architecture; one dataset (219 training layouts).
- **The greedy metric** assumes perfect dynamics and termination; it measures the value's
  contribution to H = 1 decisions only.
- **UNI and DENSE use simulator labels.** They are diagnostics. The deployable equivalent (a) still
  has to be built and tested.
