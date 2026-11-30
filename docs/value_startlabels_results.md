# Start-state value labels: results

Spec (written before any run): `docs/value_startlabels_spec.md`. Tables: `docs/value_startlabels_tables.md`.
Figures: `docs/value_startlabels_figures/*.svg`. Raw outputs (git-ignored): `outputs/value_startlabels/`;
data: `data/core_s9n2_topdown_start_labels_v1/` (training data and a separate audit file).

## Result

- **Pre-registered primary criterion: met.** One label per distinct start state, 4× the base
  count, raises one-step greedy optimality:
  - on held-out layouts from 0.571 to **0.763**: +0.193 [+0.113, +0.272], 5/5 seeds;
  - on the states the planner visits (H = 1): +0.139 [+0.029, +0.249], 5/5 seeds.
  - That is about 82% of the gain from privileged dense labels.
- **Coverage, not quantity:** at the same number of added labels, distinct start states beat
  expert episodes by **+0.135 [+0.094, +0.176]** (5/5) at +4×. At +1× and +2× the difference is
  positive in 4/5 seeds, but the intervals include 0.
- **No closed-loop improvement.** An evaluation-only diagnostic explains it:
  - the better head's advantage exists on *true* successor latents (sibling ranking 0.754 vs A′
    0.566);
  - it vanishes on the *predicted* latents the planner uses (0.626 vs 0.604);
  - one step of dynamics error moves V̂ by about 0.020, the size of the one-step value gap.
  - At H = 1, **input shift is now the binding constraint**, not the value on real states.

## Setup

- **Labels:** for each sampled (layout, position, orientation) of a training layout, reset the
  layout, place the agent, store the rendered observation, follow the verified expert, and take
  the discounted return of the recorded rewards.
  - Sampling is without replacement, from one seeded permutation of all 29,992 eligible
    training poses.
  - Train: 22,100 states (4 × 5,525). Val: 4,484 states, from validation layouts only.
- **Separation of information:**
  - training reads only `observations` and `returns`;
  - pose, layout and V\* live in an audit file, read only by the evaluation's checks;
  - the value head receives encoder features of the rendered frame.
- **Conditions:** +0 (A′), +1×, +2×, +4×, nested; the same added counts as step 1's
  expert-episode conditions.
- **Training:** only the value head is retrained, with the existing MSE objective and settings.
  Base examples come first, in the same order.
- **Evaluation:** as in step 1. Statistics: 5 seeds, within-seed differences, mean [95% t-CI]
  (signs +/−). Poses are not replications.

## Validation

- **Collection:** every label equals V\* (|Δ| ≤ 1e-9, asserted during collection); the expert's
  episode length equals the steps-to-goal (test).
- **Independent audit (evaluation):**
  - all 26,584 stored observations equal a fresh rendering of their audited pose;
  - labels equal V\* (max |Δ| 3e-16);
  - all poses are distinct;
  - all layouts are labelled base layouts of the split; no test layout appears.
- **Baseline:** s0 reproduces A′ bit for bit in every seed (asserted).
- **Coverage:** the replay-based coverage of step 1 reproduces the numbers measured independently
  before (11.7 / 18.0 / 22.5 / 29.6%).
- **Training and checks:** all 20 heads converged; all 15 closed-loop runs passed their
  consistency checks.
- **Refactor:** the step-1 evaluation was refactored to share the scoring function, and it
  reproduces its saved results and arrays exactly.

## Results

**Decision quality against label count and coverage (TestAll = held-out layouts):**

| added (× base) | labels | coverage, expert episodes | coverage, start states | greedy, expert episodes | greedy, start states | start − expert (within seed) |
|---|---|---|---|---|---|---|
| 0 | 5,525 | 11.7% | 11.7% | 0.571 | 0.571 | – |
| 1 | 11,050 | 18.0% | 27.9% | 0.587 | 0.614 | +0.027 [−0.017, +0.071] (4/1) |
| 2 | 16,575 | 22.5% | 44.1% | 0.595 | 0.647 | +0.052 [−0.020, +0.123] (4/1) |
| 4 | 27,625 | 29.6% | **76.8%** | 0.628 | **0.763** | **+0.135 [+0.094, +0.176] (5/0)** |
| DENSE (privileged) | 29,992 | 100% | – | 0.801 | – | – |

Across both arms, decision quality follows coverage, not the label count (figure
`greedy_vs_coverage` vs `greedy_vs_label_count`). This is read from 4 points per arm, not fitted.

**Coverage across the 219 training layouts** (share of each layout's eligible poses labelled):

| added | arm | median | p10 | p90 | layouts < 25% | layouts > 75% |
|---|---|---|---|---|---|---|
| 0 | base | 11.1% | 4.2% | 19.7% | 94.1% | 0.0% |
| 4 | expert episodes | 29.2% | 23.6% | 36.2% | 12.3% | 0.5% |
| 4 | start states | 76.5% | 72.2% | 81.2% | 0.0% | 64.4% |

- Start-state coverage is even across layouts: the p10–p90 range is 72–81%, so no layout is left thin.

**By state set, +4× start states (s4) vs A′:**

| set | A′ | s4 | s4 − A′ | expert episodes m4 | AE × DENSE | constant |
|---|---|---|---|---|---|---|
| held-out layouts | 0.571 | 0.763 | +0.193 [+0.113, +0.272] (5/0) | 0.628 | 0.801 | 0.476 |
| expert test states | 0.598 | 0.765 | +0.167 [+0.103, +0.231] (5/0) | 0.684 | 0.780 | 0.230 |
| visited H = 1 | 0.623 | 0.762 | +0.139 [+0.029, +0.249] (5/0) | 0.650 | 0.793 | 0.403 |
| visited H = 8 | 0.640 | 0.752 | +0.112 [+0.040, +0.184] (5/0) | 0.680 | 0.810 | 0.371 |
| training layouts (in-sample) | 0.569 | 0.915 | +0.345 [+0.293, +0.398] (5/0) | 0.657 | 0.952 | 0.483 |

- Held-out RMSE falls from 0.080 to 0.038; the calibration slope rises from 0.47 to 0.91; held-out
  sibling ranking |Δd| = 1 rises from 0.60 to 0.73.
- Per-seed values are in the tables document. Every seed improves on every set.

**Closed loop** (learned dynamics, the same 30 episodes):

| H | success A′ → s4 | Δ success | Δ executed action optimal |
|---|---|---|---|
| 1 | 0.147 → 0.120 | −0.027 [−0.106, +0.053] | +0.018 [−0.091, +0.128] |
| 4 | 0.167 → 0.173 | +0.007 [−0.132, +0.145] | −0.063 [−0.124, −0.003] (1/4) |
| 8 | 0.193 → 0.140 | −0.053 [−0.186, +0.079] | −0.075 [−0.155, +0.005] (1/4) |

**Why closed loop does not follow:** the input-shift diagnostic at the visited states, with
learned dynamics (`scripts/diagnose_value_input_shift.py`):

| visited H = 1 states | A′ | m4 | s4 |
|---|---|---|---|
| sibling ranking \|Δd\| = 1, true successor latent | 0.566 | 0.603 | **0.754** |
| sibling ranking \|Δd\| = 1, predicted successor latent | 0.604 | 0.624 | 0.626 |
| mean \|V̂(f(z, a)) − V̂(z(s′))\| | 0.018 | 0.018 | 0.020 |
| planner's first action Q\*-optimal (fixed states) | 0.642 | 0.637 | 0.665 |

- s4 − A′ for the planner's first action: +0.022 [−0.050, +0.094] (H = 1), −0.016 (H = 4), −0.053 (H = 8).
- At fixed states the planner is right in about 0.64 of unique states. In closed loop, the
  executed action is right in about 0.30 of visits, because visits concentrate on the
  oscillation states.

## Interpretation

1. **Coverage is the mechanism.** At equal label counts, labels spread over distinct states beat
   labels concentrated on expert paths. The decision gain tracks coverage in both arms. This
   answers the question of the spec.
2. **This value head on real states is no longer the bottleneck at H = 1**: 0.76 held-out, 0.92
   in-sample.
3. **The planner never evaluates real successor states.** It evaluates dynamics predictions.
   - The learned dynamics' one-step error moves V̂ by about one action gap, so the better ranking
     is lost on predicted latents.
   - This is the input-shift term of the earlier decomposition, now dominant even at H = 1.
   - *Hypothesis:* a head that is accurate on real latents but trained only on them is sensitive
     to the small off-manifold shifts of predicted latents.

## Limitations

- **Labels need simulator access:** placing the agent at a pose is a simulator capability. These
  are "privileged collection, agent-visible inputs", not labels an agent could collect from the
  start distribution alone.
- **Coverage vs quantity:** decided at +4× only. At +1× and +2× the coverage difference between
  the arms is smaller, and the intervals include 0.
- **Scope:** top-down only, one value-head architecture ([128, 128]), one dataset.
- **Closed loop:** wide intervals (30 episodes per seed); uncorrected multiple outcomes.
