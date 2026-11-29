# Deployable dense value labels: results

Spec (written before any run): `docs/value_labels_spec.md`. Tables: `docs/value_labels_tables.md`.
Figures: `docs/value_labels_figures/*.svg`. Raw outputs (git-ignored): `outputs/value_labels/`;
data: `data/core_s9n2_topdown_value_labels_v1/`.

## Result

- **The pre-registered criterion is not met.**
  - Four times more agent-visible expert labels improve one-step greedy optimality on held-out
    layouts by **+0.058 [+0.015, +0.100]** (5/5 seeds).
  - They do not improve it reliably on the states the planner visits: H = 1, +0.026
    [−0.057, +0.110].
  - Closed-loop performance is unchanged.
- **Recovery:** this is **24%** of the gain from privileged dense labels on test poses (14% on
  visited states).
- **Mechanism (measured):** expert episodes converge on the same optimal paths.
  - 27.6k labels cover only **29.6%** of the training layouts' poses; dense labelling covers 100%
    with 30k.
  - Each new episode adds about one new off-path pose (its start).
  - Coverage grows sublinearly with the label count.
- **Consequence:** more expert episodes is an inefficient route to label coverage. The value head
  needs labels at off-path states, which expert continuations rarely provide.

## Setup

- **Added data:** goal-directed episodes of the core-suite kind (random start, U{0..16} random
  steps, then the expert). They are collected round-robin over the same 219 training layouts (49
  validation layouts), on fresh env seeds from [5000, 20000).
- **Labels:** Monte Carlo returns from recorded rewards.
- **Train:** 2,146 episodes, 38.8k transitions, 22,100 added labels (4× the base 5,525).
- **Val:** 4,492 added labels.
- **Conditions (nested prefixes):** +0 / +1× / +2× / +4× added labels.
  - Only the value head is retrained, with the existing objective and settings.
  - Encoder, termination head, dynamics, planner and test split are unchanged.
- **Evaluation:**
  - fixed states with true successors (the root-cause metrics, AE input);
  - closed loop with learned dynamics (`current_K4`) for +4× against A′, on the same 30 episodes
    at H = 1 / 4 / 8.
- **Statistics:** 5 seeds; differences within seed; mean [95% t-CI] (signs +/−).

## Validation

- **Baseline:** +0 reproduces A′ (the ranking experiment's λ = 0 head) bit for bit in every seed.
  This is asserted.
- **Added data (replay):** labels equal V\* (max |Δ| = 0); every added layout is a labelled base
  layout of the same split; no test layout appears.
- **Training:** all 20 heads converged; validation MSE falls with the budget in every seed.
- **Closed loop:** all 15 runs passed the encoder-consistency and score-recompute checks.
- **Tests:** round-robin scheduling and label counting (equal to the value-training dataset).

## Results

**Fixed states, one-step greedy optimality** (AE input):

| added labels | test layouts | Δ vs +0 | visited H = 1 | Δ vs +0 | train layouts (in-sample) | RMSE (test) | calibration slope (test) |
|---|---|---|---|---|---|---|---|
| +0 (A′) | 0.571 | – | 0.623 | – | 0.569 | 0.080 | 0.47 |
| +1× | 0.587 | +0.016 [−0.004, +0.036] (3/2) | 0.626 | +0.003 | 0.599 | 0.069 | 0.58 |
| +2× | 0.595 | +0.025 [+0.001, +0.049] (5/0) | 0.646 | +0.023 | 0.615 | 0.065 | 0.62 |
| **+4×** | **0.628** | **+0.058 [+0.015, +0.100] (5/0)** | 0.650 | +0.026 [−0.057, +0.110] (3/2) | 0.657 | 0.059 | 0.71 |
| constant value | 0.476 | | 0.403 | | 0.483 | | |
| AE × DENSE (privileged) | 0.801 | | 0.793 | | 0.952 | 0.037 | 0.90 |

**Label coverage** (training layouts, 29,992 eligible poses):

| added labels | labels | unique poses labelled | far poses (d ≥ 10) labelled | share of labels on the 10% most-labelled poses |
|---|---|---|---|---|
| +0 | 5,525 | 11.7% | 7.5% | 31% |
| +1× | 11,053 | 18.0% | 13.2% | 29% |
| +2× | 16,575 | 22.5% | 17.8% | 31% |
| +4× | 27,625 | 29.6% | 25.1% | 36% |
| DENSE (privileged) | 29,992 | 100% | 100% | – |

**Closed loop** (+4× vs A′, learned dynamics):

| H | success A′ → +4× | Δ success | Δ executed action optimal | Δ oscillation |
|---|---|---|---|---|
| 1 | 0.147 → 0.147 | 0.000 [−0.106, +0.106] | +0.014 [−0.082, +0.110] | −0.007 |
| 4 | 0.167 → 0.147 | −0.020 [−0.146, +0.106] | −0.014 [−0.064, +0.035] | 0.000 |
| 8 | 0.193 → 0.140 | −0.053 [−0.247, +0.140] | −0.030 [−0.114, +0.054] | +0.001 |

Executed-action optimality (about 0.30–0.35) stays below the constant-value baseline on visited
states (0.37–0.40). Learned dynamics and the H ≥ 4 input shift still dominate in closed loop, as in
the diagnostics.

## Interpretation

1. **Quantity helps only through coverage.** The gain tracks pose coverage, not the label count.
   - Accuracy and calibration improve steadily: RMSE 0.080 → 0.059, slope 0.47 → 0.71, which is
     the distance-to-goal compression found earlier being relieved.
   - Decisions improve much less: in-sample 0.569 → 0.657, against 0.952 with dense labels.
   - Most poses of a training layout still carry no label, and the head does not interpolate to
     them from these features.
2. **Why coverage is sublinear (a structural property, not a bug):** every expert continuation
   ends on a shortest path to the goal, and shortest paths in a layout overlap heavily. The
   off-path states that decide one-step choices (wrong headings, cells beside the path) are
   labelled only when an episode happens to start there.
3. **No closed-loop effect.** This is expected given the small fixed-state gain on visited
   states, and given that closed loop also depends on learned dynamics.

## What this means for the plan

- **"More expert episodes"** would need roughly one episode per pose to reach dense coverage:
  about 30k episodes, or about 300k transitions, for these layouts. Feasible in compute, but
  storage-bound with full-frame trajectories (about 16 kB per frame; 11 GB free).
- **Labels that cover off-path states efficiently need a different source.** Candidates, which
  need approval:
  - **(a) Start-state-only labels:** many short episodes from random poses, storing only the start
    observation and its return. About one label per episode; linear coverage; small storage.
    This changes the data format.
  - **(b) Bellman backups through the learned dynamics** (fitted value iteration on encoded
    random-walk states): V(s) ← max_a R̂ + γ Â V(f(s, a)). This covers every visited state but
    mixes dynamics error into the value, which would confound the decomposition.
  - **(c) Step 2 (representation) in parallel.** Even dense labels give AE only 0.80 on new
    layouts, against 0.94 for the symbolic input, so the representation must improve either way.
- **My recommendation: (a) plus (c).**
  - (a) is the direct, deployable analogue of DENSE, with unchanged label semantics (MC return).
  - (c) addresses the other half of the root cause.
  - (b) is the standard RL answer, but would undercut the separation of value and dynamics error
    that the study depends on.

## Limitations

- **Scope:** top-down only; the same 219 layouts; one value-head architecture.
- **Budget:** the largest is +4× (disk), so the curve beyond that is extrapolation.
- **Statistics:** many outcomes, uncorrected; the closed-loop intervals are wide (30 episodes per seed).
