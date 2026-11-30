# Start-state value labels: specification

Status: written 2026-11-29, before implementation (approved: option (a) of
`docs/value_labels_results.md`, with the user's requirements below).

## Question

Step 1 showed that extra expert episodes mostly relabel the same poses: 4× the labels covered
only 29.6% of poses and recovered 24% of the dense-label gain.

**Does labelling a diverse sample of distinct (layout, position, orientation) states recover the
gain, and is it the coverage, rather than the number of examples, that does it?**

## Data: one label per distinct start state

For every sampled start state:
1. **Training layouts only** (the 219 labelled training layouts; validation states come from the
   49 labelled validation layouts and are used only for early stopping). Never a test layout.
2. **Agent-visible input:** reset the layout, place the agent at the pose, and store the
   rendered observation. This is the same rendering the agent receives; it contains no pose,
   layout or V\*.
3. **Label:** follow the verified shortest-path expert from that pose to the goal, and take the
   discounted return of the recorded rewards under the existing convention (R = 1, c = 0.01,
   γ = 0.99).
4. **Verification:** the label must equal the exact V\*(s) (|Δ| ≤ 1e-9). Any mismatch aborts.
5. **Deduplication:** states are drawn **without replacement** from the eligible poses
   (goal-connected, non-terminal) of the split's layouts, so no start pose repeats.
6. **Coverage tracking:**
   - per batch of 1,105 states (= 5,525 / 5), the number of poses not labelled before, either by
     the base expert labels or by earlier batches;
   - cumulative unique coverage of eligible poses;
   - coverage of far poses (d ≥ 10).

**Separation of information:**
- The simulator places the agent, executes the expert and checks against V\*. All of that is
  privileged and lives only in the collection script.
- The stored training data are `observations` (rendered frames) and `returns` (labels). The pose,
  layout key and V\* go to a separate audit file that no training code reads.
- The value head receives only the encoder features of the rendered observation.

**Sampling order:** one fixed random permutation of all eligible training poses (seeded,
`value_startlabels.sample_seed`). Budgets are prefixes of it, so they are nested.

## Conditions and the coverage control

Added labels = the same counts as step 1, so the comparison is at an **equal number of examples**:

| added labels | step 1 (expert episodes) | this arm (distinct start states) |
|---|---|---|
| +0 | A′ | A′ (the same head) |
| about 5.5k | m1 | s1 |
| about 11k | m2 | s2 |
| 22.1k | m4 | s4 |

- At equal counts, step 1 and this arm differ in **coverage** (unique poses labelled), not in
  quantity. The coverage numbers of both arms are reported side by side.
- Validation labels use the same scheme: base plus an equal multiple of distinct start states of
  the validation layouts.
- Training: value head only, the existing MSE objective and settings, `seed_everything(seed)`
  before building, base examples first in the same order. s0 must reproduce A′ bit for bit.
- Fixed: encoder, termination head, dynamics, planner, test split.

## Evaluation

Identical to step 1:
- **Fixed states:** one-step greedy optimality, sibling ranking, RMSE, calibration, on TestAll,
  expert test, visited H = 1 / 4 / 8, and train layouts. AE input.
- **Closed loop** with learned dynamics for s4 against A′.
- **References:** constant value; AE × DENSE (0.801); step 1 m1–m4.

## Pre-registered criteria

- **Primary:** s4 − A′ greedy optimality on TestAll and on visited H = 1; both 95% CIs exclude 0.
- **Coverage, rather than quantity:** s_k − m_k greedy optimality on TestAll at every matched
  count k. A positive difference with a CI excluding 0, at equal counts, is evidence for coverage.
  It is reported for k = 1, 2, 4.
- **Closed loop:** reported separately; no inference from fixed-state metrics.

## Caveats stated in advance

- This arm is close to the root-cause UNI/DENSE label sets, but with Monte Carlo labels from an
  executed expert and rendered observations. It tests whether that gain survives with labels
  obtained this way, and the matched-count coverage question.
- Placing the agent at an arbitrary pose is a simulator capability (as the expert is). The labels
  are therefore not obtainable by an agent that can only reset to the start distribution; they are
  "privileged collection, agent-visible inputs".
- The AE representation limit (AE × DENSE 0.80 vs SYM × DENSE 0.94) is not addressed here; that is
  `docs/value_representation_spec.md`.
