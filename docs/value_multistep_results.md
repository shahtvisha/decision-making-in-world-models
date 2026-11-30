# Value head trained on multi-step model-predicted latents (D vs B, D-true control): results

Spec (approved before implementation; two clarifications before any result): `docs/value_multistep_spec.md`.
Tables: `docs/value_multistep_tables.md`; cross-experiment table: `docs/synthesis_table.md`.
Figures: `docs/value_multistep_figures/*.svg`. Raw outputs (git-ignored): `outputs/value_multistep/`, `outputs/synthesis/`.

## Result

**Question:** can a value function trained on multi-step model-predicted latents recover decision quality under
accumulated dynamics drift, without changing the world model?

**Answer in this setting: no, not beyond what one-step predicted-latent training (B) already recovers.**
The dynamics are frozen, so prediction accuracy is identical in every condition (asserted by checkpoint hash).
Nothing below is a change in prediction quality.

| pre-registered criterion (5 seeds, mean [95% t-CI over seeds]) | result | met? |
|---|---|---|
| **Primary:** closed-loop success H = 8, D − B | +0.017 [−0.067, +0.101] (3 +, 2 −) | **no** |
| Secondary: closed-loop success H = 4, D − B | −0.016 [−0.107, +0.075] (3 +, 2 −) | no |
| Decision level: fixed-state first-action optimality H = 8, D − B | −0.006 [−0.030, +0.017] | no |
| Decision level: same, H = 4 | −0.016 [−0.034, +0.001] | no |
| Attribution: closed-loop success H = 8, D − D-true | **+0.211 [+0.042, +0.380]** (5/5 +) | yes |
| Attribution: fixed-state optimality H = 8, D − D-true | **+0.048 [+0.024, +0.073]** (5/5 +) | yes |
| Guardrail: closed-loop success H = 1, D − B | **−0.148 [−0.189, −0.107]** (0/5 +) | **violated** |

**Reading (pre-registered §7): "D ≈ B" at H = 4 / 8, with the H = 1 guardrail violated.**

- **Established:**
  - Training the value head on 1–8-step predicted latents did not improve long-horizon action ranking, regret or
    closed-loop success over the one-step predicted-latent head B, and it substantially reduced H = 1 performance
    (success 0.266 → 0.118; fixed-state optimality −0.153).
  - **Exposure to model-predicted inputs matters; state coverage alone does not.** With identical examples,
    targets and order, D beats D-true at H = 4 / 8 (closed loop and fixed states). D-true is similar to A
    (H = 8 success 0.147 vs 0.129; not a pre-registered comparison). B, trained on one-step predictions only,
    shows no detectable difference from D at H = 4 / 8 (H = 8: B 0.341, D 0.358, A 0.129).
  - **At identical prediction accuracy, the decision layer changes H = 8 success from 0.13 (A) to 0.34–0.36
    (B / C / D).** Perfect dynamics with head A (privileged, not achievable) reaches 0.86.
- **Supported explanation (not pre-registered as a criterion):** at depth 8, sibling ranking of predicted end
  states is near chance for *every* head, including D, which was trained on exactly such inputs (0.526–0.536;
  on true latents 0.66–0.80). Accumulated drift appears to remove the fine-grained information needed to order
  neighbouring end states, at least for this value-head class and training data. What B / D still gain at H = 8
  coincides with less spurious value variation across candidate sequences (within-state spread ratio 1.37–1.38
  vs 1.57 for A / D-true), i.e. less for the planner to exploit (a hypothesis).
- **Not established:** that no value function could recover these decisions; that representation shaping
  (Value-Guided JEPA) or hierarchical evaluation (HIQL) would; anything about partial observability.

## Validation (all passed before results were read)

- **`B_check`:** B retrained from the rebuilt one-step examples equals the existing B checkpoint bit for bit (5/5
  seeds), so D's depth-1 examples are B's actual training data and the training setup is identical.
- **Examples:** 66,053 per seed, the same count as B (0 dropped; 1,100 continuation redraws). Depths uniform,
  8,053–8,470 each. D's depth-1 subset (8,272) equals B's inputs and targets bit for bit, and D-true's equals A's.
  D and D-true share every field except the input (tests).
- **Targets:** equal V\* at the PoseGraph rollout end state exactly; equal expert Monte Carlo returns within 3.3e-16
  (500-example samples).
- **D inputs vs the planner's rollout function:** at most 1.2e-4 (float32 batching).
  - **Tolerance change after a failure:** the check was 1e-4 and failed in seeds 1 and 2 (1.2e-4). A float64
    reference showed the builder (≤ 9.0e-5) and the planner's own float32 rollout (≤ 6.9e-5) deviate from exact
    arithmetic by the same order. The tolerance was raised to 5e-4 *after* this failure (logged).
- **Evaluator gate:** the modified closed-loop evaluator reproduced B's logged H = 1 run exactly (200 episodes,
  0 mismatches, all 8,760 actions and poses identical) before any D run.
- **Fixed-state evaluator:** head A's first-action optimality and regret reproduce the rollout attribution's
  held-out results exactly (difference 0.0) at H = 1 / 2 / 4 / 8 in all 5 seeds.
- **Dynamics:** the state hash was identical before and after training in every seed.

## Closed loop (head comparisons; 200 paired held-out episodes per seed)

| H | A | B | D | D-true | D − B | D − D-true |
|---|---|---|---|---|---|---|
| 1 | 0.145 | 0.266 | 0.118 | 0.144 | −0.148 [−0.189, −0.107] | −0.026 [−0.074, +0.022] |
| 4 | 0.198 | 0.307 | 0.291 | 0.157 | −0.016 [−0.107, +0.075] | +0.134 [+0.015, +0.253] |
| 8 | 0.129 | 0.341 | 0.358 | 0.147 | +0.017 [−0.067, +0.101] | +0.211 [+0.042, +0.380] |

- **Per seed:**
  - H = 8, D − B: −0.055, −0.025, +0.120, +0.040, +0.005;
  - H = 8, D − D-true: +0.250, +0.310, +0.355, +0.035, +0.105 (4 of 5 layout CIs exclude 0);
  - H = 1, D − B: −0.13 to −0.20, every layout CI below 0.
- **Failure modes:** D and D-true differ mainly in turning loops (H = 8: −0.138 [−0.254, −0.022]).

## Fixed states by rollout depth (1,000 held-out states, model rollouts; diagnostics)

| depth H | first-action optimality A / B / D / D-true | sibling ranking (|Δd| = 1) A / B / D / D-true | V̂ RMSE A / B / D / D-true |
|---|---|---|---|
| 1 | 0.676 / 0.786 / 0.633 / 0.663 | 0.664 / 0.753 / 0.644 / 0.654 | 0.044 / 0.032 / 0.047 / 0.045 |
| 2 | 0.664 / 0.738 / 0.671 / 0.660 | 0.631 / 0.684 / 0.624 / 0.628 | 0.049 / 0.037 / 0.049 / 0.050 |
| 4 | 0.651 / 0.698 / 0.682 / 0.641 | 0.578 / 0.609 / 0.583 / 0.580 | 0.059 / 0.048 / 0.055 / 0.060 |
| 6 | 0.626 / 0.675 / 0.670 / 0.629 | 0.546 / 0.563 / 0.553 / 0.547 | 0.069 / 0.058 / 0.063 / 0.069 |
| 8 | 0.594 / 0.662 / 0.656 / 0.607 | 0.526 / 0.536 / 0.533 / 0.526 | 0.077 / 0.068 / 0.070 / 0.077 |

- **D never beats B at any depth** on optimality or sibling ranking. The deficit shrinks with depth (optimality
  −0.153 at H = 1, −0.006 at H = 8). This is the pattern expected if D spent most of its examples on deep inputs
  without learning anything about them that B lacks.
- **Ranking degrades with depth for every head,** while on *true* latents at the same depths ranking stays at
  0.76–0.80 (A, B, C, D-true) and optimality reaches 0.96–0.98 at H = 8. So the value heads can rank true distant
  states; the predicted ones are the problem.
- **Value calibration:** on predicted inputs the calibration slope falls with depth for all heads (H = 8: 0.48–0.56).
  The spread ratio is above 1 for all heads (V̂ varies *more* across a state's sequences than V\*), and lowest for
  B / C / D (1.37–1.40 at H = 8) vs A / D-true (1.57).
- **Zero-variance states** (spread ratio undefined, excluded): 9 per seed at H = 1 (every alive one-step successor
  had the same V\*), 0 at every other depth. No state lacked alive sequences.

## Exploratory analyses (no criteria)

- **QRL-motivated, direction dependence:** ranking errors concentrate on **blocked** sibling pairs (H = 1, B:
  0.729 vs 0.852 orientation-only and 0.856 position pairs; the same ordering for every head). Pairs that differ
  only in heading are at most slightly harder than pairs that differ in position (by ≤ 0.04). Walls, not orientation as such, are where
  local value ordering fails.
- **RMSE vs ranking:** at depth 1, lower RMSE goes with better ranking and optimality (B best on all three). At
  depth 8, sibling ranking is flat near chance across heads while RMSE (0.068–0.077) and optimality (0.59–0.66)
  still co-vary. A better RMSE is not a better ranking there, and the H = 8 decision gains are not ranking gains.
- **HIQL-motivated, distance to goal:** for every head, ranking and optimality fall with the start state's distance
  to goal. At H = 8, optimality is 0.84–0.88 for B / C / D from starts ≤ 4 steps away, but 0.52–0.54 for every head
  from starts ≥ 10 steps away (492 of the 1,000 states). Distant decisions stay poor whatever the value head,
  consistent with HIQL's signal-to-noise argument (value differences between neighbouring actions shrink
  relative to error far from the goal).

## Literature integration

The contribution is not a new algorithm. It is an empirical characterization, with prediction accuracy held fixed,
of when a decision layer can compensate for model-induced latent errors.

- **Value-Guided JEPA** (Destrade et al., arXiv:2601.00844) shapes the *representation* so that latent distances
  reflect value. We held representation and predictor fixed and changed only the value layer. The value layer
  does benefit from seeing the predictor's outputs (B, D > A, D-true), but it cannot recover the fine ordering
  lost after many predicted steps. Whether a value-shaped representation would preserve that information under
  prediction is a question our design cannot answer; it would require retraining encoder and dynamics.
- **QRL** (Wang et al., ICML 2023, arXiv:2304.01203) motivates judging value functions by ordering, not regression
  error. Our depth analysis supports that distinction: at depth 8, RMSE differences between heads do not come with
  ranking differences. The exploratory split points to walls (blocked moves) as the locally hardest ordering, the
  same transition class the earlier blocked-transition work identified in the dynamics.
- **HIQL** (Park et al., NeurIPS 2023, arXiv:2307.11949) argues that distant value comparisons are hard because the
  signal is small relative to noise. Our predicted end states at H = 8 combine both problems: they are distant and
  drifted, and ranking from them is near chance. A null result for D therefore points to evaluating nearer, less
  drifted states (e.g. subgoals), a future direction; HIQL was not implemented.

## Limitations

- Top-down S9N2 only (full observability). The research question's partial-observability part is not addressed
  by this experiment.
- One value-head class (`ValueHead(64, [128, 128])`), one training distribution (uniform depths and actions),
  fixed in advance; no other distribution was tried.
- V\* labels require simulator access (training only), as for B.
- Five training seeds; the closed-loop intervals at H = 8 are wide (e.g. B − A in the earlier evaluation).
- The "information removed" reading rests on near-chance ranking for every head trained here, not on a proof
  about the latents.
