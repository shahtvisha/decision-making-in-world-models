# Value head trained on dynamics-predicted successor latents: specification

Status: written 2026-11-29, before implementation and before any result (approved).
Motivation: `docs/value_startlabels_results.md`. A head trained on true latents ranks true
successors well (0.754 at visited H = 1 states), but not the *predicted* successor latents the
planner scores (0.626). One step of dynamics error moves V̂ by about the one-step value gap.

## Question

Can a value head trained on dynamics-predicted successor latents compensate for the input shift
of the learned dynamics, improving action selection and closed-loop performance?

## Frozen

- Encoder, dynamics (`current_K4`), termination head, planner, environment and reward
  configuration, and the splits.
- The core suite and every existing output stay untouched. New outputs go to
  `outputs/value_predicted/`.

## Training data: (parent, action) examples

- **Parents:** the distinct start states of `data/core_s9n2_topdown_start_labels_v1`.
  - Train: 22,100 states from the 219 labelled training layouts.
  - Validation: 4,484 states from the 49 validation layouts, used only for early stopping.
  - No test layout is used for training or model selection.
- **For each parent s and each action a ∈ {left, right, forward}** (all three, not only the expert's):
  - **z_s:** the frozen encoder's latent of the parent's agent-visible observation (the rendered
    frame; identical to the stored observation, audited).
  - **s′:** the simulator successor (`PoseGraph.next_pose`). Blocked forward keeps the pose, so
    s′ = s and the target is V\*(s); this is MiniGrid semantics, preserved.
  - **Target:** V\*(s′), the exact oracle value. It is verified against value iteration, and
    against a Monte Carlo return of the expert from s′ for a sample.
  - **Reward:** r(s, a) is kept separate and is never part of the target. The value head
    estimates V(s′); the planner scores Q(s, a) = r(s, a) + γ (1 − term) V(s′) exactly as before.
  - **Terminal successors** (moving onto the goal) are excluded from value training: V\*(terminal)
    = 0 by definition, and the planner's score does not use it (it is multiplied by the survival
    term). They are counted and reported. This matches the base value head, which is never
    trained on terminal observations.
- **Inputs by condition:**
  - **A, true:** z(s′), the encoder's latent of the rendered successor observation.
  - **B, predicted:** ẑ′ = f(z_s, a), the frozen dynamics' one-step prediction. This is the
    planner's first rollout step (asserted in a test).
  - **C, mixed** (secondary): per example, either A's or B's input, by a fixed seeded coin
    (p = ½, `value_predicted.mixed_seed`).
    - The example count, targets and order are identical to A and B, so the training budget is equal.
- **Duplicates:**
  - A successor state can be reached from several (parent, action) pairs (up to three parents
    per pose, plus blocked-forward self-loops).
  - A and B use the **same example list**: the same targets, count and order; only the input
    differs. In A, duplicates are identical inputs; in B they are distinct predictions with the
    same target.
  - Unique successor counts and duplicate counts are reported.
- **Ties:**
  - Siblings with equal V\*(s′) within 1e-9 are excluded from ranking metrics and counted.
  - In the greedy decision, every action with Q\* within 1e-9 of V\*(s) counts as optimal.
  - Training is unaffected (regression).
- **Agent-visible inputs only:** the head receives a 64-d latent only, never a pose, layout or V\*.
  Poses and keys are used only to build the examples and to evaluate.

## Training (controlled across conditions)

- The core-suite value-head architecture: `ValueHead(64, [128, 128])`, 24,961 trainable
  parameters (recorded).
- **Settings:** MSE to V\*(s′); Adam lr 1e-3; batch 256; at most 300 epochs; early stopping
  (patience 15) on the validation loss of the same condition.
- **Controls:** `seed_everything(seed)` before building the head (identical initialization for
  A / B / C) and the same loader seed (identical batch order). The 5 training seeds use their
  own encoder and dynamics.
- **Compute:** CPU, single-threaded, as all earlier runs.
  - Profiled 2026-11-29: Apple MPS is 11× slower for this head (0.266 vs 0.024 s per epoch) and no
    faster for the H = 8 rollout (15.9 vs 14.7 ms for 6,561 candidates).
  - No CUDA device is present, so the GPU gives no benefit and would break comparability with
    the CPU-logged runs.

## Evaluation

**Fixed states (primary).** For every parent state of a set, all three actions; identical states
and actions for every head.
- **Sets:**
  - **held-out:** all eligible poses of the 50 labelled test layouts;
  - **visited H = 1 / 4 / 8:** unique states of the original agent, test episodes;
  - **in-sample:** all eligible poses of the training layouts, split into the training parents
    (seen) and the remaining poses (unseen poses of seen layouts).
- **For each head, on predicted successor latents (primary) and on true successor latents:**
  - sibling ranking at |Δd| = 1 and overall (terminal successors excluded, ties counted);
  - one-step greedy decision argmax_a r(s, a) + γ (1 − term) V̂(input), with the true reward and
    termination: Q\*-optimal agreement and regret V\*(s) − Q\*(s, a);
  - V̂ error against V\*(s′) on non-terminal successors: RMSE, bias, calibration slope;
  - input sensitivity, mean |V̂(ẑ′) − V̂(z(s′))|.
- **Deployed objective at fixed visited states:** the planner's own first action (learned reward,
  termination and dynamics; H = 1 / 4 / 8), Q\*-optimal or not (`value_ranking_eval.evaluate_states`).

**Closed loop** (the actual receding-horizon pipeline, `run_value_diagnostics --value-checkpoint`):
- A, B and C; the same 30 held-out episodes; H = 1 / 4 / 8; 5 seeds.
- **Metrics:** success, return, steps to goal (successful episodes), per-step regret, executed-action
  optimality, oscillation, and the failure mode of each failed episode: timeout with oscillation
  vs. other.
- **H = 1 is the primary closed-loop horizon:** B is trained on one-step predictions. At
  H = 4 / 8 the head scores multi-step predictions, outside its training distribution.

**Statistics:**
- Seeds are the replications (n = 5).
- B − A (and C − A) are paired within seed on identical states and actions; mean [95% t-CI]
  with signs.
- Sample, tie and layout counts are reported. Action pairs and states are not replications.

**References:** A′ (the original head size and labels), s4 (start-state head trained on the
parents' true latents), constant value.

## Pre-registered criteria

- **Primary (fixed states, held-out layouts, predicted latents):** B − A > 0 with a 95% CI
  excluding 0 for both sibling ranking |Δd| = 1 and one-step greedy optimality. The same test is
  reported for visited H = 1 states.
- **Preservation on true latents:** B − A on held-out true latents, greedy optimality, CI lower
  bound > −0.03 (non-inferiority margin, fixed here).
- **Closed loop:** B − A success and return at H = 1 (primary), and H = 4 / 8; reported
  separately. A fixed-state improvement is not taken as a closed-loop improvement.
- **Generalization:** the in-sample and held-out effects are reported side by side.
- **Correction vs overfitting:**
  - B − A on held-out predicted latents vs on the training parents (seen);
  - the change in input sensitivity |V̂(ẑ′) − V̂(z(s′))|.
  - A correction should transfer to held-out layouts. Overfitting would show as a gain on seen
    parents only.
- **No tuning:** nothing is tuned on test layouts or test planning outcomes. There is no
  hyperparameter search: all settings are the core-suite head settings.

## Caveats stated in advance

- **Labels require simulator access** (successor states and V\*): privileged collection with
  agent-visible inputs, as for the start-state labels.
- **One-step only:** B is trained on one-step predictions only. Any H ≥ 4 effect is
  out-of-distribution by design.
- **C is secondary** and uses a fixed 50/50 mix. Other mixing ratios are not explored.
