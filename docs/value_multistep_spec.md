# Value head trained on multi-step model-predicted latents (D vs B, D-true control): specification

Status: approved 2026-11-30 (with two clarifications: depth-1 subset, zero-variance states). Written before any implementation or result.
Builds on `docs/value_predicted_spec.md` (heads A / B / C), `docs/rollout_attribution_results.md`
(accumulated drift dominates the H = 4 / 8 decision gap) and `docs/dynamics_k8_results.md` (a K = 8 rollout loss
under the K = 4 protocol degraded the model).

## 1. Question

**Can a value function trained on multi-step model-predicted latent states recover decision quality under
accumulated dynamics drift, without changing the world model?**

The dynamics model, encoder, termination head and planner are frozen. Prediction accuracy is therefore
**identical in every condition by construction**. D cannot improve prediction quality, and no result is
described that way. The experiment separates five levels:

| level | measured by | can D change it? |
|---|---|---|
| prediction accuracy | decoded pose accuracy / latent error of the rollouts | **no** (frozen dynamics; asserted by checkpoint hash) |
| value estimation | V̂ vs V\* at the rollout end state: RMSE, bias, calibration slope, spread | yes |
| action ranking | sibling ranking of end states; ordering of candidate sequences | yes |
| decision regret | first-action Q\*-optimality and regret V\*(s) − Q\*(s, a) of the planner | yes |
| closed-loop success | success of the deployed receding-horizon agent | yes |

An improvement at one level is not reported as an improvement at another.

## 2. Literature integration

The contribution is **not** a new JEPA, QRL or HIQL algorithm, and none of them is implemented. The papers sharpen
the question and position the result. Claims about them are limited to what `docs/literature_integration_memo.md`
records from the papers (items marked [unverified] there are not used).

- **Value-Guided Action Planning with JEPA World Models** (Destrade, Bounou, Le Lidec, Ponce, LeCun,
  arXiv:2601.00844).
  - Their idea: shape the *representation* so that distances between latents approximate goal-conditioned value,
    making the latent geometry itself a planning cost.
  - Our experiment is complementary and controlled: the representation and the predictor are **held fixed**,
    and only the value function changes. We ask whether the value layer can learn to interpret the latents the
    *predictor* actually produces after several steps, including their drift.
  - It is not a reproduction: no encoder is reshaped, no value-distance objective is used, and our task is
    single-goal with reward and termination heads.
  - If D fails, representation shaping of their kind is one candidate route; if D succeeds, it shows a cheaper
    decision-layer route exists in this setting. Neither outcome tests their method.
- **Quasimetric RL** (Wang, Torralba, Isola, Zhang, ICML 2023, arXiv:2304.01203).
  - Their idea: optimal goal-reaching costs −V\* form a quasimetric (triangle inequality, not necessarily
    symmetric), and a value function should have that structure.
  - Relevance: our gridworld has walls and orientation, so cost-to-go is direction-dependent (the same cell
    facing different directions has different V\*; a forward move can be blocked). What the planner needs is the
    correct **ordering** of nearby states, whose V\* differ by about one action gap (≈ 0.02), below the
    head's RMSE (0.04–0.08; `docs/literature_integration_memo.md`, §1). Aggregate RMSE can therefore improve without better decisions, and vice versa.
  - This motivates making ranking, not RMSE, the decision-relevant value metric, and an **exploratory** split of
    ranking errors into direction-dependent cases (§6). QRL is not implemented.
- **HIQL** (Park, Ghosh, Eysenbach, Levine, NeurIPS 2023, arXiv:2307.11949).
  - Their argument: for distant goals, value differences between neighbouring actions are small relative to value
    noise, so a flat value function ranks actions poorly; intermediate subgoals reduce the difficulty.
  - Relevance: our long-horizon planner evaluates V̂ at a *distant predicted* state; drift adds input noise to an
    already low signal-to-noise comparison. An **exploratory** analysis bins ranking accuracy by the true
    distance to goal (§6).
  - If D cannot recover decisions, hierarchical evaluation of nearer, less drifted subgoals is a candidate future
    direction. HIQL is not implemented.

## 3. Conditions

All three heads use the same architecture, optimizer and training protocol as B (`ValueHead(64, [128, 128])`,
24,961 parameters; MSE; Adam lr 1e-3; batch 256; ≤ 300 epochs; patience 15 on the condition's own validation
loss; `seed_everything(seed)` before building the head; the same loader seed).

- **B (existing, baseline):** one-step predicted-latent head, `outputs/value_predicted/<run>/B/value.pt`. Not
  retrained. Its closed-loop runs (`outputs/closed_loop_eval/<run>/B`) are the baseline.
- **D (intervention):** multi-step predicted-latent head.
- **D-true (coverage control):** identical examples and targets to D, true latent inputs.
- **A** (true one-step latents) is reported as a reference, not compared in the criteria.

### Example construction (D and D-true)

- **Start from B's example list:** the same parents (22,100 train / 4,484 validation start states of
  `data/core_s9n2_topdown_start_labels_v1`), the same first action a₀ (all three per parent), the same order.
- **Per example i,** with a fixed seeded generator (`value_multistep.example_seed`):
  - depth k_i ~ Uniform{1, …, 8} (fixed in advance; no other distribution is tried);
  - continuation a₁ … a_{k−1} ~ Uniform{left, right, forward}. This matches the planner's candidate set, which
    contains *all* 3^H sequences.
  - true end state s_k from `PoseGraph` (blocked forward keeps the pose, as in B);
  - **terminal handling as in B:** if the true sequence enters the goal at any step ≤ k, the continuation is
    redrawn (up to 20 times, seeded); if a₀ itself enters the goal the example is excluded, as in B. Redraws and
    exclusions are counted and reported. This keeps the example count equal to B's.
  - **target:** V\*(s_k) (exact oracle, as B).
- **Inputs:**
  - **D:** ẑ_k = the frozen `current_K4` dynamics' autoregressive rollout of (z_parent, a₀ … a_{k−1}), exactly as
    the planner computes it;
  - **D-true:** z(s_k), the frozen encoder's latent of the rendered observation of s_k.
- **Verification (tests and assertions, before training):**
  1. D's depth-1 examples (about 1/8 of D) are a **subset** of B's examples: each one must match the B example
     with the same (parent, a₀) bit for bit, in input and target. The rest of D (depths 2–8) differs from B by
     design; the D dataset as a whole is not identical to B;
  2. D and D-true have identical (parent, action sequence, k, target, order); only the input differs;
  3. D-true examples with k = 1 equal A's examples;
  4. D's rollout equals the planner's rollout function on the same sequences;
  5. the heads receive only 64-d latents; poses, layouts and V\* are used only to build examples and to evaluate
     (existing separation test, plus an assertion on the head inputs);
  6. the dynamics checkpoint hash is the same in every condition.
- **Information use:** V\* labels are used only for training targets and evaluation, as for B. At inference the
  agent receives only its own observation and the encoder / dynamics latents.

## 4. Evaluation

### Closed loop

- D and D-true, H = 1 / 4 / 8, the same 200 paired held-out episodes per seed (50 held-out layouts) as
  `closed_loop_eval`, frozen dynamics, unchanged planner; B and A from the existing runs.
- **Evaluator validation gate:** before any D run, the modified evaluator (head path option) must reproduce B's
  logged H = 1 decisions exactly for seed 0 (`--compare-to`).

### Fixed states, by rollout depth (diagnostics supporting the pre-registered comparisons)

- **States:** the same 1,000 held-out start states as the rollout attribution (`sample_seed` 0, 50 held-out
  layouts), identical for every seed and head.
- **Depths H = 1, 2, 4, 6, 8,** all 3^H action sequences per state, autoregressive model rollouts (primary
  input) and true latents (reference). Sequences that truly terminate before H are excluded from the value
  metrics (as in training) but kept in the planner objective.
- **At each depth, per head:**
  - **value estimation:** RMSE and bias of V̂(end) against V\*(s_H); calibration slope (OLS slope of V̂ on V\*,
    as `value_ranking_eval`); **within-state spread ratio**: the mean over states of std(V̂) / std(V\*) across
    that state's sequences (flattening shows as a ratio well below 1). States whose alive sequences all have the same V\* (std(V\*) <
    1e-9, e.g. too few alive sequences or a single reachable end value) have an undefined ratio: they are
    excluded from the mean, and their count is reported per depth, seed and head;
  - **sibling ranking:** pairs of sequences sharing the first H − 1 actions and differing only in the last,
    both alive, whose true end states differ by one step to goal (|Δd| = 1, the existing definition); accuracy
    of V̂'s ordering; also all non-tied sibling pairs. Ties (|ΔV\*| < 1e-9) excluded and counted;
  - **first-action Q\*-optimality and regret:** the deployed objective J = R̂ + γ^H Â V̂ (learned reward and
    termination, head swapped), first-action values as the planner; optimal if Q\*(s, a) ≥ V\*(s) − 1e-9;
    regret V\*(s) − Q\*(s, a).
- No depth is selected after seeing the results.

## 5. Pre-registered criteria

Seeds are the replication unit (n = 5); each seed's value is a paired mean (same episodes / states). Mean
[95% t-CI over seeds], with sign counts. Per-seed layout-cluster bootstrap CIs are reported. Episodes and states
are not replications.

| role | quantity | rule |
|---|---|---|
| **Primary** | closed-loop success at **H = 8**, D − B | lower CI bound > 0 |
| Secondary | closed-loop success at H = 4, D − B | lower CI bound > 0 |
| Key decision-level secondary | fixed-state first-action Q\*-optimality at H = 8 and H = 4, D − B (held-out, model rollouts); regret reported alongside | lower CI bound > 0 (optimality) |
| Attribution | D − D-true: closed-loop success at H = 8, and fixed-state optimality at H = 8 | lower CI bound > 0 |
| Guardrail | closed-loop success at H = 1, D − B | violated if upper CI bound < 0 |

Thresholds and outcomes are fixed here and are not changed after seeing results. No seeds, episodes or depths
are added.

## 6. Exploratory analyses (no criteria; labelled exploratory in the report)

- **QRL-motivated, direction dependence of ranking errors:** sibling-ranking accuracy (all depths, all heads)
  split into (i) **orientation-only** pairs (same cell, different heading: the direction-dependent part of the
  cost-to-go), (ii) **position** pairs, (iii) pairs where one sibling is a **blocked** forward move.
- **RMSE vs ranking dissociation:** across heads A / B / C / D / D-true and depths, whether lower value RMSE
  comes with better sibling ranking and optimality.
- **HIQL-motivated, distance to goal:** sibling ranking and optimality binned by true steps to goal of the start
  state, bins fixed now: ≤ 4, 5–9, ≥ 10.

## 7. Reading, fixed in advance

- **Strongest positive:** identical dynamics and prediction accuracy; D ranks better than B; D > D-true;
  H = 8 success improves; no H = 1 guardrail violation. This supports: **exposure to model-induced latent
  shifts during value training makes the decision layer more robust to them**, so part of the long-horizon
  decision loss is recoverable at the value interface in this setting. It does **not** show that all drift is
  recoverable, nor that prediction accuracy improved.
- **D ≈ D-true > B:** the gain comes from broader target-state coverage, not from exposure to drift.
- **D ≈ B (null), with teacher forcing still recovering most of the gap:** accumulated drift removes
  information the decision needs from the predicted end state, at least for this value-head class; better
  multi-step prediction (or nearer evaluation points, as in hierarchical planning) would be needed.
- **Fixed-state gain without closed-loop gain:** decision quality improves at fixed states but does not
  translate into success (as for start-state labels earlier).
- **Guardrail violated:** a short- vs long-horizon trade-off, reported with any other result.

## 8. Risks and controls

- **Coverage confound:** D-true.
- **Value flattening** (noisy inputs shrink V̂ toward the mean): calibration slope and spread ratio. A
  success gain with collapsed spread and no ranking gain is not called better ranking.
- **Low power at H = 8** (earlier B − A CI [−0.005, +0.429]): the fixed-state optimality metric is a
  pre-registered secondary; no post hoc additions.
- **Evaluator changes:** the reproduction gate in §4; head paths recorded in every output.
- **Label errors:** verification items 1–4; V\*(s_k) cross-checked against `PoseGraph` rollouts for a sample.
- **Time:** a cut order fixed now, applied only if runtime forces it: (1) D-true closed loop at H = 1, then
  (2) D-true closed loop at H = 4. Never cut: D at H = 1 / 4 / 8, D-true at H = 8, the fixed-state metrics.

## 9. Compute (CPU, single-threaded) and deliverables

- Example construction and head training: minutes per seed and head.
- Closed loop: 2 heads × 5 seeds × H = 1 / 4 / 8 as 10 parallel jobs, about 1–1.5 h on an idle machine
  (3–5× longer under the load seen during the K = 8 runs).
- Fixed-state depth diagnostics: about 1–2 h in parallel.
- **Deliverables:** `value_multistep` config section; example builder and evaluation code with tests;
  `scripts/{run,eval,report}_value_multistep.py`; outputs `outputs/value_multistep/`;
  `docs/value_multistep_results.md` (with a literature-integration section), tables, figures; research-log
  entry.
- **Cross-experiment synthesis (analysis of existing outputs, not a new experiment):** one table and figure
  relating prediction accuracy, value estimation, ranking, regret and closed-loop success across A / B / C /
  D / D-true, V1 / V2, K = 8 and the privileged references. Missing measurements are shown as missing, not
  computed by new runs.
