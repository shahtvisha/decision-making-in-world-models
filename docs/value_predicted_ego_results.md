# Egocentric replication of predicted-latent value training (A-ego vs B-ego): results

Spec (approved and written before any egocentric head was trained): `docs/value_predicted_ego_spec.md`.
Tables: `docs/value_predicted_ego_tables.md`. Figures: `docs/value_predicted_ego_figures/*.svg`.
Raw outputs (git-ignored): `outputs/value_predicted/egocentric_seed{0-4}/`, `outputs/value_predicted/ego_gates/`,
`outputs/value_predicted/egocentric_report/`.

**Scope:** an observation-regime replication in the same environment (MiniGrid SimpleCrossingS9N2, same layouts,
splits and evaluation episodes). Not evidence of general POMDP competence, memory, or generalization to a new
environment. The agent is memoryless (single-frame encoder and dynamics).

## 1. Confirmatory primary outcome

**Closed-loop success at H = 1, B-ego − A-ego: +0.116 [+0.043, +0.189] (95% t-CI over 5 seeds), positive in 5/5
seeds. Pre-specified interpretation: replicated** (lower CI bound > 0).

| seed | A-ego | B-ego | B − A [layout-cluster bootstrap 95% CI] |
|---|---|---|---|
| 0 | 0.145 | 0.325 | +0.180 [+0.101, +0.258] |
| 1 | 0.130 | 0.295 | +0.165 [+0.085, +0.251] |
| 2 | 0.165 | 0.255 | +0.090 [+0.041, +0.138] |
| 3 | 0.145 | 0.255 | +0.110 [+0.038, +0.192] |
| 4 | 0.180 | 0.215 | +0.035 [−0.021, +0.099] |

- **Effect size:** nearly identical to the top-down result on the same episodes (B − A +0.121 [+0.067, +0.175], 5/5).
- **Within-seed uncertainty:** seed 4's within-seed layout interval includes 0; the other four exclude it.
- **Scope of the comparison:** the two modes are compared only through their within-mode differences. Success
  levels are not compared across modes.

## 2. Secondary outcomes (descriptive)

**Closed loop (200 paired episodes per seed):**

| H | A-ego success | B-ego success | B − A success | B − A return |
|---|---|---|---|---|
| 1 | 0.153 | 0.269 | +0.116 [+0.043, +0.189] (5/5) | +0.178 [+0.067, +0.290] |
| 4 | 0.291 | 0.354 | +0.063 [−0.019, +0.145] (4/5) | +0.097 [−0.030, +0.224] |
| 8 | 0.323 | 0.428 | +0.105 [+0.025, +0.185] (5/5) | +0.160 [+0.038, +0.282] |

- **H = 8 result:** B − A's interval excludes 0, but H = 8 is secondary and not corrected for multiple comparisons.
- **H = 1 failure modes:** B-ego replaces wall-bump loops with turning loops. Wall-bump episodes fall from 0.79 to
  0.18 (−0.61); turning-loop episodes rise from 0.06 to 0.53. Most of A-ego's H = 1 failures are walking into
  walls.

**Fixed states, one step (held-out layouts; the original B spec's fixed-state metrics):**

| input | greedy optimality A / B (B − A) | sibling ranking \|Δd\| = 1, A / B | value RMSE A / B |
|---|---|---|---|
| predicted successors | 0.361 / 0.710 (**+0.349 [+0.302, +0.396]**) | 0.480 / 0.701 | 0.132 / 0.074 |
| true successors | 0.768 / 0.733 (−0.034 [−0.062, −0.006]) | 0.750 / 0.739 | 0.072 / 0.079 |

- **On predicted inputs, A is below chance:** it ranks predicted siblings at 0.48. B restores ranking. On true
  inputs B loses slightly, the same trade-off as in top-down.

**Fixed states, deployed objective (1,000 held-out states, model rollouts):** first-action optimality B − A is
+0.356 [+0.291, +0.421] at H = 1, but +0.012 [−0.011, +0.035] at H = 4 and +0.003 [−0.012, +0.017] at H = 8.
- **The H = 8 closed-loop gain has no fixed-state counterpart:** it does not come from better first-action choices
  at these held-out states.
- **Unexplained:** where the gain does come from is not established here.

**Prediction diagnostic:**
- The frozen egocentric dynamics' one-step latent error on held-out poses is 4.12 [4.10, 4.13].
- It is identical for A and B by construction.
- The top-down value (1.14) comes from a different encoder with a different latent scale and is not comparable.

## 3. Exploratory analyses (no criteria): observation aliasing

- **Aliasing rate:**
  - 36% of poses share their egocentric frame with another pose of the same layout (spec; validation layouts, all
    poses);
  - 247 of the 1,000 held-out start states are aliased (24.7%; a different population, eligible start states).
- **Irreducible value error:** among poses that share a frame, V\* spans 0.52 on average. A frame-based value head
  cannot fit both, which explains the 6× higher validation MSE of both egocentric heads (about 0.006 vs about 0.001
  top-down).
- **Decisions by aliasing status (H = 1, model rollouts):**
  - aliased start states: A-ego 0.091, B-ego 0.834 optimal (B − A +0.743);
  - non-aliased: A-ego 0.442, B-ego 0.671 (B − A +0.229).
  - At H = 4 and 8 there is no B − A difference in either group.
- **Reading (hypothesis):**
  - Aliased frames are disproportionately views dominated by a wall, where the decisive one-step comparison is
    against a blocked forward move.
  - The dynamics' error on blocked moves then pushes the predicted latent off A's training distribution, and A
    chooses forward (consistent with A's 0.79 wall-bump rate).
  - B is trained on exactly those predicted inputs.
  - This links the egocentric result to the earlier blocked-transition diagnostic, but was not tested here.

## Gates (all passed before training)

1. **Frame audit** (`python -m scripts.audit_egocentric_frames`): 3,086 rendered egocentric frames equal the stored
   dataset frames (train, val, test), 0 mismatches.
2. **A/B identity:** one example list (66,053 train / 13,403 validation); identical parents, actions, targets and
   order; only the input differs. C was not trained.
3. **Targets:** exact PoseGraph V\*; expert Monte Carlo cross-check within 3.3e-16.
4. **Evaluator reproduction:**
   - with the core egocentric value head, the evaluator reproduced the core suite's logged egocentric H = 1 runs in
     all 5 seeds on every logged quantity;
   - per episode, seed, success, length and return; per step, steps-to-goal (identical) and regret
     (|Δ| = 0.0 exactly);
   - the core log records no actions, so this is a trajectory fingerprint, not literal action identity (stated in
     the spec before running).
5. **No privileged inference input:** the deployed agent path is unchanged; the separation test passes.
6. **Frozen models:** encoder, dynamics, termination and core value parameters hashed before and after training,
   unchanged in every seed.
- **Recorded as unavailable:** egocentric visited-state sets and the A′ / s4 reference heads (never built for
  egocentric).

## Conclusions

- **Established (pre-registered):** training the value head on one-step model-predicted latents instead of true
  latents improves H = 1 closed-loop success under egocentric observations, by +0.116 [+0.043, +0.189] (5/5 seeds),
  nearly the same as under top-down observations, in the same environment, with frozen world models.
- **Descriptive:**
  - the gain coincides with a large fixed-state improvement on predicted inputs at H = 1, and a small loss on true
    inputs;
  - at H = 8 closed loop B − A is also positive (+0.105), without a fixed-state counterpart.
- **Not established:**
  - memory or POMDP competence (the agent is memoryless);
  - any claim about other environments;
  - the mechanism behind the aliased-state difference (hypothesis above).

## Limitations

- **One environment;** a single 7×7 egocentric view; single-frame `current_K4` dynamics (history models excluded to
  keep the comparison matched to top-down).
- **Parents** come from a top-down label collection (used as poses only).
- **Five training seeds.**
- **Secondary and exploratory analyses** are uncorrected and descriptive.
