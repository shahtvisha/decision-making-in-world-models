# Research Specification

*Living protocol document. The chronological record of changes is
`research_log.md`. Changes to anything marked **pre-registered** must be
logged there as deviations, with a reason, before results that depend on
them are examined.*

Last updated: 2026-11-28.

## 1. Research question

> How do errors in vision-based world-model predictions affect sequential
> decision quality, particularly as the planning horizon increases, in
> partially observed environments?

The goal is not the most accurate visual predictor. It is to understand:
- whether predictions support good decisions;
- how errors propagate through imagined trajectories;
- when longer-horizon planning helps or hurts actual task performance.

## 2. Positioning: what is already known

| Work | Setting | Finding relevant to us |
|---|---|---|
| Lambert et al., *Objective Mismatch in MBRL*, L4DC 2020 (arXiv 2002.04523) | continuous control, state | One-step likelihood is not always correlated with control performance. |
| Jiang, Kulesza, Singh, Lewis, *Dependence of Effective Planning Horizon on Model Accuracy*, AAMAS 2015 / IJCAI 2016 | tabular MDPs | With a learned model, a horizon shorter than the true one can be better: the horizon acts as a regularizer. |
| Grimm et al., *Value Equivalence Principle*, NeurIPS 2020 (arXiv 2011.03506) | theory | Models need to be correct only on value-relevant quantities. |
| Wang, Fan, Huang, *Not All Errors Matter: DRPE*, arXiv 2609.32322 (Sep 2026) | 12-D factored gridworld, **not visual, fully observed**, controlled noise models, depth-D exhaustive search with an exact V* heuristic | Total error ρ = −0.25 vs. decision-relevant error ρ = −0.84 with success; iso-error pairs differ by up to 60 pp. It analyses depth {1, 2, 4}. Within 7 *learned* models, neither metric ranks reliably. |
| Lu et al., *When Do Better Visual World Models Make Better Plans?*, arXiv 2611.28919 (Nov 2026) | visual latent planning (LeWM, DINO-WM), CEM with **fixed H = 25** | Continued training lowers prediction error in 18/18 configurations but improves selection in only 7. Splits failures into "prediction failure" vs. "objective failure" using executed true futures. **No horizon sweep, no partial observability.** |
| Pandya, *pico-WAM*, arXiv 2611.01039 (Oct 2026) | Push-T, state supplied | Candidate rank correlation, selection regret, optimism. Better ranking need not give better control. The role of the horizon is left open. |
| Wang et al., *Action-Consequence Alignment*, arXiv 2610.04539 | visual, continuous | Low prediction error can coexist with weak action sensitivity. |
| Weihs et al., *Bridging the Imitation Gap*, NeurIPS 2021 (arXiv 2007.12173) | partially observed agents vs. privileged experts | A privileged expert's actions can be unattainable from observations, so a state-informed reference overstates achievable performance. |
| Zhou et al., *DINO-WM*, 2025 | visual latent planning | Frozen DINOv2 patch features, terminal-only goal-image cost (Eq. 4), CEM-MPC. |

These summaries come from the papers' abstracts and text read on
2026-11-28. Where only part of a text was readable, the read notes in
research_log.md say so.

**Consequence for our hypotheses.** "Comparable prediction error does not
imply comparable decisions" (the proposal's H1) has already been shown
(DRPE in a non-visual setting; Lu et al. in visual latent planning). We
treat it as a premise to *replicate* in our setting, not as the main
contribution. The gaps none of the papers above cover, and therefore our
contribution:

1. **Planning horizon × compounding error**, with exact search and an exact
   oracle, so neither search error nor oracle noise confounds the effect.
2. **Partial observability and memory**: current-frame vs. history models,
   evaluated against a state-informed upper bound *and* an
   observation-constrained reference.
3. **Failure decomposition** into dynamics, representation, objective
   (reward/termination/value heads), partial observability, and planner
   exploitation, at every decision.

## 3. Benchmark (pre-registered)

- **Environment:** MiniGrid SimpleCrossing (walls with one gap per river;
  goal fixed in the bottom-right corner; layout randomized by seed).
  Difficulty ladder: S9N1 → **S9N2 (primary)** → S9N3 → S11N5.
  LavaCrossing (irreversible failure) is an optional extension.
- **Observations:** egocentric 7×7 view rendered as RGB, 56×56 at 8 px per
  tile, with occluded cells black; images only, with no compass and no
  mission string. Top-down RGB is used for debugging and as a fully
  observed control.
- **Actions:** left, right, forward (MiniGrid indices 0, 1, 2).
- **Start:** uniformly random free cell and direction, drawn from the
  seeded RNG.
- **Splits: by layout content, never by seed or transition.** Distinct
  layouts in the first 3000 seeds: S9N1 = 42, S9N2 ≈ 450, S9N3 ≈ 900,
  S11N5 ≈ 2200, so seed ranges would leak layouts. Seeds are grouped by a
  layout hash and the groups are split 70/15/15 (seeded).
- **Goal representation:** the goal is part of the scene (the green tile),
  so no goal image is used for the primary objective. Egocentric goal
  images are undefined (they depend on orientation and occlusion).

## 4. Task reward, discount, and oracle conventions (pre-registered)

A shared task objective is used by the planner **and** every oracle (config
section `task`):

| Quantity | Value | Reason |
|---|---|---|
| goal reward R | 1.0 | Reaching the goal dominates: R ≫ c · (longest path ≈ 30). |
| step cost c | 0.01 | Makes delay costly even at γ = 1. The terminal-only oscillation finding (2026-11-28) shows delay must be penalized. |
| discount γ | 0.99 | Effective horizon ≈ 100 ≫ path lengths, so long-range value is barely distorted. One wasted step costs exactly V*(d) − V*(d+1) = γ^(d−1) (c + (1−γ) R) ≈ 0.0165 at d = 20. |
| lava reward | unset | Only for LavaCrossing; must be set explicitly. |

- **Termination:** reaching the goal (reward R, absorbing, value 0
  thereafter). **Truncation** (time limit) ends an episode without a terminal
  value. The oracle's V* ignores the time limit, because episode limits
  (4·size²) are far longer than shortest paths.
- **State-informed oracle:** exact Q*(s, a) and V*(s) by value iteration on
  the pose graph (x, y, direction). Three equivalences hold by construction
  and are tested:
  1. the planning-aligned oracle G_sim(c) = Σγ^k r_k + γ^H V*(s_H) reduces
     to Q* at the first action, for every H;
  2. the fixed-continuation oracle Q^π_H with π = shortest-path expert and a
     V* terminal value equals Q* for every H;
  3. the planner's TaskObjective with exact components equals G_sim.

  The fixed-continuation oracle is therefore **not an independent headline
  metric** in deterministic MiniGrid. With a non-optimal π it would measure
  something else, robustness to a poor continuation; it is kept only as a
  consistency check.
- **Sensitivity analysis (small, after the main results):**
  γ ∈ {0.95, 0.99, 1.0} × c ∈ {0, 0.01, 0.05}, excluding (γ = 1, c = 0),
  which has no delay penalty. Held-out seeds and models stay fixed; only
  the objective and oracle change. Report whether the *ordering* of models
  and horizons is stable.

## 5. Planner (pre-registered)

- **Exhaustive enumeration** of all 3^H sequences, so the argmax is exact
  and there is no search error. H ∈ {1, 2, 4, 6, 8}; 3^8 = 6561.
- **Objective (primary): TaskObjective.** The expected discounted return
  under the model's termination predictions, plus γ^H · V̂(ẑ_H). The
  termination and value heads are trained once per encoder on *true*
  encoded observations and **shared by every dynamics model**, so
  dynamics-model comparisons are not confounded by different objectives.
  Labels come only from agent-visible data (observed rewards and
  terminations of expert episodes).
- Ties are broken by the first index (lexicographic). The tie rate is
  reported.
- Open-loop planning cannot value information gathering: it assumes
  future observations will not change future actions. Under partial
  observability this is a **structural** deficit independent of model
  quality. It is measured separately (§6), not "fixed" by rewarding
  exploration in the primary experiments.

## 6. Decision quality under partial observability

1. **State-informed regret** R*(s) = V*(s) − Q*(s, â): exact, per step,
   and cumulative along the agent's trajectory. This is an *upper-bound
   reference*: a partially observed agent cannot always achieve it.
2. **Observation-constrained reference agent** (to implement). It has a
   perfect egocentric mapper and perfect memory: it builds an occupancy map
   from its own observations and plans shortest paths optimistically
   (unknown = free), replanning every step. This estimates what is
   achievable from observations with a perfect model, memory, and
   objective.
   - Gap (state oracle → reference) = cost of partial observability.
   - Gap (reference → learned MPC) = cost of learned representation,
     dynamics, objective, and memory.
3. **Stratification of every step metric:**
   - goal visible in the current frame;
   - "information-sufficient" states, where the reference agent's action
     is Q*-optimal;
   - steps to goal relative to H.

   Regret in information-limited states is not attributed to the dynamics
   model.
4. **Caveat:** J_sim_latent uses the *true* future observations. Under
   partial observability that is clairvoyant (it implicitly knows the
   hidden state), so it is a perfect-dynamics *state-informed* reference.
   A belief-consistent perfect model would predict the distribution of
   future observations given the history.

## 7. Metrics

| Level | Metric | Notes |
|---|---|---|
| Prediction | per-horizon MSE and cosine on held-out windows, vs. a **copy baseline** | Comparable only within one frozen encoder (standardized features). |
| Prediction (decision-relevant) | objective-space error J_model − J_sim_latent (bias and spread); probe-decoded error on task-relevant cells (planned) | A linear probe trained on privileged labels, used for evaluation only. |
| Ranking | top-action agreement with Q*; first-action Kendall τ_b; sequence-level Spearman of J vs. G_sim | NaN when undefined, reported as a count. |
| Regret | per-step and cumulative state-informed regret; regret of the perfect-dynamics decision | "Wasted-step" units: regret / [γ^(d−1) (c + (1−γ)R)]. |
| Closed loop | success, excess steps over the shortest path, return | Per episode. |
| Exploitation | J_model(c*) − J_sim_latent(c*) at the chosen sequence, vs. the mean bias | Grows with candidate-set size if the planner exploits model errors. |

## 8. Failure decomposition at each decision

| Source | Diagnostic |
|---|---|
| Planner search | none: exhaustive search is exact |
| Dynamics | the decision under J_model ≠ under J_sim_latent (same objective, same encoder) |
| Objective (termination/value heads) | the decision under J_sim_latent is not Q*-optimal |
| Representation | probe accuracy; J_sim_latent decision quality across encoders |
| Partial observability / memory | stratification (§6.3); current-frame vs. history; reference agent gap |
| Planner exploitation | exploitation gap growing with H |

## 9. Comparable prediction error (pre-registered definition)

Two dynamics models trained against the **same frozen encoder** are
*iso-error at horizon h* if the 95% paired bootstrap confidence interval,
resampling test layouts, of the ratio of their mean per-horizon MSE lies
within [0.9, 1.1]. This is an equivalence criterion, not merely
"not significantly different". Horizons h ∈ {1, 4} are checked. Model
variants for this comparison are controlled: training seed, rollout-loss
length K ∈ {1, 4}, data condition, and capacity. They are chosen before
results are examined.

## 10. Statistics and reproducibility

- **Training seeds:** ≥ 5 per condition for headline claims (1 for smoke
  tests).
- **Evaluation:** paired. The same held-out episodes (seed and start pose)
  are used for every model and horizon. The independent unit is the
  episode/layout; per-step metrics are averaged per episode first.
- **Uncertainty:** mean ± SEM over episodes, and 95% bootstrap CIs over
  layouts for model comparisons. Correlations across models are reported
  with n and CIs.
- **Traceability:** every run stores its resolved config, git commit and
  dirty flag, package versions, and command. Datasets store their own
  config and metadata.

## 11. Experiments (in priority order)

1. Prediction error over rollout horizon (held-out layouts, vs. the copy baseline).
2. Prediction vs. decision quality across controlled model variants (§9).
3. Planning horizon H ∈ {1, 2, 4, 6, 8}.
4. Partial observability and memory: current frame vs. history (k = 4
   frames, same capacity); top-down as the fully observed control.
5. Training data: random vs. expert vs. mixed at equal transition budgets,
   on held-out layouts.
6. Failure decomposition (§8) across all of the above.
7. Objective sensitivity: task objective vs. latent goal distance
   (top-down only); accumulated vs. terminal-only; the §4 grid.

Stretch goals, only after 1–6: a manipulation extension, and image-space
vs. latent prediction (see research_log.md for the recommendation).

## 12. Core suite protocol (pre-registered 2026-11-28, before any multi-seed results)

### 12.1 Matrix

| Factor | Levels | Notes |
|---|---|---|
| Observation O | egocentric (primary), top-down (fully observed control) | separate datasets, same layouts and seeds |
| Dynamics input M | current frame (k = 1), history (k = 4 latents + 3 previous actions) | parameter counts matched within 1% (99.6k) |
| Rollout loss K | 1 (teacher forcing), 4 (multi-step through own predictions) | same windows for every M (`ContextWindowDataset`) |
| Training seed S | 0, 1, 2, 3, 4 | retrains encoder, heads, and dynamics; data fixed (`collection_seed` 0) |
| Planning horizon H | 1, 2, 4, 6, 8 | exhaustive, 3^H candidates |
| **Diagnostic** value V | learned V̂ / exact V* (decoded to the nearest pose latent, averaged over aliased poses) | privileged upper bound |
| **Diagnostic** dynamics D | learned / perfect (encoded true future observations) | privileged; clairvoyant when egocentric |
| References | state-informed oracle (Q*-greedy); observation-constrained mapping agent (egocentric) | the oracle has regret 0 and success 1 by construction |

Within a seed, the encoder and heads are shared by all four (M, K) models,
which keeps the representation and objective controlled. The perfect-dynamics
cells depend only on (O, S).

Totals per O: 5 bases, 20 dynamics models, and 20 × 2 learned-dynamics cells
plus 5 × 2 perfect-dynamics cells, each at 5 horizons.

**Fixed settings:**
- S9N2, random goal-connected starts;
- mixed data (50% expert transitions, expert prefix U{0..16}), budget 20k/4k/4k;
- R = 1, c = 0.01, γ = 0.99;
- conv-AE latent 64; dynamics MLP [256, 256] residual; heads [128, 128];
- early stopping on validation loss (encoder patience 5; dynamics and heads 15); runs that hit the epoch cap are flagged unconverged;
- 30 paired held-out-layout episodes (`episode_seed` 0), max 60 steps.

### 12.2 Metrics

- **Decision (primary):** success rate; mean per-step state-informed regret
  V*(s) − Q*(s, a); cumulative regret.
- **Prediction (primary):** per-horizon MSE on held-out windows (standardized
  features) vs. the copy baseline; cosine distance (secondary).
- **Mechanism:**
  - exploitation gap J_model(c*) − J_sim_latent(c*) vs. the mean score bias;
  - top-action agreement with Q*;
  - sequence-level Spearman of J_model vs. G_sim;
  - agreement of the model's decision with the perfect-dynamics decision.
- **Stratification:**
  - goal_seen (the goal has entered the egocentric view at some point this episode);
  - info_sufficient (the observation-constrained reference, shadowing the same views and actions, picks a Q*-optimal action).
- **Attribution (2 × 2, per seed):** value effect = mean over D of (exact − learned V);
  dynamics effect = mean over V of (perfect − learned D); interaction.
- **Representation:** linear-probe accuracy / R² on held-out layouts for
  direction, wall ahead, relative goal position (split by goal visibility),
  and V*.

### 12.3 Analysis plan

- **Unit of replication: the training seed** (n = 5). Each seed contributes
  its mean over the 30 paired episodes. Conditions are compared by
  **paired per-seed differences** (history − current at equal K; K4 − K1;
  across H), reported as mean ± SEM together with the five per-seed values.
  Episode-level SEM is reported only as within-seed precision.
- Correlations across models (20 per O) are reported with the caveat that
  models within a seed share the encoder and heads.

### 12.4 Hypotheses

| Hypothesis | Operationalized as | Prediction |
|---|---|---|
| H-a | exploitation gap(H = 8) − gap(H = 2), deployable cell, per seed | > 0 for both O |
| H-b | history − current, regret and exploitation gap at H ∈ {4, 8} | < 0 for egocentric; ≈ 0 for top-down |
| H-c | prediction-vs-decision relationship by observability | correlation of MSE with regret differs between O; regret higher when goal_seen = 0 |

Everything else is exploratory.

### 12.5 Known limitations

- One dataset per O, so data variance is not sampled.
- One difficulty level (S9N2).
- The heads are current-frame even for history dynamics, so memory can help
  only through the dynamics. History-conditioned heads are a separate
  ablation.
- Exact V* depends on nearest-latent decoding.
- The termination head is learned in every cell.
- Perfect dynamics are clairvoyant under partial observability.
