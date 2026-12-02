# Research Log

Chronological record of meaningful research and implementation decisions,
experiments (including failed ones), and changes in direction. This is not a
daily activity diary. Add new entries at the bottom of the timeline.

## Current Status
- Phase: egocentric A vs B replication complete (primary replicated). Multi-step value experiment and synthesis done. Awaiting review; final write-up phase.
- Completed:
  - core suite;
  - inspection system;
  - value-target audit;
  - value diagnostics;
  - local value ranking (negative);
  - value root cause;
  - added expert labels (step 1, criterion not met);
  - start-state labels (`docs/value_startlabels_results.md`, criterion met on fixed states);
  - representation stage 1 (`docs/value_representation_results.md`);
  - predicted-latent value training (`docs/value_predicted_results.md`);
  - larger closed-loop evaluation (`docs/closed_loop_eval_results.md`);
  - blocked-transition diagnostic (`docs/blocked_transition_diagnostic.md`);
  - blocked-transition dynamics intervention (`docs/dynamics_blocked_results.md`; V1 failure analysis and audit in `docs/v1_failure_analysis.md`);
  - rollout-error attribution (`docs/rollout_attribution_results.md`);
  - K = 8 vs K = 4 rollout-loss dynamics (`docs/dynamics_k8_results.md`; negative);
  - multi-step predicted-latent value heads D / D-true (`docs/value_multistep_results.md`; primary not met) and the cross-experiment synthesis (`docs/synthesis_table.md`).
  - egocentric replication of predicted-latent value training (`docs/value_predicted_ego_results.md`; primary replicated).
- Main results:
  - **value on real states:** label *coverage* (distinct states) is what helps. 4x start-state labels: 0.76 held-out greedy optimality (A' 0.57); at equal count +0.135 over expert-episode labels;
  - **representation:** the 64-d bottleneck discards value-relevant information (pre-bottleneck grid + dense labels: 0.97 held-out; capacity-matched 64-d head: 0.90, small head 0.80);
  - **closed loop does not improve:** the planner applies V_hat to *predicted* latents, and one step of dynamics error shifts V_hat by about one action gap (0.02). The sibling-ranking gain (0.75 on true latents) is gone on predicted latents (0.63). Input shift is now the binding constraint at H = 1.
  - **predicted-latent value training:** the head trained on dynamics-predicted successor latents beats the true-latent head on held-out predicted latents (+0.110 greedy, 5/5) and raises closed-loop success at H = 1 (0.187 -> 0.313, +0.127 [+0.020, +0.234]; suggestive). It loses some true-latent accuracy; a 50/50 mix keeps it.
  - **closed loop, 200 episodes x 5 seeds:** C - A success at H = 1 +0.133 [+0.064, +0.202] (5/5), confirmed on 170 unseen episodes (+0.127); B - A +0.121; C - B +0.012 (no difference). Failures are permanent cycles that start by step 1-2: forward into a wall, or left/right turning in place.
  - **blocked transitions:** the dynamics model mispredicts blocked forward moves (decoded correctly 0.66 vs 0.82 for valid moves), concentrated at the planner's bump decisions. Correct dynamics would remove 82-96% of first bumps at H >= 4, but only about half at H = 1, where the rest are value-ranking errors.
  - **blocked-move intervention:** V1 / V2 improve blocked decoding but not success; a perfect blocked-only correction gives +0.04 (6-10% of the perfect-dynamics gain); non-blocked dynamics errors dominate.
  - **rollout attribution:** teacher forcing (no accumulation) recovers 61% / 76% of the model-vs-perfect-dynamics decision gap at H = 4 / 8; no single transition class reaches 50%. Pose accuracy falls 0.83 -> 0.24 over 8 steps, against a flat 0.84 without accumulation. At H = 1, turn errors matter most (55% of the gap).
  - **K = 8 rollout loss (matched updates):** worse, not better. H = 8 success −0.040 [−0.101, +0.021], H = 4 −0.124, H = 1 −0.093; step-1 pose accuracy 0.83 -> 0.22. 4/5 K = 8 runs early-stopped at about 10% of the update budget on a validation plateau (hypothesis: optimization difficulty).
  - **multi-step predicted-latent value head D (frozen dynamics):** no gain over one-step B at H = 8 (+0.017 [−0.067, +0.101]) or H = 4; H = 1 much worse (−0.148). D beats the coverage control D-true at H = 8 (+0.211, 5/5); D-true is similar to A (descriptive). At identical prediction accuracy the value layer moves H = 8 success from 0.13 to 0.36 (top-down only); sibling ranking at depth 8 is near chance for every head (post hoc).
  - **egocentric replication (A-ego vs B-ego, same environment, frozen world models):** H = 1 success B − A +0.116 [+0.043, +0.189] (5/5), replicated (top-down: +0.121). H = 8 +0.105 (secondary). 36% of poses alias; no POMDP or memory claim.
- Next: none started; to be decided together after review (Hydra deployment plan prepared, nothing set up). Status overview: `docs/current_research_status.md`; literature: `docs/literature_integration_memo.md`.
- Not authorized: auxiliary-value-loss encoder retraining. Deferred: data scaling, the dynamics x value ablation, the iso-error experiment.

## Research Timeline

### 2026-11-28: Repository Initialization

**Objective:** Establish the engineering environment and working conventions
before any research implementation.

**Changes:**
- Created `CLAUDE.md`, plus `.claude/rules/` (research integrity, Python
  style, experiments) and `.claude/skills/` (research-planning,
  math-verification, experiment-design, research-code-review,
  research-implementation).
- Created `README.md`, `configs/README.md`, `tests/README.md`,
  `.gitignore`, an empty `requirements.txt`, and `.claude/settings.json`
  (safety deny-list only).
- Initialized git. No commits yet.

**Decisions:**
- The layout is lightweight and only loosely inspired by RayZer
  (hwjiang1510/RayZer): YAML configs with explicit overrides, separate
  train/inference entry points, and a plain requirements file.
- No source, data, model, training, or evaluation directories yet.
- No dependencies, config library, or experiment-tracking tool yet.
- The review skill is named `research-code-review` so it does not collide
  with Claude Code's built-in `code-review` skill.

**Rationale:** Structure and tooling should follow from the methodology.
Committing to them before reviewing the proposal risks unnecessary
abstraction and lock-in.

**Open questions:**
- Python version and framework (e.g. PyTorch / JAX). This depends on the
  proposal and on any existing codebases we build on.
- `requirements.txt` vs. `pyproject.toml` + `uv` (the sibling project
  `compositionality-in-robotics` uses the latter).
- Config mechanism (plain YAML + dataclasses vs. a config library).
- Compute environment (local vs. cluster/SLURM) and logging backend.

**Next steps:** Review the research proposal.

### 2026-11-28: Research Architecture: Initial Design

**Objective:** Turn the finalized proposal ("Do Better Predictions Lead to
Better Decisions?") into a codebase in which feature-prediction error,
action-ranking accuracy, and closed-loop performance can each be measured
independently, and their relationships tested. Foundational interfaces only;
no experiments.

**Changes:**
- Package `world_model/`. The layout follows the proposed structure, with
  four justified additions:
  - `envs/privileged.py`, separate from `envs/interface.py`. This makes the
    agent/evaluation boundary an *import* boundary that a test can enforce
    (`tests/unit/test_separation.py`).
  - `utils/config.py`. Every entry point needs strict YAML merging.
  - `pytest.ini`.
  - `tests/toy_env.py`, a 4-action gridworld implementing the simulator
    contract, so the oracle and harness logic can be checked against
    hand-computed values without MiniGrid.
- Implemented and tested (64 tests, all passing):
  - strict config resolution
  - image preprocessing
  - the provisional MLP dynamics and autoregressive `rollout`
  - `WorldModel` (frozen encoder stays in eval mode)
  - exhaustive action-sequence enumeration, `plan`, `first_action_values`,
    `MPCAgent`
  - a terminal latent-distance objective
  - per-horizon MSE and cosine prediction error
  - tie-aware Kendall tau-b and Spearman (validated against scipy), and
    top-action agreement
  - fixed-continuation and open-loop oracle estimators with common random
    numbers
  - simulator-latent observation rollouts
  - point regret and paired-SEM regret
  - the closed-loop harness with per-step metric hooks
  - trajectory `.npz` I/O, group-based splits, multi-step windows
  - collection through the agent interface
  - seeding, run metadata, checkpoints, and JSONL metrics
- Deliberately unimplemented, raising `NotImplementedError` with the reason:
  the DINOv2 encoder, the environment adapter, the training loop, and the
  four config-driven entry points.
- Dependencies: numpy, torch, PyYAML, and pytest (tests only). No MiniGrid,
  DINOv2/timm, or tracking service yet.

**Decisions:**

1. **Agent-facing vs. privileged components.** The agent and data collection
   go through `AgentEnv`, which exposes only observations, termination flags,
   and the action count; rewards are discarded. Oracles and the closed-loop
   harness use the `Simulator` protocol (snapshot/restore, reward, success,
   goal image). Stored trajectories contain no privileged information.

2. **Oracle/MPC objective alignment.** Four quantities are defined
   separately (see `world_model/evaluation/__init__.py`):
   - J_model(c): the planner's objective under the learned dynamics.
   - J_sim_latent(c): the same objective on phi(true future observations),
     i.e. perfect dynamics.
   - G_sim(c): the true open-loop return of c in the simulator, the
     *planning-aligned oracle*.
   - Q_H^pi(s,a): the proposal's *fixed-continuation oracle*.

   Sequence values reduce to first-action values by V(a) = max over c with
   c_0 = a of J(c). With exhaustive candidates this reduction reproduces
   MPC's choice exactly (tested).

   **When are the comparisons valid?** For a deterministic simulator,
   max over c with c_0 = a of G_sim(c) = Q*_H(s,a). This equals
   Q_H^pi(s,a) at every state if pi is optimal for the remaining H-1 steps
   under the same reward and terminal-value convention (verified on the toy
   grid). With a random or suboptimal pi, the two oracles can rank actions
   differently. Disagreement with Q_H^pi then partly reflects pi, not the
   model. The planning-aligned comparison additionally requires the same
   horizon, discounting, and terminal-value convention as the planner.

   **Decomposition.** a_hat(J_model) vs. a_hat(J_sim_latent) isolates
   dynamics error. a_hat(J_sim_latent) vs. a*(G_sim) isolates objective
   error. This matters for H1/H2. Without it, a planning failure caused by
   the latent-distance objective would be wrongly attributed to prediction
   error.

3. **Search method: exhaustive enumeration.** MiniGrid navigation uses 3 of
   its 7 actions, so 3^H stays small (6561 at H = 8). The argmax is exact,
   which removes optimizer error (CEM or random shooting missing the best
   sequence) as a confounder. `max_candidates` fails loudly when this stops
   being feasible. DINO-WM uses CEM (Zhou et al. 2025, App. A.5.1); this is
   a deliberate deviation.

4. **Ranking items are explicit.** First-action ranking and sequence ranking
   are separate pairings, and the metric functions do not mix them.
   Undefined correlations (constant values) return NaN and must be reported,
   not averaged as 0.

5. **Splits by group (env seed / layout), not by transition.** Caveat: in a
   fixed-layout environment, seeds differ only in start and goal.

6. **Provisional components, clearly labelled.**
   - `MLPDynamics` (vector features only, one-hot actions, residual
     configurable).
   - The `neg_terminal_sq_l2` objective, which is the negated DINO-WM Eq. 4
     cost, ||z_hat_T - z_g||^2.

   Neither is a final choice.

**Findings from the toy-gridworld tests.** These were verified by running
on a 3x3 grid with exact dynamics. They are properties of the conventions,
not of any learned model:
- **Terminal-only objectives are indifferent to delay.** With perfect
  dynamics, a terminal-only objective scores "reach the goal at step 1" and
  "bump a wall, then reach it at step 2" equally. Combined with first-index
  tie-breaking, MPC can then procrastinate or oscillate indefinitely. This
  happened both with the latent one-hot distance and with a true-distance
  terminal objective. Summing the objective over all steps avoided it.
- **Undiscounted sparse-reward regret cannot detect this.** An oscillating
  agent that never reached the goal had cumulative Q_H^pi regret of exactly
  0 with discount 1. Every wasted step still left the goal reachable within
  H. With discount 0.9 the regret was positive.
- **Sparse rewards with short horizons make oracle values degenerate.** If
  the goal is out of reach within H, every action has value 0, regret is 0,
  and rankings are undefined. A terminal value (e.g. negative shortest-path
  distance) resolves this.

**Rationale:** The architecture is organized around the three measurement
levels and the boundary between what the agent may see and what only
evaluation may see. Components that depend on undecided methodology expose
documented contracts and fail loudly instead of returning placeholder values.

**Open questions (need approval before implementation):**
1. **Environment:** which MiniGrid task or family; full top-down RGB
   (Markov, required by a single-frame predictor) vs. partial egocentric
   view (would need history); how the goal image is rendered, including
   agent orientation; and how difficulty is parameterized.
2. **Oracle conventions:**
   - the terminal value (e.g. negative BFS distance to the goal);
   - the discount or step penalty (needed for regret to detect delay);
   - the continuation policy pi (shortest-path makes Q_H^pi coincide with
     the planning-aligned oracle in deterministic environments; random
     would not);
   - episode-boundary handling, i.e. termination and time-limit truncation
     inside oracle rollouts;
   - whether the environment is deterministic. If it is, num_rollouts = 1
     suffices and the winner's-curse bias in regret disappears.
3. **Planner objective:** terminal-only vs. summed over steps, and the
   distance (squared L2 vs. cosine). The terminal-only DINO-WM cost shows the
   delay pathology above. Changing it changes the method, so this is your
   decision.
4. **Encoder:** the DINOv2 variant, CLS vs. patch tokens, input resolution
   (14-pixel patches vs. MiniGrid tiles), and the weight source. Patch
   tokens would require a different predictor than the MLP.
5. **Data:** the behavior policy (random walks cover mazes poorly) and the
   split unit.
6. **Training:** one-step teacher forcing vs. a multi-step loss, the
   optimizer, and the schedule.
7. **"Comparable feature-prediction error" (H1)** is only defined within one
   representation space. Which models will be compared? For example: one
   architecture across seeds and checkpoints, or deliberately varied
   architectures in the same feature space.
8. **Environment management:** tests currently run in the system conda
   `ros2_env`, which has unrelated packages (a stray `tests` package and ROS
   pytest plugins). Create a dedicated venv, or use uv to match
   compositionality-in-robotics?

**Next steps (implementation order):**
1. MiniGrid `Simulator` adapter, after decision 1, with tests for
   snapshot/restore fidelity, determinism, and that the observation is
   Markov.
2. Oracle conventions (decision 2): terminal value and continuation policy
   for MiniGrid; validate Q_H^pi = planning-aligned V on deterministic
   layouts.
3. Data collection script (decision 5); save datasets with metadata.
4. Encoder (decision 4) with feature caching.
5. Dynamics training (decision 6).
6. Prediction evaluation, then closed-loop evaluation with per-step ranking
   and regret under both oracles, plus the J_sim_latent decomposition.

### 2026-11-28: Clarified Direction and MiniGrid Pipeline

**Objective:** Adopt the clarified research question (decision quality
under prediction error, across planning horizons, under partial
observability). Implement milestones 2–5: MiniGrid adapter, egocentric
pipeline and data, CNN baseline and training, and a small end-to-end
experiment.

**Literature check (changes the framing):**
- The proposal's H1 ("comparable prediction error, different decisions")
  has already been shown:
  - Wang et al., arXiv 2609.32322, in a non-visual, fully observed
    gridworld with controlled noise models;
  - Lu et al., arXiv 2611.28919, in visual latent planning: prediction
    error fell in 18/18 configurations but selection improved in only 7.
- Older results that bear on the question: objective mismatch (Lambert et
  al. 2020), and horizon as a regularizer under model error (Jiang et al.
  2015).
- None of these studies varies the planning horizon in visual latent
  planning with exact search, or studies partial observability and memory.
- **Decision:** reposition H1 as a premise to replicate. The contribution
  is the horizon × partial-observability analysis and per-decision failure
  decomposition.
- Details and citations: `docs/research_specification.md` §2.
- Caveat on reading: the papers were read through abstract and HTML pages;
  for 2609.32322 and 2610.04539 only part of the text was read verbatim.

**Decisions (user-directed, with implementation details chosen here):**
1. **Benchmark:**
   - MiniGrid SimpleCrossing, S9N1 → S9N2 (primary) → S9N3 → S11N5.
   - Egocentric 7×7 RGB with occluded cells black; images only.
   - Actions left/right/forward; random start pose; top-down for debugging.
2. **Splits by layout content.** Verified distinct-layout counts in the
   first 3000 seeds: S9N1 42, S9N2 ~450, S9N3 ~900, S11N5 ~2200. A seed
   split would leak layouts (S9N1 saturates at 42 by 1000 seeds).
   `allocate_layout_seeds` groups seeds by a layout hash, and a test
   verifies that splits are disjoint by content.
3. **Shared task objective:** R = 1, c = 0.01, γ = 0.99 (reasoning in the
   spec, §4), used by the planner (`TaskObjective`) and every oracle.
   Termination at the goal is absorbing; truncation adds no terminal value;
   V* ignores the time limit.
4. **Rewards are now agent-visible** (`AgentStep.reward`, stored in
   trajectories). They are standard RL feedback, needed to learn the
   termination and value heads. Pose, layout, success flags, and oracle
   values remain privileged. This reverses the initial-design choice; the
   separation test was updated accordingly.
5. **Oracle equivalences** in deterministic MiniGrid (tested):
   - the planning-aligned G_sim reduces to Q* at the first action, for
     every H;
   - Q^π_H with the expert continuation and a V* terminal value equals Q*;
   - TaskObjective with exact components equals G_sim (H = 1, 4, 8).

   So the fixed-continuation oracle is a consistency check, not an
   independent metric. With a non-optimal π it would measure something
   different, so it is not reported as such.
6. **Objective heads are shared:** termination and value heads are trained
   once per encoder on *true* features and reused by every dynamics model.
   Value labels are Monte Carlo returns of terminated expert episodes
   (= V* for an optimal expert in deterministic MiniGrid).
7. **Encoder:** conv autoencoder, frozen, with features standardized by
   train statistics. A latent-only loss would admit collapse, so
   reconstruction is the training signal. DINOv2 is deferred until probes
   show what it captures at 56×56 (tile = 8 px vs. 14-px patches).
8. **Data:** random, expert, or mixed at **equal transition budgets**.
   - The expert is a shortest-path policy on the privileged pose graph, used
     for collection only.
   - Behavior policies are injected into the agent-side collection loop.
   - Poses are recovered for evaluation by deterministic replay; datasets
     store none.
9. **Planner:** exhaustive enumeration for H ∈ {1, 2, 4, 6, 8}.
10. **Environment:** project-local `.venv` (uv, Python 3.12). The ROS conda
    environment is untouched. Exact versions are in `requirements.lock.txt`.

**Corrections made during implementation (verified, recorded for honesty):**
- **I wrongly claimed** MiniGrid's partial RGB render leaks occluded
  objects. The source shows that `Grid.process_vis` empties occluded cells,
  so it does not leak; it marks visibility only by highlight shading. Our
  render paints unseen cells black instead. The test now checks this.
- **Egocentric autoencoder collapse (run `smoke_s9n2_ego_seed0`, invalid):**
  validation MSE was 0.0364 at every epoch, equal to predicting an all-black
  image (0.0366) and worse than the mean image (0.0233). The cause is that
  a sigmoid decoder on mostly-black frames collapses. The fix is a linear
  decoder predicting the residual from the mean training image. A guard
  now raises if validation FVU > 0.9, and a regression test covers sparse
  images. After the fix, egocentric FVU = 0.0011. The first top-down run
  (`smoke_s9n2_top_seed0`) used the old decoder and was stopped. Both invalid
  run directories are left in `outputs/`, not deleted; the corrected runs
  are named `*_v2`.

**Smoke experiment results**

Setup and caveats:
- Runs: `smoke_s9n2_{ego,top}_seed0_v2`, S9N2, mixed data at 20k/4k/4k
  transitions.
- **One training seed and one model per observation mode.** These are
  pipeline and feasibility observations, *not* findings.
- 20 held-out-layout episodes, paired across horizons, mean ± SEM over
  episodes.
- Code version: commit dda9d0a plus uncommitted changes; the run metadata
  records dirty = True.

Encoder and prediction:
- **Encoder:** validation FVU 0.0011 (egocentric), 0.0065 (top-down).
- **Prediction (model/copy MSE ratio, H = 1, 2, 4, 6, 8):**
  - top-down: 0.38, 0.58, **1.32**, 1.81, **3.69**. Compounding error
    exceeds the "nothing changes" baseline by H = 4.
  - egocentric: 0.22, 0.39, 0.51, 0.53, 0.66. Better than copy throughout,
    but absolute MSE ≈ 1 (one feature std) at H ≥ 6.
- The dynamics model's best epoch was the last, so it is undertrained.
- **Value head:** validation RMSE ≈ 0.05 (egocentric) and 0.065
  (top-down), versus ≈ 0.0165 for one wasted step. Terminal-value errors
  are about 3× the action gap.

Closed-loop success, learned model vs. perfect-dynamics control (same MPC,
heads, and episodes):

| H | ego learned | ego perfect dyn. | top learned | top perfect dyn. |
|---|---|---|---|---|
| 1 | 0.05 | 0.15 ± 0.08 | 0.00 | 0.05 ± 0.05 |
| 2 | 0.10 | 0.25 ± 0.10 | 0.00 | 0.10 ± 0.07 |
| 4 | 0.00 | 0.25 ± 0.10 | 0.00 | 0.10 ± 0.07 |
| 6 | 0.00 | 0.50 ± 0.11 | 0.00 | 0.20 ± 0.09 |
| 8 | 0.00 | 0.55 ± 0.11 | 0.00 | 0.35 ± 0.11 |

Observations to test with more seeds:
- **(a)** With perfect dynamics, longer horizons help. With the learned
  model they do not.
- **(b)** The exploitation gap J_model(c*) − J_sim_latent(c*) grows with
  H: top-down 0.03 → 0.63 (H = 2 → 8), egocentric −0.01 → 0.40. The mean
  bias over all candidates stays ≈ 0 (top-down). This is consistent with
  the planner selecting sequences whose scores the model overestimates, a
  selection effect that grows with |C| = 3^H.
- **(c)** Learned-model top-action agreement with Q* is 0.23–0.53, near
  chance for three actions. Perfect-dynamics agreement is 0.65–0.88 for
  H ≥ 2.
- **(d)** Even perfect dynamics succeed in only ≤ 55% of episodes. The
  shared value head is a second bottleneck that caps every model's
  decision quality and must be improved before dynamics comparisons are
  informative.
- **(e)** Perfect-dynamics success is higher egocentric than top-down. This
  is unexpected and single-seed. Note that the egocentric control is
  clairvoyant.

**Next milestone (6), in order:**
0. **Fix the objective bottleneck first.** Improve the value head (more
   expert coverage, convergence, capacity), and add an *oracle-value
   ablation*: V* of the nearest pose in latent space. Train dynamics to
   convergence. Without this, dynamics differences are masked.
1. **Observation-constrained reference agent:** a perfect egocentric mapper
   with optimistic shortest paths. Stratify all step metrics by goal
   visibility and by whether the information is sufficient.
2. **Linear probes** (evaluation only, privileged labels): agent direction,
   relative goal position, wall in front, V*. Run them for the AE features
   and, after validation, frozen DINOv2.
3. **History-based dynamics** (k = 4 frames + actions, matched capacity) and
   history-conditioned heads, for experiment 4.
4. **Multi-seed (≥ 5) runs** for experiments 1–3 with controlled variants
   (rollout-loss K ∈ {1, 4}, data conditions), and the pre-registered
   iso-error test (spec §9).

### 2026-11-28: Milestone 6, Implementation (value bottleneck, reference agent, probes, history)

**Objective:** Implement the user's adjustments before running the
multi-seed suite:
1. resolve the value-head bottleneck (factorial value × dynamics ablation);
2. add an observation-constrained reference and stratification;
3. validate the representation with probes;
4. compare history and current-frame models at matched capacity;
5. train dynamics to convergence and compare K ∈ {1, 4};
6. use ≥ 5 training seeds with paired evaluation.

**Implemented (each with tests; 96 passing):**
- **Factorial cells:** value ∈ {learned, exact V*} × dynamics ∈ {learned, perfect}.
  - Exact V* = V* of the nearest pose latent in the layout's observation table, averaged over poses with identical latents (aliasing).
  - Diagnostic only; the termination head stays learned.
  - A fully exact cell (perfect dynamics, exact V*, exact termination) is tested to recover Q*-optimal actions with zero regret at H = 1 and 3.
- **`OptimisticMappingAgent`:** observation-constrained reference.
  - Input: the symbolic egocentric view, the same information as the RGB image.
  - Own-frame map with exact odometry; optimistic shortest paths (unknown = free); frontier exploration until the goal is seen; no pose or compass.
  - Tests: its map matches the true layout under the frame transform; it solves 30/30 episodes.
- **Per-step stratification:** goal_visible, goal_seen, info_sufficient (from a shadow reference fed the same views and actions), and reference_regret. With top-down observations all labels are full-information.
- **Linear probes** (ridge, L2 chosen on val layouts, scored on test layouts) for direction, wall ahead, relative goal position (split by visibility), and V*, with labels from deterministic replay.
- **`HistoryMLPDynamics`** (k = 4 latents + 3 previous actions).
  - Capacity matched: 99,648 vs. 99,624 parameters (hidden width 190 vs. 256).
  - All dynamics models train and evaluate on identical `ContextWindowDataset` windows.
  - `MPCAgent` keeps the matching context.
- **Early stopping:** stop when validation loss fails to improve by 0.1% for `patience` epochs. Every summary records `converged`.
- **Prefixed expert collection** (U{0..16} random steps, then the expert). Value labels come only from the expert segment (`value_label_start`).
- **Base/model run layout** (encoder and heads shared within a seed), a resumable `scripts/run_core_suite.py`, `scripts/aggregate_core_suite.py` (uncertainty across seeds), and `slurm/core_suite.sh` (array over observation × seed; partition passed at submit time).

**Bugs found and fixed (verified):**
1. **Unsolvable episodes.** SimpleCrossing opens only the gaps on one
   generated path, so some rooms are sealed. 15.4% of uniform random S9N2
   starts could not reach the goal (500 seeds). 3/20 smoke evaluation
   episodes were unsolvable. On solvable episodes the smoke perfect-dynamics
   H = 8 success was 11/17 (egocentric) and 7/17 (top-down). Starts are now
   drawn from goal-connected cells, tested for S9N1–S11N5 × 200 seeds.
2. **Evaluation episodes depended on the training seed** (seed + 2). They
   now use `evaluation.episode_seed`, so episodes are identical across seeds
   and conditions.
3. **Collected data depended on the training seed.** It now uses
   `data.collection_seed`.
4. **`encode_trajectories` dropped `value_label_start`.** It now uses
   `dataclasses.replace`, so new fields cannot be dropped silently.

**Decisions:**
- **Compute:** the suite is CPU-bound (MiniGrid stepping, small MLPs), so a
  GPU gives little benefit. The Brown CS cluster is useful for parallel
  seeds: `slurm/core_suite.sh` runs one (observation, seed) per array task.
  Locally, the runner uses single-thread worker processes.
- **History-model heads stay current-frame,** keeping the objective
  controlled. Limitation recorded in spec §12.5.
- **Smoke runs:** logs and metadata are archived in
  `experiments/smoke_2026-11-28/` with validity notes. Checkpoints and data
  are not versioned.

**Validation results (seed 0, egocentric base; not findings):**

| Component | Result |
|---|---|
| Encoder | validation FVU 0.00007; hit the 40-epoch cap, so flagged **not converged**, although reconstruction is near-perfect |
| Termination head | converged (221 epochs); validation BCE ≈ 0 |
| Value head | converged (78 epochs); validation **RMSE 0.0506**, unchanged from the smoke run |

Value-head error vs. aliasing:
- **Aliasing floor.** On the same validation states, the lowest RMSE any
  function of the *current egocentric frame* can reach is **0.027**
  (466 distinct frames over 1121 states; identical frames occur at poses
  with different V*). The top-down floor is 0.
- The floor accounts for 0.0274² / 0.0506² ≈ 29% of the head's
  mean-squared error. The remaining ≈ 71% (RMSE ≈ 0.043) is reducible
  estimation/generalization error on held-out layouts.
- **Implication (to test, not yet established):** even a perfect
  current-frame value errs by ~1.7× the one-step action gap (0.0165).
  Short-horizon egocentric decisions are therefore limited by the
  observation itself, independent of dynamics quality.
- **Candidate next ablation:** history-conditioned value heads. They are
  excluded from the core suite to keep the objective controlled
  (spec §12.5).
- **Top-down base (seed 0):**
  - encoder FVU 0.00027 (hit the 40-epoch cap; not converged);
  - termination validation BCE ≈ 0 (hit the 300-epoch cap; flagged unconverged);
  - value RMSE **0.062** (converged).
- Top-down has *no* aliasing floor, yet its value error exceeds the
  egocentric one (0.051). All of it is estimation/generalization error.
  One possible explanation (untested): a top-down value function must
  generalize over entire unseen layouts. One seed; not a finding.

### 2026-11-28: Core suite, probe bug found during result review

- **Bug (now fixed).** `run_probe_evaluation` scored the binary `wall_ahead`
  probe with `argmax` over its single output column. That always returns
  0, so both L2 selection and the reported test accuracy collapsed to the
  label-0 rate, which equals the majority baseline (0.656).
  - **Found because** the probe matched the baseline exactly, although the
    cell ahead is always visible and the AE reconstructs with FVU ≈ 1e-4.
  - **Checks before the fix:**
    - replay labels match all 735 stored frames;
    - the `wall_ahead` label agrees 100% with the wall-grey pixel tile;
    - a correctly scored ridge probe on the same features reaches ≈ 96%.
  - **Fix.** `classification_accuracy` thresholds single-column scores.
    The regression test is `tests/unit/test_probes.py`.
  - **Rerun.** Probes were rerun for egocentric seeds 0–4 and top-down
    seed 0, overwriting the invalid `probes.json`. Top-down seeds 1–4 ran
    their probe stage after the fix.
  - **Scope.** Only the binary probe was affected. Direction (4-class) and
    the regression probes used the correct code paths.
- **Metric caveat (added).** The conditional R² (`|goal_visible=v`) uses
  the global train mean. Within the goal-visible subset the label spread is
  small, so negative values there partly reflect the reference, not only
  a bad probe. Subset RMSE and the subset label std are now reported next
  to it.
- **Aggregator bug (fixed).** The `*_seed*` glob also matched
  `suite_*_seed0.log`. It now keeps only directories.

### 2026-11-28: Visual and quantitative inspection system

**Purpose.** Check that the aggregate conclusions match what the planner
actually does in MiniGrid. For any logged evaluation episode, we can see
exactly why the planner chose each action and whether a prediction error
caused a worse outcome.

**Implementation:**
- `world_model/evaluation/inspection.py`: tracing, failure markers, rule-based selection, consistency checks.
- `inspection_run.py`: orchestration.
- `viewer.py`: self-contained HTML viewer.
- `figures.py`: SVG experiment plots.
- Scripts: `scripts/inspect_episodes.py`, `scripts/plot_core_suite.py`.
- No new dependencies. matplotlib and PIL are not installed, so frames are raw RGB drawn on a canvas and charts are hand-written SVG.

**Design decisions:**
- **Re-run, not re-log.** The suite logs per-step summaries only.
  Inspection re-runs the chosen episodes with the same model, agent class
  and `StepProbe` (single-threaded, as in the suite) and records the full
  candidate set: J_model, J_sim_latent and G_sim for all 3^H sequences.
  Each trace is validated against the experiment logs. A trace that fails
  validation is written but flagged, and the script exits non-zero.
- **Planning-time predictor.** `TracingMPCAgent` keeps the predictor it
  planned with. Rebuilding it after `act` would shift a history model's
  action context by one step. The slow test covers a history model.
- **Sequence values vs. first-action values.** These are stored and shown
  separately: J_model, J_sim_latent and G_sim per candidate sequence;
  V_model, V_sim_latent and Q* per first action, linked only by the max
  reduction, which a check verifies.
- **Latent predictions are never rendered as images.**
  - Frames along a sequence are actual simulator observations at the true
    future poses.
  - Predictions appear as numbers: feature MSE against the encoded actual
    observation, copy-baseline MSE, predicted termination, V̂(ẑ) vs. V̂(z)
    vs. V*.
  - The "believed path" on the map is a privileged nearest-latent
    retrieval and is labelled as a reading aid. It is ambiguous under
    egocentric aliasing and is drawn only over steps before the true
    episode end.
- **Separate panels.** The agent-side panel shows only quantities computed
  from the agent's inputs. Simulator state, oracle values, true
  counterfactual futures and the candidate scatter are in a separate,
  visually distinct "PRIVILEGED" panel.
- **Failure markers** (per episode):
  - P: first one-step error of the *executed* action above a threshold.
    Default: 2 × the model's own test-split one-step MSE, i.e. an outlier
    for this model. This is a heuristic and is recorded in the manifest.
    The first default, 1 × the copy-baseline MSE (≈ 1.70 egocentric), never
    fired: the largest one-step error in 9 traced episodes was 1.15.
  - O: first executed action that is not Q*-optimal.
  - E: first step where J_model(c*) − G_sim(c*) exceeds the state's action
    gap, i.e. an overestimate large enough to reorder first actions.
  - D: first suboptimal step that the planner on encoded true futures,
    with the same heads, would have got right.
  - Each suboptimal step is attributed to "dynamics" or "not_dynamics" by
    that same per-step counterfactual. The whole-episode counterfactual
    (perfect dynamics, same learned value, same seed) comes from the base
    diagnostics.
  - Caveat: the per-step counterfactual is one-step. It does not say what
    would have happened downstream.
- **Selection is rule-based, not hand-picked:**
  - categories: random successes, random failures, random any, the highest
    and the lowest mean exploitation gap;
  - seeded, with each category's population size recorded (e.g. "2 of 25
    failures").
- **Checks** (each recomputed from saved arrays or by replay, never read back from where it was written):
  - replay of the executed actions reproduces poses, frames and outcome;
  - per-step metrics match `H{h}_steps.jsonl` and the outcome matches `H{h}_episodes.json`;
  - c* = argmax J_model, and its first action was executed;
  - the objective on the saved predicted latents reproduces J_model(c*);
  - the first-action reductions hold (V_model, Q*);
  - the exploitation gap and regret recomputed from saved scores equal the experiment log;
  - G_sim of every tracked sequence follows from its saved rewards and terminal V*;
  - the true latent after the executed action equals the agent's next encoding.
  - The slow test also edits a logged value and checks that two checks
    fail, the log comparison and the recomputed gap.
- **Experiment figures:**
  - prediction error vs. k, with the copy baseline;
  - exploitation gap, success, ranking agreement and regret vs. H;
  - history − current, paired by seed.
  - Each point is the mean over training seeds, with a 95% Student-t
    interval over seeds (t = 2.78 at n = 5). Each chart has a table view.
  - The aggregator now averages the copy baseline over seeds (it depends on
    the encoder) and stores the prediction horizons.

**Validation:** egocentric seed 0, `current_K4`, H = 8, 9 rule-selected
episodes. All consistency checks passed for every episode, so the re-run
reproduces the logged metrics.
- **Pattern from the traces (a reading of the traces; not a finding):** the
  60-step failures alternate optimal and suboptimal steps, i.e.
  oscillation. In env seed 436 the agent turns to face the goal directly
  ahead, then turns away instead of stepping forward. It repeats this for
  60 steps. Perfect dynamics with the same value head solves the episode
  in 2 steps, and 30/30 suboptimal steps are attributed to dynamics.

**Tests.** `tests/unit/test_inspection.py` covers selection, markers, the
viewer payload against the trace, scatter subsampling, the t-interval, and
SVG/table output. The slow pipeline test adds tracing for both model types
and the tampering check. Full suite: 109 passed.

### 2026-11-28: Core suite results (5 training seeds)

Run directories: `outputs/core/{egocentric,topdown}_seed{0..4}/`.
Aggregates: `outputs/core/results.{json,md}` and `outputs/core/figures/index.html`.
All stages completed; none failed.

**Statistics used here:**
- Uncertainty is across 5 training seeds (paired evaluation episodes).
- The hypothesis tests below are one-sample t-tests on per-seed paired
  differences, n = 5, **uncorrected** for the 16 H-b comparisons.

**Validation (not findings):**
- **Base models:**
  - Egocentric heads converged in 5/5 seeds.
  - Top-down termination heads hit the 300-epoch cap in 3/5 seeds; their
    validation BCE is ≈ 0.
  - All encoders hit the 40-epoch cap, with FVU ≤ 3e-4.
  - Value RMSE: egocentric 0.0505, top-down 0.0577.
  - All 40 dynamics models met the early-stopping criterion.
- **Fully privileged cell (perfect dynamics + exact V\*) is not an oracle.**
  The termination head stays learned in every cell, by design.
  - Top-down success is 1.00 at H = 1 and 0.973 for H ≥ 2.
  - The failures are layouts 4476 and 3572, in seeds 2 and 3. At steps-to-goal 4,
    the agent turns away and never recovers (positive per-step regret).
  - The 0.000 in the regret table is rounding (≈ 6e-4).
  - The smoke-stage statement "fully exact cell has zero regret" holds only for seed 0.
- **Random-policy reference (new, privileged, evaluation only).** A uniform
  random policy on the same 30 episodes: per-step regret **0.0177**,
  success **0.152** (20 repetitions).
- **Observation-constrained reference agent (egocentric):**
  - success 1.00, regret 0.0018;
  - regret 0.0084 on steps where the goal has not yet been seen.
- **Probes** (after the binary-accuracy fix; held-out layouts):
  - `wall_ahead`: egocentric 0.992 / top-down 0.715 (majority baseline 0.656);
  - direction: 0.42 / 0.47 (baseline 0.31);
  - V\* R²: 0.32 / 0.73;
  - goal-relative position is weak everywhere: subset RMSE is close to the label std.
- **Inspection:** 8 seed-0 models at H = 8, 64 rule-selected episodes.
  Every consistency check passed.
  - **Tolerance change.** `objective_recomputed` initially failed in 5
    top-down episodes. The cause was float32 batch-size differences, worst
    relative difference 2.4e-5 at |J| ≈ 2. I changed the tolerance from
    absolute 1e-5 to relative 1e-4 *after* seeing this failure. The executed
    decision is checked exactly by a separate check, which passed.

**Findings (5 seeds; Python-side statistics as above):**

1. **The deployable agents perform close to a random policy.** This frames everything below.
   - Best deployable success is ≈ 0.25 (e.g. egocentric `history_K4` at
     H = 2: 0.26; top-down `history_K4` at H = 4–6: 0.25–0.27), against 0.15
     for random.
   - K = 1 models reach success 0 at H = 6–8, **below** random. Inspection
     shows oscillation (e.g. turning to face the goal, then away).
   - Per-step regret of every deployable cell is 0.014–0.018, against 0.0177 for random.
   - Even with perfect dynamics, the learned value gives random-level
     success at H = 1 in top-down (0.153). In egocentric it gives 0.31.
     Value RMSE (0.05–0.06) is several times the typical action gap
     (0.02–0.04). One-step decisions are therefore dominated by value error.
2. **H-a supported (exploitation gap grows with horizon).**
   - gap(H = 8) − gap(H = 2) > 0 in 5/5 seeds for all 8 (observation × condition) combinations.
   - Training on 4-step rollouts (K = 4) shrinks the gap about 3–20×. Top-down
     `current_K1` reaches 3.9, because diverged latents (|z| up to 18) push
     the value head to J ≈ 2, above the maximum possible return of 1.
3. **H-b not supported as stated.**
   - **Egocentric:** history is *not* better. At matched capacity, its
     exploitation gap is larger (+0.07 at H = 4 for K = 1 and K = 4, 5/5
     seeds). For K = 4 at H = 8, regret is higher (+0.003, 5/5 seeds) and
     success lower (−0.16 ± 0.05).
   - **Top-down:** with K = 1, history helps substantially. Gap −0.10 at
     H = 4 (5/5 seeds); 8-step prediction MSE 0.43–1.17 vs. 1.28–31.6.
     Success +0.23 at H = 4.
   - Pre-registered prediction: history helps egocentric and does nothing
     top-down. The data show roughly the reverse.
   - **Hypothesis (untested):** the top-down effect is rollout stabilization
     of 1-step-trained models, not information. It mostly disappears with
     K = 4.
   - **Hypothesis (untested):** in egocentric, the extra history input
     makes the multi-step error worse, and the planner exploits it.
4. **H-c, mixed or not supported:**
   - **Prediction error vs. regret by observability.** Across the 20 models,
     the Spearman correlation of the last-horizon (k = 8) prediction MSE with
     regret at H = 8 is similar in the two settings (egocentric 0.89,
     top-down 0.91). One-step MSE correlates with regret *negatively*
     (−0.63 egocentric, −0.28 top-down). Read with caution: models within a
     seed share their encoder and heads, and the K = 1/K = 4 split drives
     much of the correlation.
   - **Regret higher when goal_seen = 0: not supported for the deployable
     agents.** The sign varies across conditions and horizons, e.g.
     `current_K1` H = 8 −0.0031, `current_K4` H = 4 +0.0055. The information
     limitation is visible for the reference agent (0.0084 vs. 0.0018
     overall), but deployable errors are random-level and swamp it.
5. **Attribution (success, H = 8, 2×2 cells).** The dynamics effect (0.44–0.69)
   exceeds the value effect (0.27–0.38) in every condition and observation
   setting. At short horizons the order is reversed: in top-down at H = 1,
   the exact value lifts success from about 0.15 to 0.96.

**Interpretation limits:**
- Agents near random leave little room to measure how prediction error
  propagates into decisions. Fixing the value precision relative to the
  action gap is the precondition for the next round.
- n = 5 with uncorrected tests: effects with mixed signs across seeds are not claims.

### 2026-11-28: Value-target audit and value diagnostics

**Audit (before any implementation):**
- The value head's target is already the discounted Monte Carlo return of
  the expert continuation. Simulator replay shows it equals V\* on all
  5,525 training and 1,121 validation states (max |Δ| = 0).
- All goal-directed episodes terminated; random walks truncated at 64 steps
  are excluded.
- The planned MC-vs-n-step target comparison was therefore dropped.
  - Other MC targets would label prefix or random states with returns of
    other policies, which fall short of V\* by 0.10 / 0.29 on average.
  - n-step bootstrapping on expert segments can only add the head's own error.

**Value diagnostics** (spec `docs/value_diagnostics_spec.md`, results
`docs/value_diagnostics_results.md`, code
`world_model/evaluation/value_diagnostics{,_analysis}.py`):
- The deployable agent was re-run for 5 seeds × H ∈ {1, 4, 8}. All 15 runs
  reproduce the logged metrics. Encoder consistency and score-recompute
  checks pass. An independent cross-check (H = 1 sequence ranking =
  successor ranking) agrees exactly.
- **Results (5 seeds):**
  - **Value error by distribution:**
    - MAE: expert validation 0.044, planner-visited (unique) 0.057–0.060, predicted ẑ_H up to 0.080 at H = 8.
    - Calibration slope 0.71 (A) and 0.50 (B), i.e. a compressed head.
    - About half of the B − A gap is distance-to-goal composition.
  - **Local ranking is weak.** Successor ranking at |Δd| = 1 is 0.66 on the
    head's own validation states and 0.57–0.61 on visited states.
  - **Order-free counterfactuals** (fraction of optimal first actions):
    - H = 1: fixing the value 0.96 vs. fixing the input 0.38.
    - H = 4 / 8: 0.65 / 0.61 vs. 0.69 / 0.65; both together 0.97 / 0.86.
  - **The sequential attribution over-credits whichever term comes first;**
    the results document says so.
  - **Coverage:** visited states fall outside the feature-space support at
    about the validation rate (5–8%).
- **Implementation decisions:**
  - per-candidate detail on a 128-candidate subset (512 was planned; storage);
  - successor ranking reported per unique state, because per-visit figures over-weight the oscillation states;
  - integration tests use `cdist` in exact mode (the matrix-multiplication
    shortcut leaves ~1e-3 error between identical rows).
    `ExactValueFromLatent` was checked and is unaffected: identical rows get
    identical rounded distances.
- **Interpretation and recommendation** are in the results document. No
  value heads were trained and no data were collected.

### 2026-11-29: Local value ranking experiment (negative for planning)

Spec `docs/value_ranking_spec.md` (written before implementation), results
`docs/value_ranking_experiment_results.md`, code
`world_model/training/value_ranking.py`, `world_model/evaluation/value_ranking_eval.py`.

- **Design:**
  - only the value head is retrained; encoder, termination head, dynamics and planner are fixed;
  - A′ = the existing MSE objective (λ = 0, primary baseline); B = MSE + λ · RankNet
    (Burges et al., ICML 2005) on consecutive expert pairs, σ = 0.01;
  - same initialization and batch order for every λ; λ = 0 reproduces the baseline arithmetic exactly (unit test);
  - the original core-suite head is a descriptive reference only.
- **λ selection (validation only, rule fixed in advance):** max validation
  pair accuracy with validation MSE ≤ 1.10 × A′ → **λ = 0.003**, then frozen.
  No test, visited-state or planning metric was used for any decision.
- **Evaluation:**
  - sibling (left/right/forward successor) ranking is primary; consecutive pairs secondary;
  - fixed-state evaluation on identical states and candidates for both heads
    (expert val, expert test, unique states visited by the original agent at H = 1/4/8);
    the original head reproduces 100% of the logged actions there;
  - closed loop on the same 30 episodes;
  - B − A′ paired within seed, mean [95% t-CI] over 5 seeds.
- **Results:**
  - consecutive-pair ranking: val +0.045, test +0.020 [−0.002, +0.042];
  - sibling |Δd| = 1 on expert test: +0.033 [+0.004, +0.063], 5/5 seeds (transfer to siblings: yes, on expert states);
  - sibling |Δd| = 1 on visited states: +0.019 / +0.001 / −0.020 at H = 1/4/8, all CIs include 0 (transfer to visited states: no);
  - first-action optimality, regret, top-1, exploitation gap at fixed states: unchanged;
  - closed-loop success 0.147 → 0.173 at H = 1 (CI includes 0), lower at H = 4/8; oscillation unchanged;
  - RMSE and calibration slope (~0.73) unchanged.
  - **The pre-registered success criterion is not met.**
- **Reproducibility:** an identical re-run of the whole evaluation
  (`outputs/value_ranking_rerun/`, 15 jobs) matches the first run bitwise:
  80 files, 163.9M values, max |diff| 0.0 (`scripts/compare_reruns.py`, atol 1e-9).
  This shows determinism, not replication.
- **Implementation notes:**
  - closed loop with a substituted value head via `run_value_diagnostics --value-checkpoint`;
    the comparison against the original logs is marked not applicable there;
  - the RankNet gradient test uses Adam: with σ = 0.01, plain SGD at the test's step size collapses the ReLU units.
- **Interpretation (hypothesis):** the ranking pairs are expert segments near
  the goal, while visited states lie farther out, where the head is most
  compressed. Next options need approval: branching data collection
  (observe all three successors at planner-visited states) or data scaling.

### 2026-11-29: Value bottleneck root cause

Spec `docs/value_rootcause_spec.md` (written before any run), results `docs/value_rootcause_results.md`,
code `world_model/evaluation/value_rootcause.py` (in `evaluation`: privileged labels and inputs).

- **Fact found during design:** the 746 training trajectories cover only 244 distinct layouts
  (219 labelled); val and test have 54 each; the splits are layout-disjoint.
- **Design:** the core-suite value head (same architecture, optimizer, MSE to exact V\*) on
  inputs {AE features, full symbolic state, steps-to-goal (sanity)} × labels {expert states,
  same count uniform per layout, every pose}; 7 cells × 5 seeds.
  - Primary metric: one-step greedy optimality with true successors, reward and termination (H = 1, perfect dynamics).
  - The threshold (0.90) and the decision table were fixed in the spec before the runs.
- **Validation:** the sanity cell reaches 1.000 in every seed; EXP targets equal the dataset's
  MC labels; all 35 heads converged; 11 new tests.
- **Results (held-out layouts):**
  - AE × EXP 0.566; constant value 0.476;
  - SYM × EXP 0.755; AE × DENSE 0.801; SYM × DENSE 0.943 (the only cell above 0.90);
  - AE × DENSE in-sample 0.952 vs held-out 0.801 (SYM: 0.981 vs 0.943);
  - uniform redistribution at equal count does not help AE decisions, but raises the calibration slope (0.45 → 0.64).
  - The same ordering holds on the states the original agent visited.
- **Reading:** the pre-registered rule gives "label quantity / within-layout coverage". The factorial
  also shows a representation limit on cross-layout generalization; both are needed.
- **Implementation decisions:**
  - the across-seed summary helper moved to `world_model/evaluation/figures.py`
    (`across_seeds`); the ranking report reproduces its results exactly after the move;
  - the decision threshold is read from the config, not duplicated in the report script.
- **Reporting change:** first-action-optimality numbers should carry the constant-value baseline
  (0.48 on test poses, 0.37–0.40 on visited states). Earlier deployed-agent figures (0.31–0.36) are below it.

### 2026-11-29: Deployable dense value labels (step 1; criterion not met)

Spec `docs/value_labels_spec.md` (before any run), results `docs/value_labels_results.md`;
data `data/core_s9n2_topdown_value_labels_v1/`, outputs `outputs/value_labels/`.

- **Design:** more goal-directed episodes of the core-suite kind on the same 219/49 labelled
  layouts (fresh seeds from [5000, 20000), round-robin over layouts).
  - Nested budgets: +0 / +1x / +2x / +4x added labels; value head only.
  - Fixed-state metrics as in the root cause; closed loop for +4x against A'.
- **Validation:**
  - +0 equals A' bit for bit;
  - added labels equal V* by replay; layouts are base layouts of the same split, never test;
  - all heads converged; all closed-loop checks passed.
- **Results:**
  - +4x: test-pose greedy optimality +0.058 [+0.015, +0.100] (5/5), visited H = 1 +0.026 (CI includes 0);
  - closed loop unchanged at every H;
  - RMSE 0.080 -> 0.059, calibration slope 0.47 -> 0.71.
  - **Criterion not met.** Recovery: 24% of the privileged dense-label gain.
- **Mechanism (measured):** 27.6k expert labels cover 29.6% of poses (dense: 100% with 30k),
  because expert continuations share shortest paths. Coverage, not count, drives decisions.
- **Decisions:**
  - disk limits the budget to +4x (11 GB free; 16 kB per frame);
  - the recovery fraction is reported as a ratio of seed means, because the per-seed privileged
    gain was 0 in one seed for visited states (division by zero in the first report run);
  - closed loop only at +4x, as pre-registered.
- **Next (needs approval):** start-state-only MC labels (linear coverage) plus a representation
  that transfers across layouts. Bellman backups through the learned dynamics are not recommended:
  they would mix dynamics error into the value.

### 2026-11-29: Start-state labels and representation stage 1

Specs `docs/value_startlabels_spec.md`, `docs/value_representation_spec.md` (capacity-control addendum
added before the run, at the user's request). Results `docs/value_startlabels_results.md`,
`docs/value_representation_results.md`.

- **(a) Start-state labels:** one MC label per distinct (layout, position, orientation) of the
  training layouts; observation stored as the agent's input; audit file kept separate.
  - Every label = V*; every stored frame re-renders identically; s0 = A' bit for bit.
  - Results: 4x labels give 76.8% pose coverage (expert episodes: 29.6%); held-out greedy
    optimality 0.571 -> 0.763 (+0.193, 5/5); visited H = 1 +0.139 (5/5). At equal count,
    start states beat expert episodes by +0.135 [+0.094, +0.176].
  - **Closed loop unchanged.** Diagnostic (evaluation only): sibling ranking on true successor
    latents 0.754, on predicted latents 0.626 (A' 0.604); |V_hat(pred) - V_hat(true)| about 0.020.
- **(c) Stage 1:** value head on the encoder's pre-bottleneck conv grid (5,184-d), plus a
  capacity-matched 64-d control ([792, 792], 680,329 vs 680,321 parameters).
  - Grid x DENSE 0.972 held-out (SYM 0.943); wide 64-d 0.901; core-suite head size 0.801.
  - Spatial information at equal capacity: +0.071 [+0.042, +0.099].
  - Grid x EXP only 0.650.
  - Warnings: 1-2 grid runs hit the epoch cap; the grid head gives impossible values (|V_hat| up to 29) on a small share of poses.
- **Correction:** the root-cause interpretation "conv-AE features do not transfer across layouts"
  was largely head capacity. The root-cause document is left unchanged (results preserved); this
  entry and the representation results record the correction.
- **Implementation:**
  - `MiniGridSim.place_agent` (privileged, collection only);
  - shared scoring in `scripts/eval_value_labels.score_heads`; the refactor reproduces the saved step-1 results exactly;
  - `run_value_rootcause --section` with per-cell hidden sizes;
  - the input-shift diagnostic `scripts/diagnose_value_input_shift.py`.
- **Recommendation (needs approval):** DINOv2 is not the best next experiment. The value on real
  states is no longer what limits decisions; the input shift is. The next experiment should make
  the value robust to predicted latents (train it on dynamics-predicted latents with labels of the
  true successor), or reduce one-step dynamics error relative to the value's sensitivity.

### 2026-11-29: Value head trained on dynamics-predicted successor latents

Spec `docs/value_predicted_spec.md` (before any result), results `docs/value_predicted_results.md`,
code `world_model/evaluation/value_predicted.py`, `scripts/run_value_predicted.py`, outputs `outputs/value_predicted/`.

- **Design:**
  - frozen encoder, dynamics, termination and planner;
  - (parent, action) examples from the 22,100 distinct start states x 3 actions (terminal
    transitions excluded, blocked forward kept), target V*(s');
  - A: true successor latent; B: one-step predicted latent; C: fixed 50/50 mix;
  - identical examples, order, initialization and settings; 24,961-parameter head.
- **Validation:**
  - targets re-checked against executed expert returns (|d| <= 3e-16);
  - the predicted latent equals the planner's first rollout step;
  - bit-identical retraining;
  - all closed-loop checks passed;
  - 147 tests.
- **Compute:** profiled. Apple MPS was 11x slower for the head and no faster for planning; no
  CUDA. CPU single-threaded was kept for determinism and comparability.
- **Results (5 seeds):**
  - held-out predicted latents: B - A greedy +0.110 [+0.060, +0.160], sibling +0.089 (both 5/5); input sensitivity 0.020 -> 0.013;
  - visited states: positive in 4/5 seeds, CIs include 0;
  - true latents: B - A -0.021 held-out (non-inferiority not established), -0.076 in-sample; C - A +0.013;
  - closed loop H = 1: success 0.187 -> 0.313 (+0.127 [+0.020, +0.234]), return +0.194; H = 4 / 8 the same direction, CIs include 0;
  - per-visit executed-action optimality unchanged;
  - all failures are oscillating timeouts (0.81 -> 0.69 of episodes at H = 1).
- **Reading:**
  - the pre-registered primary criterion is met;
  - the closed-loop gain is suggestive, not conclusive (30 episodes per seed, many outcomes);
  - the gain transfers to held-out layouts, with some fitting to the training distribution;
  - B trades true-latent accuracy for predicted-latent accuracy, and C avoids the trade.
- **Not done (out of scope by agreement):** DINOv2, encoder retraining, dynamics changes, new losses.

### 2026-11-29: Larger closed-loop evaluation (200 episodes per seed); oscillation analysis

Spec `docs/closed_loop_eval_spec.md` (before any new episode), results `docs/closed_loop_eval_results.md`,
code `world_model/evaluation/closed_loop_eval.py`, `scripts/run_closed_loop_eval.py`,
`scripts/report_closed_loop_eval.py`, outputs `outputs/closed_loop_eval/`.

- **Housekeeping:** pushed 5144b39 and 535439d after the audit (147 tests; no artifacts; core-suite outputs unchanged). Remote: 535439de8c199673c32f8e4bfa9a261b6b35f85a.
- **Design:**
  - existing A / B / C heads, nothing retrained;
  - 200 held-out episodes per seed (identical starts across heads), H = 1 / 4 / 8; 63 layouts;
  - episodes 31-200 form the confirmation set;
  - seed-level t-intervals, plus layout-cluster and hierarchical bootstraps;
  - oscillation defined operationally before analysis (persistent periodic tail with at least two periods).
- **Validation:**
  - the lean evaluator reproduces the earlier closed-loop runs exactly (11,025 steps);
  - reruns are bit-identical; reward, termination and timeout checks pass for every episode.
- **Results:**
  - **confirmed:** C - A success at H = 1 +0.133 [+0.064, +0.202] (5/5); confirmation set +0.127 [+0.069, +0.185];
  - B - A +0.121 (5/5); C - B +0.012 [-0.093, +0.117];
  - H = 4 / 8 the same direction (C - A +0.126 / +0.220, 4/5 seeds each).
- **Oscillation:**
  - every revisit starts a permanent cycle (verified), so failure = cycle;
  - cycles start at the median step 1-2; they are forward-into-a-wall (period 1) or left/right turning (period 2), more than 95% of cycles;
  - the heads mainly reduce the turning cycles.
  - Matched episodes: at the first divergence, the winning head's action is Q*-optimal in about 91-95% of cases and the losing head's in 10-14%.
- **Reading:**
  - predicted-latent value training gives a reproducible closed-loop benefit at H = 1;
  - mixing true latents (C) adds nothing in closed loop;
  - the gain acts at early turning decisions; about two thirds of episodes still fail.
  - Wall-bumping traps are barely reduced. *Hypothesis:* the dynamics fail to predict blocked
    moves. Not tested.

### 2026-11-29: Blocked-transition diagnostic (no fix)

Spec `docs/blocked_transition_spec.md` (before any result), results `docs/blocked_transition_diagnostic.md`,
code `world_model/evaluation/blocked_transition.py`, `scripts/run_blocked_transition.py`,
`scripts/report_blocked_transition.py`, outputs `outputs/blocked_transition_diagnostic/`.

- **Housekeeping:** pushed 1a59ad5 and 6ff9228 (remote 6ff9228ce4f40666bf9a47d29f6515518d864925).
- **Stage 1 (held-out layouts, 5 seeds):**
  - blocked forward leaves the frame unchanged (simulator-verified, 2,241 moves per seed);
  - the model predicts a displacement of 1.10 (21% of a real step), decoded correct 0.656 vs 0.823 clear forward and 0.856 turns;
  - spurious position change 19%, orientation change 29%;
  - termination is correct; no average value inflation;
  - raw latent error does not separate blocked from clear moves; the semantic readout does.
- **Stage 2 (closed-loop bump decisions):**
  - bump states have a larger spurious displacement (2.1-2.7 vs 1.3-1.4 at blocked states where the planner turned), decode as stationary less often (0.40-0.55 vs 0.72), and forward's value rises (+0.018 to +0.035);
  - with true successor latents, forward would still be chosen at the first bump in 36-51% of episodes at H = 1, 14-18% at H = 4 and 4-9% at H = 8.
  - Reading: mixed at H = 1 (about half value ranking); dynamics at H >= 4.
- **Validation:**
  - every logged planner decision is reproduced (20,953 / 20,953);
  - the score tolerance was raised from 1e-4 to 1e-3 after H = 8 seeds 2 and 4 showed 1.2e-4 / 3.6e-4 float32 differences; the decision check is exact; all seeds were rerun.
- **Probes:** the linear probes are unreliable (the wall-ahead probe is at 0.21 on true blocked successors) and are not used for conclusions.
- **Next (needs approval):** a targeted blocked-transition dynamics intervention against the
  existing model (encoder, value heads, planner and starts fixed); primary closed-loop outcomes at
  H = 4 / 8; Stage 1/2 metrics as mechanism checks.

### 2026-11-30: Targeted dynamics intervention for blocked forward moves (negative)

Spec `docs/dynamics_blocked_spec.md` (before any result), results `docs/dynamics_blocked_results.md`,
V1 failure analysis and audit `docs/v1_failure_analysis.md`. Code: `world_model/training/train_dynamics.py`
(blocked weighting options, default unchanged), `world_model/training/loop.py` (optional `val_loss_fn`),
`scripts/{train,eval,report}_dynamics_blocked.py`, `BlockedOracleMPCAgent` in `closed_loop_eval.py`,
`scripts/run_closed_loop_eval.py --dynamics-checkpoint/--agent`, `scripts/analyze_v1_failure.py`.
Outputs `outputs/dynamics_blocked/`.

- **Facts before design:**
  - blocked forwards are already 10% of training transitions (29% of K = 4 windows);
  - for a blocked step, the target z_{t+1} = z_t is exact, so a "self-transition objective" is a reweighting of an existing target;
  - blocked steps are detectable from agent-visible data (identical next frame).
- **Conditions:**
  - V1: oversample blocked windows ×4;
  - V2: weight blocked steps ×4 in the loss;
  - same data, architecture, budget and seed; selected on the unweighted validation loss.
  - The baseline retrain is bit-identical to the core-suite checkpoint (5/5).
  - **Primary head A**, preselected; C secondary.
  - **References (privileged):** R-blocked (blocked steps exact, everything else the model) and R-all (perfect dynamics).
- **Results (5 seeds × 200 matched episodes):**
  - mechanism met: blocked decoding +0.065 / +0.071; clear-forward and turn decoding −0.04 to −0.06;
  - **primary not met:** head A success, V1 +0.014 / +0.009 and V2 −0.028 / +0.019 at H = 4 / 8, all CIs including 0;
  - R-blocked +0.045 / +0.040 (5/5), R-all +0.433 / +0.727 (5/5); blocked share 0.10 / 0.06; gap positive in 5/5;
  - R-blocked converts wall-bump loops into turning loops (H = 4: bumps 0.38 → 0.15, turning 0.40 → 0.57);
  - head C with new dynamics: −0.07 at H = 1 (0/5).
- **V1 failure analysis** (completed V1 / A outputs only): a combination of a weak fix, damage to other classes, remaining bumps with correct predictions (value ranking), and outcome churn (failures reshuffled between types).
- **Audit:**
  - no deviation affects the primary comparison;
  - most variant trainings hit the 300-epoch cap;
  - a seed-0 command-line override had no effect (all conditions trained, harmless);
  - the per-seed launcher was a scratchpad shell script; commands are in the README;
  - the bootstrap cluster labels were made process-stable (CRC32) before any result was reported.
- **Preserved record:** the earlier score-reproduction tolerance change (1e-4 → 1e-3 after the failed check on seeds 2 and 4 at H = 8; all 20,953 decisions reproduced exactly) is unchanged in the blocked-transition entry and results.
- **Reading:**
  - blocked moves are a real dynamics error but not what limits planning;
  - non-blocked dynamics errors (valid forward moves, turns or rollout drift) carry the perfect-dynamics gap;
  - R-all is an oracle diagnostic and is not achievable by the current learned system.
- **Next (needs review):**
  - rollout-error attribution, prepared in `docs/rollout_attribution_spec.md` (not launched);
  - for H = 1, a QRL-style quasimetric value head (`docs/next_experiment_plan.md`);
  - literature context in `docs/literature_integration_memo.md`.

### 2026-11-30: Multi-step rollout error attribution (diagnostic)

Spec `docs/rollout_attribution_spec.md` (prepared and reviewed before launch), results
`docs/rollout_attribution_results.md`, code `world_model/evaluation/rollout_attribution.py`,
`scripts/{run,report}_rollout_attribution.py`, outputs `outputs/rollout_attribution/`.

- **Housekeeping:** pushed dd70d71 and a9706a4 (with e5edd57 and e4f2013); remote a9706a4b853da854b3b50591619f238a02960a33.
- **Pre-launch checks:**
  - the implementation matches the spec; the "consecutive transitions" analysis was missing and was added before the launch;
  - 5 seeds, the existing frozen checkpoints, and the 50 held-out layouts (the same 1,000 start states per seed);
  - privileged state is used only in the evaluator (true transition classes and ground truth);
  - nothing was retrained.
- **Semantics:**
  - a corrected step uses the true latent displacement and continues from the corrected latent;
  - fix_blocked equals the earlier R-blocked reference and fix_all the true latents (tests);
  - teacher forcing predicts each step from the true latent.
- **Deviation:** no closed-loop runs exist at H = 2, so H = 2 is analysed on held-out states only.
- **Validation:**
  - the model variant reproduces every logged baseline decision (0 mismatches over about 10.4k decision states);
  - fix_all reproduces the perfect-dynamics agent's action at 98-100% of Part C decisions (float rounding at near-ties).
- **Results (5 seeds):**
  - autoregressive pose accuracy 0.83 -> 0.24 over 8 steps; teacher-forced flat at about 0.84; accumulation -0.60 at step 8;
  - P(wrong | previous wrong) 0.87 vs 0.30; first-error class turn 0.52, valid forward 0.26, blocked 0.22.
  - Decision gap recovered at decision states: teacher forcing 0.61 / 0.76 (0.606 / 0.765) at H = 4 / 8; single classes 0.25-0.45.
  - First-action optimality: +0.12 / +0.25 with teacher forcing.
  - At H = 1, fix_turn recovers 0.55 (+0.048 optimality).
  - Single-class corrections can lower net optimality at H >= 4 (valid forward -0.03 / -0.05).
  - In matched failure episodes, teacher forcing reproduces the perfect-dynamics choice in 68% / 80% (H = 4 / 8).
- **Reading (pre-registered):** accumulation dominates at H = 4 and 8; mixed with turns at H = 1.
  All variants are diagnostic counterfactuals, not achievable performance.
- **Next (needs approval; not implemented):** dynamics trained with K = 8 vs K = 4 rollout loss,
  with encoder, termination, value head A, planner and starts fixed. Primary outcome: closed-loop
  success at H = 8 / 4 with head A.

### 2026-11-30: K = 8 vs K = 4 rollout-loss dynamics (negative; reading C)

Spec `docs/dynamics_k8_spec.md` (fixed before training), results `docs/dynamics_k8_results.md`, code
`scripts/{train,report}_dynamics_k8.py`, `FixedLengthLoader` (`world_model/training/loop.py`),
`train_dynamics(..., batches_per_epoch)`, `run_rollout_attribution --dynamics-checkpoint --out --heldout-only`;
outputs `outputs/dynamics_k8/`.

- **Housekeeping:** committed and pushed the attribution milestone as b246d95 after a pre-push audit.
- **Design:** only the rollout-loss horizon changes (4 -> 8). Encoder, termination, value head A, planner, data,
  initialization, optimizer and episodes are fixed. The budget is matched in optimizer updates: an epoch is 70
  updates (one K = 4 pass), patience 15, cap 21,000 updates, selection on the K = 8 validation loss.
- **Validation:** the new loop with K = 4 reproduces current_K4 bit for bit in 5/5 seeds; identical initial
  weights (hash) in 5/5; the mechanism runs use the same 1,000 held-out states and layouts as the K = 4 runs.
- **Training:** 4/5 K = 8 runs early-stopped after 25-36 epochs (1,750-2,520 updates): training loss kept falling,
  validation loss plateaued from about epoch 14. Seed 3 ran the full 21,000 updates. K = 4 has the lower K = 8
  validation loss in every seed. Not changed after seeing this (spec).
- **Results (head A, 5 seeds, mean [95% t-CI]):**
  - H = 8 success −0.040 [−0.101, +0.021] (primary not met); H = 4 −0.124 [−0.242, −0.006]; H = 1 −0.093
    [−0.179, −0.007] (guardrail violated);
  - step-1 pose accuracy 0.83 -> 0.22 (guardrail violated); step-8 0.24 -> 0.06 (mechanism not improved);
  - failures shift toward wall-bump loops at every H.
  - The smaller accumulation gap (0.60 -> 0.16) is an artifact: the early-stopped models are wrong from step 1.
  - Seed 3 (full budget) is also worse than K = 4 at every rollout step and at every H (n = 1, anecdotal).
- **Reading (pre-registered): C.**
  - **Established:** K = 8 training under the K = 4 training protocol degraded model accuracy and planning
    performance.
  - **Supported explanation (post hoc, not pre-registered):** early stopping and optimization difficulty appear to
    be major contributors (4/5 runs stopped at about 10% of the budget; K = 4 has the lower K = 8 validation loss).
  - **Not established:** whether a well-optimized K = 8 model, or a K = 8 refinement initialized from a trained
    K = 4 model, can reduce accumulated drift. No general claim about multi-step objectives follows from this.
- **Reproduction audit:** k4_check equals current_K4 in weights (keys, order, dtypes) and in every per-epoch train
  and validation loss, 5/5 seeds. Optimizer state is saved by neither pipeline; the checkpoint `step` field differs
  by convention (core 0, new epochs run).
- **Next:** not chosen. The warm-start variant changes budget and initialization and needs its own rationale and
  spec. Open problem: improve long-horizon consistency without sacrificing one-step model competence.

### 2026-11-30: Value heads on multi-step model-predicted latents (D vs B, D-true control)

Spec `docs/value_multistep_spec.md` (approved; two clarifications before results: depth-1 subset, zero-variance
states), results `docs/value_multistep_results.md`, code `world_model/evaluation/value_multistep.py`,
`scripts/{run,eval,report}_value_multistep.py`, `scripts/report_synthesis.py`, `run_closed_loop_eval --heads-root`,
`rollout_attribution.heldout_sample` (refactor, behaviour unchanged); outputs `outputs/value_multistep/`,
`outputs/synthesis/`.

- **Design:** frozen encoder, current_K4 dynamics, termination head and planner. D: B's examples extended to depth
  k ~ U{1..8} with uniform random continuations, target V*(s_k), input the planner's autoregressive rollout. D-true:
  the same examples, true latents. Same head protocol as B.
- **Validation:** B retrained from the rebuilt examples equals the existing B checkpoint bit for bit (5/5); D's
  depth-1 subset equals B's examples bit for bit; targets equal PoseGraph rollouts exactly and expert Monte Carlo
  returns within 3.3e-16; evaluator gate (B's logged H = 1 run reproduced exactly); the fixed-state evaluator
  reproduces the rollout attribution's head-A results exactly at H = 1/2/4/8; dynamics hash unchanged.
- **Tolerance change after a failure:** the "D input = planner rollout" check (1e-4) failed in seeds 1 and 2 at
  1.2e-4. A float64 reference showed the builder (<= 9.0e-5) and the planner's own float32 rollout (<= 6.9e-5)
  deviate from exact arithmetic by the same order. The tolerance was raised to 5e-4 after the failure.
- **Results (5 seeds, mean [95% t-CI]):**
  - primary, H = 8 success D − B: +0.017 [−0.067, +0.101] (not met); H = 4: −0.016 (not met);
  - fixed-state optimality D − B: −0.006 (H = 8), −0.016 (H = 4) (not met);
  - attribution D − D-true: H = 8 success +0.211 [+0.042, +0.380] (5/5), fixed-state optimality +0.048 (met);
  - guardrail H = 1 success D − B: −0.148 [−0.189, −0.107] (violated).
- **Established:** multi-step predicted-latent training adds nothing over one-step (B) at H = 4 / 8 and costs H = 1
  performance. Training on model-predicted inputs beats training on true inputs with identical targets and
  coverage; D-true is similar to A (not a pre-registered comparison). At identical prediction accuracy, the value layer moves
  H = 8 success from 0.13 (A) to 0.34-0.36 (B / C / D); perfect dynamics (privileged) reaches 0.86.
- **Supported (post hoc):** at depth 8, sibling ranking on predicted end states is near chance (0.53) for every
  head, including D, while true-latent ranking stays at 0.76-0.80. Drift appears to remove the information needed
  to order neighbouring end states, at least for this head class. B / D's remaining H = 8 advantage coincides with
  less spurious value spread across sequences (1.37 vs 1.57).
- **Not established:** that no value function could recover these decisions; anything about partial observability.
- **Exploratory:** ranking errors concentrate on blocked sibling pairs; distant starts (>= 10 steps) give poor
  decisions for every head (H = 8 optimality 0.52-0.54).
- **Synthesis:** `docs/synthesis_table.md`, `docs/value_multistep_figures/synthesis_prediction_decision_success.svg`.

### 2026-11-30: Egocentric replication of predicted-latent value training (A-ego vs B-ego)

Spec `docs/value_predicted_ego_spec.md` (approved; written before training), results
`docs/value_predicted_ego_results.md`. Code changes (compatibility only): `run_value_predicted` (`--conditions`;
unavailable visited sets and reference heads recorded instead of required; frozen-model hashes),
`run_closed_loop_eval` (`--core-value-head`, `--compare-to-core`: reproduction gate against core-suite logs),
`eval_value_multistep` (`--heads`, `--out`, `--no-attribution-check`; per-state aliasing flags),
`scripts/report_value_predicted_ego.py`, config `configs/experiments/value_predicted_egocentric.yaml`.
Outputs `outputs/value_predicted/egocentric_seed{0-4}/`, `outputs/value_predicted/ego_gates/`.

- **Design:** egocentric core-suite encoder, current_K4 dynamics, termination and planner frozen. A-ego (true
  successor latents) vs B-ego (one-step predicted), identical examples (66,053 / 13,403), targets and protocol;
  C not trained. Same layouts, splits and 200 evaluation episodes as top-down (verified).
- **Gates (all passed before training):** frame audit 3,086/3,086 (`scripts/audit_egocentric_frames.py`); A/B identity; targets exact (Monte Carlo within
  3.3e-16); frozen-model hashes unchanged; core egocentric H = 1 logs reproduced in 5/5 seeds on every logged
  quantity. The core log has no actions, so the gate compares per-step regret and steps-to-goal; this correction
  to the Phase 1 wording was stated in the spec before running.
- **Primary (confirmatory):** H = 1 success B − A +0.116 [+0.043, +0.189], 5/5 seeds -> replicated
  (top-down +0.121 [+0.067, +0.175]).
- **Secondary:** H = 4 +0.063 [−0.019, +0.145]; H = 8 +0.105 [+0.025, +0.185]. Fixed states: one-step greedy
  optimality on predicted successors +0.349 (A 0.361, below-chance ranking 0.48); on true successors −0.034.
  Deployed-objective optimality B − A +0.356 (H = 1), ≈ 0 at H = 4 / 8. B-ego replaces wall-bump loops with
  turning loops at H = 1.
- **Exploratory:** 36% of poses (24.7% of held-out start states) alias; V* spans 0.52 among poses sharing a frame.
  At H = 1 the B − A gain is largest at aliased start states (+0.743 vs +0.229). Hypothesis: aliased frames are
  mostly wall views, where blocked-move prediction errors push A off-distribution.
- **Not established:** POMDP or memory competence; other environments; the aliasing mechanism.


### 2026-12-01: G3 outcome, S11N5 paused, Experiment D (observability × horizon planning penalty)

- **G3 (Memory Maze reference controllers, job 250666; verified from `sacct` and the output files):**
  - 20/20 9×9 tasks COMPLETED (3 h 12 min – 3 h 53 min each) and 20/20 11×11 tasks hit the 4 h TIMEOUT, so there
    are no 11×11 data;
  - R1 (route follower) reached the target from 20/20 anchors; R2 (greedy one-step lookahead) from 1/20, with
    all-zero values in 16–18/20 anchors;
  - **invalid as a controller-agreement test;** agreement statistics discarded (`outputs/research_prep/g3_assessment.md`);
  - process failures: no standalone competence smoke test before the array; one shared log file for all tasks.
- **S11N5 supporting experiment:**
  - approved, then paused and superseded; not run;
  - its Gate 3 was mis-specified on the regret scale (a 0.15 regret reduction is unreachable when random regret
    ≈ 0.02) and needed training before gates (`outputs/research_prep/supporting_experiment_plan.md`).
- **Literature decision:** after reading Value-Guided JEPA, QRL and HIQL in full, Experiment D (existing checkpoints,
  no training) was chosen over QRL / JEPA / HIQL adaptations (`outputs/research_prep/literature_experiment_decision.md`).
- **Experiment D:**
  - spec frozen before the main runs (`outputs/research_prep/observability_horizon/spec.md`, `frozen.sha256`);
  - results in `report.md` there;
  - new code (uncommitted): `world_model/evaluation/horizon_penalty.py`, `scripts/run_horizon_penalty.py`,
    `scripts/audit_horizon_penalty.py`, `scripts/report_horizon_penalty.py`, `tests/unit/test_horizon_penalty.py`
    (10 tests pass).
  - **Audit:** objective identity, independent Q\* (real-simulator BFS, 3e-16), expert competence 100%, and 0/4,500
    logged-action mismatches all passed. My extra first-action-value tolerance failed for top-down seed 4 (1.2e-4
    float32 order effect; recorded, not relaxed).
  - **Gate 3** passed in both modes (optimal-share excess +0.52 ego, +0.55 top).
  - **Primary:** Δ_ego = P_ego(8) − P_ego(1) = −0.0030 [−0.0039, −0.0022] (0/5 positive), **negligible at the
    ±0.005 margin**.
  - **Comparator:** Δ_top +0.0076 [+0.0063, +0.0089] (5/5). Contrast Δ_ego − Δ_top −0.0106 [−0.0127, −0.0085],
    i.e. smaller horizon growth under egocentric observation. This is the opposite of the hypothesis.
  - P_ego(H) is U-shaped: H = 1 learned regret is at random level (0.0194 vs 0.019).
  - Teacher forcing removes about 76% (top) / about 53% (ego) of the H = 8 penalty (fixed-state).
  - **Sensitivity:** 30–35% of states are near-ties, almost all exact ties of the perfect-dynamics planner at
    H = 8. Excluding them flips Δ_ego to +0.0033 [+0.0016, +0.0049]; Δ_ego − Δ_top stays negative (post hoc).
  - The estimand is fragile in egocentric mode; the reference is privileged; no causal claim about observability.
  - Independent re-computation matched exactly. Runtime about 29 min on the laptop.
  - **Correction (2026-12-01 02:58):** the "one shared log file for all tasks" statement above is wrong. Each G3
    array task wrote its own log (`m1-g3-250666…250705.out`). The completion counts are unaffected.

### 2026-12-01: Cross-environment mission (Memory Maze 9×9 pilot; Procgen excluded)

- **Records:** `outputs/cross_environment_mission/` (`final_recommendation.md`, logs, specs, results). All code is
  in `outputs/cross_environment_mission/memory_maze/code/`; nothing in `world_model/` or `scripts/` was changed
  for the mission. Hydra mirror `~/wm/xenv/`. 565 Slurm jobs, all COMPLETED.
- **Procgen:** not executable (no cp312 wheel; installation not authorized).
- **G3 re-verified:** 20 completed (9×9) / 20 timed out (11×11); the "only two ran" premise was not supported.
- **Memory Maze passed every critical gate:** smoke and determinism; R1 competent (39/40, 30/30 fresh;
  240/240 anchors); approximate fixed-continuation reference Q_R1 validated (0 render/physics or repeat
  mismatches).
- **Data:** 160 mazes, 1,000-step episodes, split by maze (100 / 20 / 40), 0 layout overlap.
- **Models:** 5 seeds of the repo architecture (AE 64-d, current_K4 dynamics, calibrated hit head, value head).
  Spec frozen before results. An independent pre-result audit led to 2 fixes (unweighted hit BCE; true post-hit
  continuation).
- **Results:**
  - prediction beats persistence and mean-delta about 3× at k = 1 and k = 8 (5/5);
  - **G-planner failed** on the main anchors (+0.137 [+0.093, +0.180] < 0.15), so regret is descriptive;
  - H = 1 learned regret = random; Δ inconclusive.
  - **Pre-registered A2** (target-visible anchors): gate passed (+0.172); Δ_vis +0.0011 [+0.0004, +0.0017], 5/5
    positive, negligible at the ±0.005 margin.
  - **Closed loop:** H = 4/8 1.8–1.9 targets per episode (random 0.15; R1 24.9); H = 1 collapses to absorbing
    loops (0.025).
  - **Traces:** all 37 hits in 16 traced episodes followed target visibility.
- **Conclusion:** decisions are value-limited under partial observability, not prediction-limited.
  **CONDITIONAL GO:** a memory-capable value or latent is needed before further dynamics-error work in Memory Maze.

### 2026-12-01 (correction, appended): Memory Maze colour-based visibility measure invalid; dev3 D0/D1 results

- **What happened:** in dev3 development stage D1, the colour-match "target visible" measure (±25 from the
  border colour, ≥ 10 pixels) was compared against privileged line of sight on 600 states. Precision was 0.58,
  recall 0.87.
- **Cause:** walls are textured in the target colours.
- **Affected:**
  - the pilot's post hoc visibility split (invalid as stated);
  - A2's description as "target-visible" (A2's numbers stand for its colour-selected anchor set, but not as
    evidence about visible targets);
  - the trace claim that all 37 hits followed visibility (not supported as stated);
  - the post hoc support for the hypothesis that the "single-frame value cannot locate out-of-view targets"
    (withdrawn; it is again an untested hypothesis);
  - the visibility-stratified design-calibration rows.
- **Unaffected:** G-model, the main-anchor G-planner FAIL and regret levels, the closed-loop counts, R1 and oracle
  validation, G3, MiniGrid Experiment D.
- **Full correction:** appended to `outputs/cross_environment_mission/selected_environment/pilot_results.md`,
  `final_recommendation.md`, `qualitative_inspection.md` and `replication_results.md`. Original text preserved.
- **dev3 records** (`outputs/memory_maze_dev/`):
  - D0 reproduction PASS (rescoring exact; seed 0 retrain bitwise);
  - D1 replay bitwise on 120 mazes; dense labels exactly equal to all 72,231 stored labels;
  - the 40 development test mazes were skipped (my array-mapping error).
- **Decision (you, 2026-12-01):**
  - strata are redefined by exact segmentation of the agent's camera: visible = at least 1 current-target pixel,
    evaluation only;
  - AMD validation approved (≤ 1 CPU-h);
  - no parallel packing; no reduction of the D1b identity checks;
  - ceiling 150 / threshold 135 CPU-h unchanged; D3–D5 not authorized.

### 2026-12-01 (evening): Memory Maze dev3 development stages D2–D5 complete; development stop rule triggered

- **Candidate adequacy (D2):** G-cand fails for N = 32, N = 128 and the structured fallback, at H = 4 and H = 8. H ≥ 4
  is candidate-limited under the frozen protocol; PO3 and PO4 were not tested.
- **Visibility:** strata now use exact camera segmentation, validated against line of sight (precision 1.00,
  recall 0.99).
- **H = 1, 7 value models, 5 development seeds:**
  - no model passes G-comp (best: decision-time GRU, κ 0.24 [0.10, 0.39]), so the development stop rule triggers;
  - history models (GRU, Stack-4) beat feed-forward descriptively (κ 0.21–0.24 vs 0.12–0.14);
  - PO2 +0.26 steps on seen-hidden states [−0.03, +0.60], 5 / 5 seeds positive, but not meaningful and not gated.
  - **Not material at this precision:** coverage, capacity, exposure.
- **Independent audit:** no code bugs. The R1-action-history threat was checked and is not supported as the main
  driver. The action-zeroed control is still open.
- **Reports:** `outputs/memory_maze_dev/final_execution_report.md` and `ledger.md`. Nothing committed.
