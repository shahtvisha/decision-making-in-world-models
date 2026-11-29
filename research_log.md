# Research Log

Chronological record of meaningful research and implementation decisions,
experiments (including failed ones), and changes in direction. This is not a
daily activity diary. Add new entries at the bottom of the timeline.

## Current Status
- Phase: Core suite. Milestone-6 implementation done and validated; the multi-seed core suite is next.
- Completed:
  - milestones 1–5;
  - milestone 6 implementation: value/dynamics factorial, observation-constrained reference agent, probes, history dynamics, convergence criteria, seed-paired evaluation, suite runner, SLURM script;
  - protocol pre-registered (spec §12).
- In progress: core suite (5 seeds × 2 observation settings).
- Next steps: aggregate across seeds; test H-a, H-b, H-c (spec §12.4).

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
