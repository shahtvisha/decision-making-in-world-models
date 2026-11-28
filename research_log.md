# Research Log

Chronological record of meaningful research and implementation decisions,
experiments (including failed ones), and changes in direction. This is not a
daily activity diary. Add new entries at the bottom of the timeline.

## Current Status
- Phase: Architecture. Foundational interfaces are implemented. No experiments yet.
- Completed: Repository setup (2026-11-28). Initial research architecture
  (2026-11-28), with metrics, oracles, exhaustive MPC, data containers, and
  config tested on synthetic inputs and a toy gridworld.
- In progress: None.
- Next steps: Resolve the open decisions in "Research Architecture: Initial
  Design". Then implement the MiniGrid adapter (milestone 1).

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
