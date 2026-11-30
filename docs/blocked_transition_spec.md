# Blocked-transition diagnostic: specification

Status: written 2026-11-29, before implementation and before any result (approved).
Motivation: `docs/closed_loop_eval_results.md`.
- About 40% of all failures are period-1 cycles: forward into a wall, repeated forever.
- The predicted-latent value heads barely reduce them (331 → 294 at H = 1).
- *Hypothesis:* the dynamics model does not predict that a blocked forward leaves the state
  unchanged, so the planner scores the bump as progress.

**No fix in this experiment:** no blocked-transition loss, no change to training data, no
retraining of the dynamics, no change to the planner. This is a diagnostic only.

## Frozen

- Per training seed: the encoder, dynamics (`current_K4`), termination head, and the A / B / C
  value heads of `outputs/value_predicted/`.
- The closed-loop episodes of `outputs/closed_loop_eval/` (200 per seed, H = 1 / 4 / 8), used
  as they are.
- Outputs: `outputs/blocked_transition_diagnostic/`.

## Stage 1: does the model make the error?

**Transitions:** all eligible (goal-connected, non-terminal) poses of the 50 labelled
**held-out** test layouts, three classes of (pose, action):
- **blocked forward:** the cell ahead is a wall, so s′ = s (`PoseGraph.next_pose[p, 2] == p`);
- **clear forward** (control): s′ ≠ s and not onto the goal;
- **turn left / right** (control): orientation changes.

Transitions onto the goal are terminal and are excluded.

**Per transition** (z = the frozen encoder's latent of the rendered frame; ẑ′ = f(z, a)):

1. **True transition:**
   - is the rendered successor frame identical to the current frame? (Asserted for every
     blocked move, so the true latent displacement ‖z′ − z‖ is exactly 0.)
   - ‖z′ − z‖ for the controls.
2. **Predicted transition:**
   - the predicted displacement ‖ẑ′ − z‖;
   - the prediction error ‖ẑ′ − z′‖;
   - for blocked moves, these two are equal.
   - Reference scale: the median true displacement of clear forward moves.
3. **Semantic transition (primary): nearest-pose decoding.** The pose whose rendered latent, within
   the same layout, is closest to ẑ′.
   - Reported: decoded pose correct (= s′); for blocked moves, *decoded position changed* and
     *decoded orientation changed*.
   - For clear forward moves: decoded position correct. For turns: decoded orientation correct.
   - Decoding is unambiguous in top-down frames (nearest-pose retrieval was validated in the
     value diagnostics).
4. **Semantic transition (secondary): linear probes.** Fit on true latents of the training
   layouts only (ridge; L2 chosen on validation layouts), applied to z′ and ẑ′:
   - direction (4-class), wall ahead (binary), agent x and y (regression), V\* (regression);
   - accuracy or R² on ẑ′ vs on z′.
   - The earlier probes found some of these weakly decodable, so this is a supporting measure only.
5. **Reward and termination:** the predicted termination probability sigmoid(term(z, a)). Its
   true value is 0 for every non-goal transition, and the predicted reward is a deterministic
   function of it.
6. **Value:** for the A / B / C heads, V̂(ẑ′) − V̂(z′). For blocked moves this is the spurious
   value gain of a move that goes nowhere.

**Statistics:** per seed, means or medians over transitions by class; across seeds, mean
[95% t-CI over 5 seeds]; blocked minus clear-forward contrasts paired within seed. Transitions
are not replications.

## Stage 2: does the error explain the planner's wall-bumping?

**Wall-bump decisions:** in the closed-loop episodes, every decision step at which the planner
chose forward into a wall.
- Grouped as **in a period-1 cycle** (the bump repeated until timeout), or **isolated** (a bump
  followed by another action).
- **Control:** decision steps at blocked states where the planner did *not* choose forward,
  and steps where forward was clear and chosen.

**At each wall-bump decision** (same state, head, horizon and candidate set as the planner):
- **Model:** the planner's first-action values (logged) and its predicted consequence of
  forward: decoded pose of ẑ′, displacement, V̂(ẑ′) − V̂(z).
- **Counterfactual "true dynamics":** re-score all candidates with the **true** successor latents
  (the encoder's latents of the states the sequences actually reach), keeping the learned value
  and termination heads. Is forward still the argmax first action?
- **Counterfactual "true value":** the oracle G_sim (exact transitions and V\*). Is forward ever
  optimal? (It never is, but this is checked.)

**Reading (fixed in advance):**

| outcome at wall-bump decisions | reading |
|---|---|
| with true dynamics, forward is **no longer** chosen in most bump decisions | the dynamics error explains the bump |
| with true dynamics, forward is **still** chosen | a value or termination ranking error: the learned value prefers staying over the turned states, and a dynamics fix would not help |
| mixed | both, reported as fractions |

Also reported: whether the predicted displacement and decoded "progress" at bump decisions
differ from those at blocked states where the planner turned instead. This tests whether
bump decisions are where the error is largest.

**Statistics:** per seed, head and horizon, fractions over bump decisions (with counts); across
seeds, mean [95% t-CI]. Bump decisions within an episode are not independent (a period-1 cycle
repeats the same decision). The primary unit is therefore the **episode's first bump decision**;
all bump steps are reported as well.

## Representative trajectories

From the closed-loop episodes (seed 0, head C, H = 1), the first 2 episodes in evaluation order
from each of: success, wall-bump failure (period-1 cycle), turning failure (period-2 cycle).
For each step: pose, action, Q\*, planner first-action values, and the decoded predicted pose of
the chosen action. The rule is fixed here, with no cherry-picking.

## Caveats stated in advance

- Nearest-pose decoding and Q\* are privileged (evaluation only).
- With learned termination, a forward bump next to the goal could also be a termination error.
  The termination probability is reported for that reason.
- The "true dynamics" counterfactual changes all steps of each candidate, not only the bump.
  At H = 1 this is exactly the bump itself.
