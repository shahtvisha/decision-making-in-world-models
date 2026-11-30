# Larger closed-loop evaluation of the predicted-latent value heads: specification

Status: written 2026-11-29, before implementation and before any new episode was run (approved).
Motivation: `docs/value_predicted_results.md`. With 30 episodes per seed, the H = 1 closed-loop
gain (+0.127 [+0.020, +0.234]) is suggestive, not conclusive.

## Question

Does predicted-latent value training produce a **reproducible** closed-loop benefit? Is the
benefit explained by fewer or shorter oscillation traps?

## What is evaluated (nothing is retrained)

- **Heads:** A (true-latent trained), B (predicted-latent trained) and C (mixed), using the
  existing checkpoints `outputs/value_predicted/topdown_seed{0..4}/{A,B,C}/value.pt`.
- **Frozen:** the encoder, dynamics (`current_K4`), termination head, planner (`MPCAgent`,
  exhaustive candidates, first-index tie-breaking), environment and reward configuration.
- **Episodes:**
  - `evaluation_seeds` with `evaluation.num_eval_episodes = 200`: the first 200 of the fixed
    permutation of the test-split seeds.
  - The seed determines layout, start position and orientation. There is no other randomness:
    environment, dynamics and planner are deterministic.
  - Every condition, seed and horizon gets the identical 200 starts.
  - **Overlap with earlier results:** the first 30 episodes are the 30 of the earlier evaluation.
    The primary comparison is therefore also reported on **episodes 31–200 alone**, which no
    earlier analysis has seen. That is the confirmation set.
- **Horizons:** H = 1 is primary; H = 4 and 8 are secondary. All three are run, since the budget
  allows it (see Compute).
- **Cap:** 60 steps (`evaluation.max_episode_steps`).

## Lean evaluator, and its validation before the full run

The existing runner computes the full per-step diagnostic decomposition, about 1 h per
30-episode run. The lean evaluator drives the same agent and episode loop (`MPCAgent`,
`task_objective` with the value head swapped in, `rollout.run_episode`). It records only:
- the pose;
- the action;
- the reward, from the oracle transition table (checked against the episode return);
- the planner's three first-action values (max of J over sequences with that first action);
- Q\*(s, ·), V\*(s) and the steps-to-goal (evaluation only).

**Validation, before the full run:**
1. **Reproduction:** on the earlier 30 episodes (seed 0, A / B / C, H = 1 / 4 / 8), the lean
   evaluator must reproduce the existing closed-loop runs exactly: every action, length, success
   and return.
2. **Identical starts:** the start pose and layout of every episode must be identical across
   A / B / C (asserted from the logs).
3. **Rewards, termination and timeout:**
   - the sum of the per-step oracle rewards equals the logged return (to 1e-9);
   - success ⇔ the last transition is terminal onto the goal;
   - timeout ⇔ 60 steps without success.
   - No other termination exists in SimpleCrossing (no lava; the MiniGrid cap of 324 exceeds 60).
4. **Reproducibility:** rerunning the smoke test gives identical outputs.

## Oscillation: operational definitions (fixed before any analysis)

Let s_0 … s_{T−1} be the states (poses) at the T decision steps and a_t the actions.
- **Revisit:** a step t whose state occurred at an earlier step.
- **Repeated state-action pattern:** a (state, action) pair that occurs at ≥ 2 steps. Reported:
  the number of distinct such pairs, and the number of occurrences beyond the first.
- **Repeated cycle:** a segment of length p ≥ 1 that is immediately repeated,
  s_{i..i+p−1} = s_{i+p..i+2p−1}.
  - **Longest repeated cycle:** the largest such p.
  - **Fraction of steps in repeated cycles:** steps covered by any such repeated segment, divided by T.
- **Persistent cycle** (the oscillation definition):
  - The trajectory from step t to the end of the episode is periodic with some period p ≥ 1
    (s_i = s_{i+p} for all t ≤ i < T − p), and this tail contains at least two full periods and
    at least 4 steps.
  - **Onset:** the smallest such t (the step at which the persistent cycle begins).
  - **Period:** the smallest p for that tail.
  - **Time in cycle:** T − t.
  - A single revisit is **not** a persistent cycle unless the following trajectory repeats.
- **Episode outcome:** success, timeout, or other termination (expected never; counted).
- **Prediction to test, not assumed:** the policy is a deterministic function of the state, so
  every revisit should start a persistent cycle. Reported: the share of episodes with a revisit
  that end in a persistent cycle starting at that revisit's first visit.

## Analyses

**Primary:** C − A success at H = 1, on all 200 episodes and on episodes 31–200.

**Secondary:**
- B − A and C − B;
- return: undiscounted (the logged return) and discounted, sum γ^t r_t with γ = 0.99;
- steps to goal (successful episodes, and paired on episodes both heads solve);
- timeout rate;
- H = 4 and 8.

**Oscillation:**
- probability of entering a persistent cycle, onset, time in cycle, period;
- revisits; repeated patterns; longest repeated cycle;
- success among episodes with vs without a detected persistent cycle (descriptive).

**Matched episodes** (same start; A fails, B or C succeeds, and the reverse):
- **First divergence step t\*:** trajectories are identical until the first differing action.
- **At t\*:** the state's steps-to-goal; both heads' three first-action values; Q\* of each
  chosen action; whether each choice is Q\*-optimal; how many steps after t\* A's persistent
  cycle begins.
- Representative episodes are listed with these quantities.
- **"Decisive states" hypothesis:** the heads differ at few states, and the success difference
  arises at the first divergence.
  - Supported if, in A-fails/C-succeeds pairs, C's action at t\* is Q\*-optimal and A's is not,
    more often than the reverse.
  - It is reported descriptively, with counts per seed. Causality is not claimed: by
    construction, a different action changes the rest of the trajectory.

## Statistics

- **Seeds are the replication unit** (n = 5).
- **Per seed:**
  - each condition's mean over the 200 episodes;
  - paired episode differences (e.g. C − A success, in {−1, 0, 1}), averaged;
  - a within-seed 95% interval from a cluster bootstrap over **layouts** (episodes share
    layouts; 2,000 resamples, seeded).
- **Aggregate:**
  - mean of the 5 seed means, with a 95% Student-t interval over seeds (primary);
  - a hierarchical bootstrap that resamples layouts within each seed, conditional on these 5
    trained models (secondary).
- **Counts:** episodes, distinct layouts, and episodes per layout are reported.
- **No significance claims from uncorrected multiple comparisons.** Only the pre-registered
  primary comparison is read as confirmatory; everything else is descriptive.
- **"Confirmed":** C − A success at H = 1 with a seed-level 95% CI excluding 0, on all 200
  episodes **and** on episodes 31–200.

## Compute

Profiled: one H = 8 planning step takes about 15 ms (CPU; Apple MPS no faster). That gives
5 seeds × 3 heads × 3 horizons × 200 episodes × ≤ 60 steps ≈ 0.5M planning steps, i.e. tens of
minutes on CPU in parallel. Single-threaded CPU keeps the runs deterministic and comparable with
the logged runs.

## Caveats stated in advance

- **The planner is deterministic and the policy memoryless.** Success then amounts to never
  revisiting a state before the goal, so oscillation and failure are nearly the same event by
  construction. The mechanism question is therefore *where* the heads first differ, not whether
  cycles "cause" failure.
- **Layouts repeat:** 200 episodes cover fewer than 54 distinct test layouts; the cluster
  bootstrap accounts for that.
- **Same states:** the first 30 episodes were seen before (hence the separate confirmation set).
