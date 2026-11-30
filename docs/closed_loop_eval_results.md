# Larger closed-loop evaluation of the predicted-latent value heads: results

Spec (written before any new episode was run): `docs/closed_loop_eval_spec.md`.
Tables: `docs/closed_loop_eval_tables.md`. Matched episodes: `docs/closed_loop_eval_matched_episodes.md`.
Figures: `docs/closed_loop_eval_figures/*.svg`. Raw outputs (git-ignored): `outputs/closed_loop_eval/`.

## Result

- **The closed-loop gain is confirmed at H = 1 (pre-registered).**
  - C − A success, all 200 episodes: **+0.133 [+0.064, +0.202]**, positive in 5/5 seeds.
  - On the 170 episodes never analysed before: **+0.127 [+0.069, +0.185]**, 5/5 seeds.
  - Success 0.145 (A) → 0.278 (C); discounted return +0.176 [+0.086, +0.266].
- **B gains just as much:** B − A = +0.121 [+0.067, +0.175] (5/5).
- **C does not outperform B:** C − B = +0.012 [−0.093, +0.117] at H = 1, and within ±0.02 at every
  horizon. The fixed-state advantage of C on true latents does not show up in closed loop.
- **Secondary horizons, same direction, less consistent across seeds:**
  - H = 4: C − A +0.126 [−0.013, +0.265] (4/1); B − A +0.109 [+0.008, +0.210] (4/1).
  - H = 8: C − A +0.220 [+0.006, +0.434] (4/1); B − A +0.212 [−0.005, +0.429] (4/1).
  - The exceptions: seed 4 at H = 4 (−0.045), and seed 3 at H = 8 (−0.020).
- **Oscillation: every failure is a persistent cycle, and the new heads produce fewer of them.**
  - Episodes ending in a cycle: 0.855 → 0.722 (C) at H = 1.
  - Steps spent in the cycle: −7.8 [−11.7, −4.0] per episode.
- **Mechanism, descriptively supported:** in episodes where A fails and C succeeds, the
  trajectories first diverge at one decision. There C's action is Q\*-optimal in 91% of cases and
  A's in only 10%, and A's cycle begins within 2 steps of the divergence in 84% of cases.
- **The traps are of two kinds,** and absolute success is still low (≤ 0.35):
  - walking forward into a wall forever (every period-1 cycle);
  - turning left and right in place (every period-2 cycle);
  - together more than 95% of all cycles.

## Setup

- **Heads:** the existing A / B / C checkpoints (`outputs/value_predicted/`). Nothing is retrained,
  and the encoder, dynamics, termination, planner and task are unchanged.
- **Episodes:**
  - 200 per seed (5 training seeds), the first 200 of the fixed held-out permutation;
  - identical starts (layout, position, orientation) for A / B / C, asserted;
  - 63 distinct test layouts, with 1–17 episodes per layout;
  - episodes 1–30 are the earlier evaluation, so episodes 31–200 form the confirmation set.
- **Run:** horizons H = 1 (primary), 4 and 8; 60-step cap; 9,000 episodes in total.
- **Lean evaluator:** the deployed `MPCAgent` and `run_episode`, with a small per-step record.
- **Statistics:**
  - seed-level mean [95% t-interval over 5 seeds] (signs +/−);
  - within seed, a cluster bootstrap over layouts;
  - a hierarchical bootstrap (layouts resampled within the fixed seeds) as a secondary interval.
  - Only the pre-registered primary comparison is read as confirmatory; everything else is descriptive.

## Validation

- **Reproduction:** on the earlier 30 episodes (seed 0; A / B / C; H = 1 / 4 / 8), the lean
  evaluator reproduces the earlier closed-loop runs **exactly**: 11,025 steps, every action, pose,
  length, success and return.
- **A rerun of the smoke test** is bit-identical. Starts are identical across conditions.
- **Every episode:**
  - the sum of the oracle rewards equals the logged return (≤ 1e-9);
  - success ⇔ the final transition is terminal at the goal;
  - every non-success is a 60-step timeout; there was no other termination.
- **Structural prediction confirmed, not assumed:** the policy is a deterministic function of the
  state, so every revisit should start a permanent cycle.
  - Observed: in 100% of episodes with a revisit, the persistent cycle starts at or before the
    revisited state's first visit.
  - Success is 0 among episodes with a cycle and 1 among episodes without one.
- **Tests:** 7 unit tests cover the oscillation definitions (a single revisit is not a cycle,
  period and onset, minimum tail, coverage), the divergence logic and the bootstraps.

## Results

**Primary horizon H = 1, paired differences** (all 200 episodes; confirmation set in brackets below):

| pair | success | hier. bootstrap | discounted return | timeout | time in cycle | steps to goal (both solved) |
|---|---|---|---|---|---|---|
| **C − A** | **+0.133 [+0.064, +0.202] (5/0)** | [+0.091, +0.177] | +0.176 [+0.086, +0.266] | −0.133 | −7.8 [−11.7, −4.0] | −0.04 [−0.12, +0.03] |
| B − A | +0.121 [+0.067, +0.175] (5/0) | [+0.080, +0.166] | +0.159 [+0.089, +0.230] | −0.121 | −7.1 | −0.05 |
| C − B | +0.012 [−0.093, +0.117] (3/2) | [−0.025, +0.048] | +0.016 | −0.012 | −0.7 | +0.06 |

- **Confirmation set (episodes 31–200):** C − A +0.127 [+0.069, +0.185] (5/0); B − A +0.120
  [+0.065, +0.175] (5/0); C − B +0.007.

**Per seed, H = 1 success difference** (mean [layout-cluster bootstrap 95%]):

| pair | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| C − A | +0.145 [+0.062, +0.229] | +0.070 [−0.070, +0.207] | +0.185 [+0.118, +0.263] | +0.185 [+0.093, +0.269] | +0.080 [+0.022, +0.146] |
| B − A | +0.085 [+0.010, +0.161] | +0.155 [−0.018, +0.313] | +0.065 [+0.005, +0.135] | +0.160 [+0.090, +0.242] | +0.140 [+0.086, +0.204] |
| C − B | +0.060 | −0.085 [−0.169, −0.013] | +0.120 [+0.050, +0.198] | +0.025 | −0.060 |

- C − A and B − A are positive in every seed. C − B changes sign across seeds, so neither head
  dominates.

**Levels:**

| H | success A / B / C | timeout A / B / C | steps to goal of successes A / B / C |
|---|---|---|---|
| 1 | 0.145 / 0.266 / 0.278 | 0.855 / 0.734 / 0.722 | 4.6 / 6.0 / 6.0 |
| 4 | 0.198 / 0.307 / 0.324 | 0.802 / 0.693 / 0.676 | 5.6 / 5.8 / 6.0 |
| 8 | 0.129 / 0.341 / 0.349 | 0.871 / 0.659 / 0.651 | 4.5 / 5.9 / 5.9 |

- **Steps to goal:** on episodes both heads solve, there is no difference (−0.04). The higher
  steps-to-goal of B and C among successes means they solve episodes that start farther from the
  goal (a selection effect).

**Oscillation:**
- **Success and cycles coincide:** success is 0.000 given a persistent cycle and 1.000 without
  one, for every head and horizon.
- **Revisits:** 100% of revisits start a cycle.
- **Onset:** the median cycle onset is step 1–2 (IQR 0–4) for every head. Failing episodes are
  trapped almost immediately; the median episode visits only 4–5 unique states.
- **Cycle types (pooled over seeds):**

  | H | head | cycles | period 1 (forward into a wall) | period 2 (left/right in place) | other |
  |---|---|---|---|---|---|
  | 1 | A | 855 | 331 | 502 | 22 |
  | 1 | B | 734 | 265 | 455 | 14 |
  | 1 | C | 722 | 294 | 400 | 28 |
  | 8 | A | 871 | 320 | 513 | 38 |
  | 8 | C | 651 | 288 | 337 | 26 |

  - The heads reduce mostly the **turning** cycles: 502 → 400 at H = 1, 513 → 337 at H = 8.
  - Wall-bumping cycles fall less: 331 → 294, 320 → 288.

**Matched episodes and first divergence** (sum over 5 seeds × 200 episodes):

| H | pair | X wins / A wins / both / neither | identical trajectories | X wins: X optimal / A optimal at divergence | A's cycle ≤ 2 steps after divergence | A wins: A optimal / X optimal |
|---|---|---|---|---|---|---|
| 1 | C vs A | 174 / 41 / 104 / 681 | 206 | 0.91 / 0.10 | 0.84 | 0.85 / 0.15 |
| 1 | B vs A | 169 / 48 / 97 / 686 | 177 | 0.95 / 0.14 | 0.87 | 0.94 / 0.10 |
| 8 | C vs A | 234 / 14 / 115 / 637 | 275 | 0.91 / 0.14 | 0.78 | 1.00 / 0.07 |

- **Discordant episodes are mostly gains for the new heads** (174 vs 41 at H = 1).
- **At the divergence the winner almost always chose a Q\*-optimal action and the loser a
  suboptimal one,** in both directions.
- **Most episodes are not rescued:** 681 of 1,000 fail under both heads at H = 1.
- Representative cases, with the planner's first-action values, are in
  `docs/closed_loop_eval_matched_episodes.md`.

## Interpretation

- **Does the larger evaluation confirm the gain?** Yes, at H = 1. The gain holds on the confirmation
  set, in every seed, and under both interval methods. Its size (+0.13) matches the earlier
  30-episode estimate.
- **Does C outperform A and B?** C outperforms A. It does **not** outperform B in closed loop
  (+0.012, sign varies by seed). The true-latent preservation that distinguished C at fixed
  states does not matter for the deployed planner, which never scores true successor latents.
- **Consistent across seeds?** At H = 1, yes (5/5 for C − A and B − A). At H = 4 and 8, 4/5.
- **Do oscillation frequency and duration change?** Yes: fewer episodes end in a cycle (−0.13),
  and less time is spent in one (−7.8 steps). Onset and period distributions are unchanged:
  episodes that do get trapped are trapped just as early.
- **Do the gains persist at H = 4 and 8?** In direction and size, yes (H = 8: +0.22). They are
  less consistent across seeds. One seed shows no gain at H = 8 and another a small loss at
  H = 4. B and C were trained on one-step predictions only.
- **Does the evidence support the mechanism?**
  - **Partly, descriptively.** The gain arises at the first decision where the heads differ. At
    that state the winning head picks a Q\*-optimal action, and the losing head's trajectory
    enters a cycle within 2 steps.
  - "Fewer cycles cause higher success" is **not** a separate finding. With a deterministic,
    memoryless policy, failure and entering a cycle are the same event (verified: 100%).
  - What the data do show is *where* the improvement acts: at the few early decisions, mostly
    turning choices, where A's value ranking on predicted latents sends the agent into a
    two-state turning loop.

## Limitations and uncertainty

- **Absolute performance stays low** (success ≤ 0.35; the fully privileged reference reaches
  0.97). About two thirds of episodes still fail under every head.
- **Determinism:** environment, dynamics and planner are deterministic, so each (seed, head,
  start) has exactly one outcome. The randomness is in the training seeds (5) and the choice of
  start states. Intervals over 5 seeds are wide at H = 4 and 8.
- **Layouts repeat** (63 layouts, up to 17 episodes each). The layout bootstrap accounts for that
  within the seeds. The hierarchical intervals condition on these 5 trained models and are
  therefore narrower than the seed-level t-intervals.
- **Overlap:** the first 30 episodes were analysed before. The confirmation set (170 episodes)
  reproduces the result.
- **Multiple comparisons:** only C − A success at H = 1 is confirmatory. All other contrasts,
  horizons and oscillation statistics are descriptive.
- **Wall-bumping cycles** (forward into a wall, period 1) are barely reduced. *Hypothesis:* the
  dynamics model does not predict that a blocked forward leaves the latent unchanged, so the
  planner scores the bump as progress. That would be a dynamics or termination issue, not a value
  issue, and it was not tested here.
- **Scope:** top-down only; one dynamics model (`current_K4`); privileged labels for training the
  heads.
