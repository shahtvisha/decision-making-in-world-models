# Cross-environment synthesis (MiniGrid ↔ Memory Maze)

**Central question:** does decision-level error in a learned visual world model explain sequential-planning failures
better than conventional prediction metrics, and when do prediction errors alter action rankings, regret and
closed-loop outcomes?

## What replicates (qualitatively; never pooled)

1. **Prediction quality is not sufficient for decision quality.**
   - *MiniGrid:* conditions A, B, C, D and D-true share identical dynamics and prediction metrics (pose accuracy 0.239
     at depth 8), yet H = 8 success ranges 0.129–0.358. Better blocked-move decoding (V1 / V2) did not improve
     closed loop.
   - *Memory Maze:* the model beats trivial prediction baselines by about 3×, yet H = 1 fixed-state decisions are at
     random-level regret, and no value model passes the competence gate.
2. **The value side limits decisions.**
   - *MiniGrid:* fixing the value at the believed state recovers 0.96 optimal first actions vs 0.38 for fixing the
     input; head B / C value training gives +0.13 success.
   - *Memory Maze:* κ_P ≤ 0.24 for all 7 value models; coverage, capacity and exposure do not explain it.
3. **Dynamics errors become decision errors at specific transition types.**
   - *MiniGrid:* blocked moves, and accumulated drift at H ≥ 4.
   - *Memory Maze:* rare wall-contact / escape states (44 flips at 3 anchors; exploratory).
   - In both, the *mechanism class* (decision-relevant errors are concentrated, not uniform) is similar. The specific
     transitions differ.

## What is environment- or planner-specific

- **The effect of exact dynamics on closed-loop outcomes has opposite signs:**
  - MiniGrid with exhaustive search: R-all ≫ learned (H = 8 success 0.856 vs 0.129);
  - Memory Maze with random shooting: no difference at H = 1 (floor), and **worse** at H = 4 (−0.95 targets per
    episode).
  - The difference is plausibly due to the **planner** (exhaustive vs 48 random candidates), the **reference
    quality** (exact Q\* vs Q_R1), and **value competence** (MiniGrid heads ranked well under true latents;
    Memory Maze V0 did not).
  - **These are confounded:** the two settings differ in all three at once. The sign reversal is a finding about the
    tested configurations, **not** about environments.
- **Horizon:** MiniGrid shows horizon-growing penalties and an exploitation gap. Memory Maze cannot test horizon
  (candidate-limited).
- **H = 1 vs H = 4 in Memory Maze is not a clean horizon interaction.** H = 1 is at a floor (noop trap in both
  conditions), and H = 4 uses a different, candidate-limited planner. Do not present H1 vs H4 as a horizon effect.

## What is not comparable

- **Regret scales:** exact Q\* vs the R1-continuation reference; step-capped regret in Memory Maze.
- **Value-head families, labels and training data.**
- **Closed-loop metrics:** success rate vs targets per episode.
- **Partial-observability claims:** the egocentric MiniGrid experiments use separate models and privileged
  references. The Memory Maze memory results are descriptive and the gate failed.

## Integrated reading

Across two quite different settings, **prediction metrics alone did not determine decision quality.** Whether
prediction errors matter depended on:
- the value function's ability to rank outcomes;
- the planner's candidate generation;
- the specific transitions where errors occur.

The most decision-relevant evidence comes from interventions that hold one component fixed and change another:
- MiniGrid value-head swaps under fixed dynamics;
- learned-vs-exact dynamics swaps under fixed value / planner in both environments.

These interventions show that **the same prediction-quality change can help (MiniGrid exhaustive), do nothing (MM
H = 1) or hurt (MM H = 4) closed-loop outcomes.** That is the core empirical case that decision-level evaluation is
necessary. Its weakness is that the cases differ in several components simultaneously.
