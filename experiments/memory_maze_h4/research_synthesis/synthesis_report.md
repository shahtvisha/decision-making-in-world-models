# Research synthesis: evidence audit and contribution assessment (2026-12-01, about 21:40 EST)

**Scope:**
- Read-only inspection of source code, logs, analysis scripts, reports and hashes. No runs, no modifications, no
  commits.
- Companion files: `evidence_matrix.md`, `claim_audit.md`, `cross_environment_synthesis.md`,
  `reviewer_objections.md`, `followup_experiment_assessment.md`. Source hashes: `source_sha256.txt`.

**Commands used:**
- `sha256sum` / `shasum -a 256` over 31 source artifacts.
- An independent recomputation of the H = 4 primary from the 80 raw episode logs: L 2.075, P 1.125, D −0.95; 27 / 11 /
  2 pairs. This matches `results.json`.
- A Spearman analysis of the MiniGrid cross-condition table (`docs/synthesis_table.md`; inline Python, no files
  written).
- `grep` of `world_model/planning/mpc.py`, confirming exhaustive enumeration in MiniGrid.

## 1. Research question (preserved)

Does decision-level error in a learned visual world model explain sequential-planning failures better than
conventional visual prediction metrics, and under what conditions do prediction errors alter action rankings, regret
and closed-loop outcomes?

## 2. H = 4 audit (verified at source)

**Primary:**
- Paired targets per episode, P − L = **−0.95, maze-cluster 95% [−1.475, −0.325]**; seed-t [−1.80, −0.10].
- 40 pairs (20 mazes × 2 of 5 seeds), 80 episodes.
- Pre-registered; analysis hash-verified; independently recomputed.

**Integrity** (`execution_pairing_audit.json`):
- each pair shares the same maze, seed and initial state;
- the candidate stream is identical at every step; first action = argmax of per-first-action maxima;
- the perfect condition renders from restored states with fingerprints unchanged at every step, encoded by the same
  encoder;
- the objective is audited (h = H_eff, terminal γ^{H_eff}).

**Closed-loop behaviour:**
- the perfect agent visits 19.9 vs 37.7 cells and travels 31 vs 68 grid units;
- action composition is the same; time to first target +201 steps; contact events −3.6.

**Fixed behaviour states (a proxy, not visited states):**
- equal realised quality of the selected candidate (0.703 vs 0.703);
- equal selection bias;
- equal ranking (ρ 0.17 vs 0.18);
- P is better on hit calibration;
- true leaves are in-distribution; learned leaves are atypically central.

**Categories:**
- exact: the closed-loop outcomes and trajectories;
- approximate proxy: the fixed-state components and the OOD reference;
- **unavailable:** the per-step candidate scores along the closed-loop trajectories.

**Equal candidate quality at behaviour states does *not* imply equal decisions at the states each agent visits.**

## 3–4. Claims

See `claim_audit.md` (12 claims) and `cross_environment_synthesis.md`.

**Supported (within setting):**
- **C1:** non-monotonicity exists.
- **C2:** the H = 4 reduction for this frozen planner.
- **C7:** decision metrics track closed-loop variation at fixed prediction quality (MiniGrid).
- **C8:** value incompetence in Memory Maze.
- **C9:** candidate inadequacy at H ≥ 4.

**Descriptive:**
- C4 (smoothing), C10 (contact-state flips), C11 (memory), C12 (observability).

**Not supported as general:** C5 (better prediction → better decisions).

**Not identifiable:**
- C3 (the state-distribution mechanism);
- C6 (generalisation across horizons, environments or planners).

## 5. Contribution assessment (candid)

**Most important empirical discovery:**
- In controlled within-state interventions, **the same improvement in prediction (exact futures) can help strongly
  (MiniGrid, exhaustive search), do nothing (Memory Maze H = 1, a value-induced floor) or hurt (Memory Maze H = 4,
  random shooting) closed-loop performance.**
- Complementarily, in MiniGrid, closed-loop success varied 2.8× at *identical* prediction quality, tracked by
  fixed-state decision regret.

**Non-obvious:**
- The sign reversal at H = 4: exact futures reduce targets by about 46% for a frozen planner whose per-state choices
  at behaviour states are as good as with learned predictions.
- The halving of coverage under exact futures.

**What prediction metrics miss** (supported in our settings):
- the value function's ability to rank outcomes;
- the planner's candidate adequacy;
- the concentration of decision-relevant errors in rare transitions (blocked moves, wall contact);
- closed-loop compounding.

**Strongest evidence that decision-level evaluation adds information:**
- MiniGrid conditions A, B, C, D and D-true: same dynamics, success 0.13–0.36, ordered by regret.
- Memory Maze: G-model passed (about 3× better than baselines) with random-level H = 1 decisions.
- Memory Maze H = 4: exact predictions with worse outcomes.

**Weakest link:**
- C2 is development-only;
- it is specific to a planner that fails its own adequacy and competence gates;
- and its mechanism is unidentified.

**Skeptical reviewer:** see `reviewer_objections.md`. The main objections:
- R1, the incompetent planner;
- R2, no confirmation;
- R6, novelty versus objective mismatch and value equivalence;
- R5, confounded cross-environment comparison.

**Workshop vs full conference:**
- **Workshop:** defensible now as a careful empirical case study. It would present decision-level evaluation, the
  dynamics-swap intervention design, the MiniGrid fixed-prediction-quality result, and the Memory Maze sign reversal
  scoped to its planner. All limitations would be stated.
- **Full conference:** **not ready.** It requires, at minimum:
  - (a) a fresh-maze confirmation of C2;
  - (b) evidence on planner dependence (one adequacy-improved or competent configuration, to address R1);
  - (c) a literature review establishing novelty relative to the objective-mismatch and value-equivalence work;
  - (d) ideally, a pre-specified comparison of the explanatory power of prediction vs decision metrics across more
    model variants.
- No conference-readiness claim is made without (c).

## 6–7. Follow-ups (`followup_experiment_assessment.md`)

- **Trajectory replay:** a well-defined, deterministic, about-70-CPU-h diagnostic. It is **mechanistic enrichment**,
  needed only if the paper claims C3.
- **H = 8:** **not recommended.** It is candidate-limited, and none of the conditions for an interpretable horizon
  comparison hold.

## Recommendation

**STOP new mechanism and horizon experiments, and write.** If a full-conference submission is the goal, the only
follow-up that materially strengthens the core claim is **one confirmatory replication of C2 on fresh mazes**:
identical frozen protocol, balanced seeds, about 350 allocated CPU-h, about 1 h wall.

**There is no fundamental evidence gap preventing a defensible *scoped* paper claim:**

> "Prediction accuracy and closed-loop decision quality need not be monotonically related. The sign and size of the
> effect of exact dynamics depend on the planner and value function, and decision-level metrics reveal this where
> prediction metrics cannot."

**There *is* a gap preventing any general claim** about world-model quality, horizons or partial observability.
