# Local value ranking: results

**Result: negative for planning.**
- The ranking term improves consecutive-pair ranking, and sibling ranking
  on expert states.
- It does **not** improve sibling ranking on planner-visited states, the
  decisions taken there, or closed-loop performance.
- The pre-registered success criterion is not met.

Spec: `docs/value_ranking_spec.md`. Per-seed tables: `docs/value_ranking_tables.md`.
Figures: `docs/value_ranking_figures/*.svg`. Raw outputs (git-ignored): `outputs/value_ranking/`.

## Methodology

- **Conditions:**
  - **A′**, the primary baseline: the value head retrained with the
    existing regression objective (λ = 0).
  - **B:** the same, with an added RankNet pairwise term on consecutive
    expert states (λ = 0.003).
  - A′ and B share the initialization, batch order, data and early-stopping rule.
  - The original core-suite head is shown **for reference only**: its
    initialization RNG state cannot be reproduced.
- **Held fixed:** encoder, termination head, dynamics (`current_K4`),
  planner, task and splits. Only the value head differs.
- **λ:** selected before any test evaluation, by the pre-registered rule
  on validation data only (consecutive-pair accuracy, under a 10% MSE
  limit). It was then frozen.

  | λ | val pair acc | val MSE |
  |---|---|---|
  | 0 | 0.634 | 0.00366 |
  | 0.001 | 0.652 | 0.00346 |
  | **0.003** | **0.678** | **0.00371** |
  | 0.01 | 0.691 | 0.00412 (over the limit) |
  | 0.03 | 0.701 | 0.00479 |
  | 0.1 | 0.709 | 0.00584 |

- **Fixed-state evaluation** (identical states, candidates and layouts for every head):
  - expert validation states (1,121; used for early stopping and λ selection, so mildly optimistic);
  - expert **test** states (1,220; never used for any decision);
  - the unique states the **original** agent visited at H = 1 / 4 / 8
    (about 100–130 per seed; test-split episodes). Neither compared head
    generated these states.
  - With single-frame dynamics the plan at a state depends only on that
    state, so A′ and B are compared on the same predicted latents,
    termination predictions and candidate sets.
- **Closed loop:** the same 30 held-out episodes for each head, at
  H = 1 / 4 / 8. The trajectories differ by head, so this is a separate
  outcome.
- **Statistics:**
  - B − A′ is computed within each seed, then summarized as mean [95%
    Student-t CI] over the 5 seeds, with the sign count across seeds.
  - States, pairs and episodes are never treated as replications.
  - Tests are uncorrected; there are many outcomes, so isolated p ≈ 0.05
    values are not claims.

## Implementation and validation

- **Equivalence.** λ = 0 reproduces the existing value-training arithmetic
  bit-for-bit, given the same initialization (unit test).
- **Fixed-state planner.** At every visited state, in all seeds and
  horizons, the original head reproduces **100%** of the original agent's
  logged actions. So the fixed-state planner equals the deployed one.
- **Data checks:**
  - stored features equal the encodings of the replayed states (≤ 1e-4);
  - stored labels equal V\* (≤ 1e-6);
  - closed-loop runs pass the encoder-consistency and score-recompute checks.
- **Reproducibility:** an identical re-run reproduces every output bitwise (section below).
- **Tests:** pair construction, target order, ties, loss behaviour,
  the selection rule, sibling and consecutive metrics. Full suite passes.

## Results: each outcome reported separately

All values are B − A′, mean [95% CI] over seeds, with signs (+/−) across the 5 seeds.

### 1. Value prediction (secondary)

| | A′ | B | B − A′ |
|---|---|---|---|
| RMSE, expert test | 0.0575 | 0.0564 | −0.0010 [−0.0061, +0.0040] (3/2) |
| bias, expert test | +0.0005 | −0.0025 | −0.0031 [−0.0063, +0.0001] (1/4) |
| calibration slope, expert test | 0.733 | 0.740 | +0.008 [−0.041, +0.056] |
| RMSE, expert val | 0.0602 | 0.0606 | +0.0004 [−0.0001, +0.0008] (5/0) |

The ranking term does not change accuracy or calibration. The compression
found in the diagnostics (slope about 0.7) remains.

### 2. Consecutive expert-pair ranking (secondary; the trained quantity)

| | A′ | B | B − A′ |
|---|---|---|---|
| validation (used for λ selection) | 0.634 | 0.678 | +0.045 [+0.032, +0.057] (5/0) |
| **test** | 0.641 | 0.661 | +0.020 [−0.002, +0.042] (5/0) |

On held-out test pairs the improvement is half the validation gain. It is
positive in all seeds, but its interval touches 0.

### 3. Sibling (action-successor) ranking (primary)

| state set | A′ | B | B − A′ |
|---|---|---|---|
| expert test, \|Δd\| = 1 | 0.657 | 0.690 | **+0.033 [+0.004, +0.063] (5/0)** |
| expert test, all pairs | 0.694 | 0.709 | +0.015 [−0.006, +0.036] (4/1) |
| expert val, \|Δd\| = 1 | 0.678 | 0.699 | +0.021 [+0.000, +0.042] (5/0) |
| **visited H = 1, \|Δd\| = 1** | 0.566 | 0.585 | +0.019 [−0.037, +0.075] (3/2) |
| **visited H = 4, \|Δd\| = 1** | 0.594 | 0.595 | +0.001 [−0.038, +0.039] (2/3) |
| **visited H = 8, \|Δd\| = 1** | 0.642 | 0.622 | −0.020 [−0.071, +0.031] (1/3) |

- **Transfer from training pairs to siblings: yes, on expert states.**
  Parent → child supervision improves the ordering of one-step-apart
  siblings on held-out expert test states (+0.033, 5/5 seeds).
- **Transfer from expert states to planner-visited states: no.** On the
  visited states the differences are small, inconsistent in sign, and
  shrink with H (H = 8 is the opposite sign).

### 4. Decisions at fixed visited states (identical states and candidates)

| H | first action Q\*-optimal, B − A′ | regret, B − A′ | sequence top-1, B − A′ | exploitation gap, B − A′ |
|---|---|---|---|---|
| 1 | +0.012 [−0.033, +0.057] (2/3) | −0.0005 [−0.0024, +0.0014] | +0.012 | +0.0003 |
| 4 | −0.018 [−0.044, +0.008] (1/4) | +0.0005 [−0.0008, +0.0017] | +0.021 | +0.0012 |
| 8 | −0.012 [−0.033, +0.008] (1/3) | +0.0003 [−0.0005, +0.0012] | −0.024 | +0.0026 |

There is no improvement at any horizon. At H = 4 and 8 the point estimates
lean slightly negative, in most seeds, but the intervals include 0.

### 5. Closed-loop performance (same 30 episodes; trajectories differ by head)

| H | success A′ → B | B − A′ success | per-step regret, B − A′ | executed action optimal, B − A′ | exploitation gap, B − A′ | oscillation, B − A′ |
|---|---|---|---|---|---|---|
| 1 | 0.147 → 0.173 | +0.027 [−0.008, +0.061] (3/0) | −0.0001 [−0.0002, −0.0000] (0/5) | −0.007 | +0.001 | −0.005 |
| 4 | 0.167 → 0.147 | −0.020 [−0.106, +0.066] | +0.0001 | −0.033 [−0.066, +0.000] (0/5) | +0.001 | +0.009 |
| 8 | 0.193 → 0.187 | −0.007 [−0.052, +0.039] | −0.0000 | +0.003 | −0.005 | −0.003 |

- **Overall:** closed-loop performance is unchanged. Success stays near the
  random-policy level of about 0.15, and oscillation (about 94–97% of
  visits go to states seen 5 or more times) is unchanged.
- **H = 1:** per-step regret is lower in 5/5 seeds, but by 0.0001 against
  an action gap of about 0.02, which is negligible.
- **H = 4:** executed-action optimality is lower in 5/5 seeds (−0.033,
  interval touching 0).
- **Neither** H = 1 nor H = 4 is a reliable effect, given the number of
  outcomes tested.

## Answers to the questions posed

- **Ranking improves but action agreement does not.** Yes. Consecutive and
  expert-sibling ranking improve; first-action agreement does not.
- **Transfer from expert states to planner-visited states.** No. The +0.033
  sibling gain on expert test states does not appear on visited states.
  The diagnostics found visited states farther from the goal on average,
  where the head is most compressed, and the training pairs (expert
  segments) are concentrated near the goal. *That this explains the
  missing transfer is a hypothesis.*
- **H = 1 vs. H = 4/8.** The point estimates follow the expected order
  (H = 1 slightly positive, H = 4/8 slightly negative), but none is reliable.
- **Oscillation and failure.** Not reduced.
- **Cost to calibration or exploitation gap.** None detected: calibration,
  RMSE and the exploitation gap are unchanged.
- **The H ≥ 4 input-shift problem is not addressed by this experiment,**
  and no claim is made about it.

## Reproducibility

The whole evaluation was re-run identically into `outputs/value_ranking_rerun/`:
5 seeds × (fixed-state evaluation + closed loop for A′ and B at H = 1 / 4 / 8),
15 jobs, all exit 0, all closed-loop consistency checks passed (30/30).
The trained heads were not retrained; the re-run covers evaluation.

`python -m scripts.compare_reruns outputs/value_ranking outputs/value_ranking_rerun`
compared every `.npz` array (value predictions, successor values, per-state
decisions and regrets, per-step closed-loop records) and every number in the
JSON summaries (per-episode outcomes, metrics), with tolerance 1e-9:

| files | values compared | max \|diff\| | failures |
|---|---|---|---|
| 80 | 163,888,410 | **0.0** | 0 |

The outputs are bitwise identical (single-threaded CPU, seeded). This shows
the pipeline is deterministic. It is **not** an independent replication:
a second sample would require new training seeds, and λ stays frozen.
The comparison treats NaN as equal only when it occurs at the same position in both runs.

## Limitations

- **A single λ was tested.** A larger weight improves pair accuracy
  further (0.709 at λ = 0.1), but breaks the pre-registered MSE limit.
  *Not* testing a larger λ on test data was deliberate.
- **Scope:** top-down only, `current_K4` only, 5 seeds, 30 episodes, many uncorrected outcomes.
- **The visited-state set comes from the original agent.** It is neutral
  between A′ and B, but it is not the distribution either head would
  induce. The closed-loop outcomes cover that.
- **Pair coverage:** the ranking pairs come only from expert segments and
  are near the goal. Sibling supervision is not possible with the existing
  data, because non-executed successors were never observed.

## Recommendation for the next experiment

Local ranking from consecutive expert pairs is too indirect to reach the
states that matter. Two options, both needing approval:

1. **Branching data collection (most direct).** At states the
   current planner visits, also record the observation and return of
   **each** action's successor, i.e. execute all three actions from a
   snapshot and continue with the expert. Supervising sibling ranking (or
   an action-conditioned value) on that distribution then becomes possible.
   This changes the dataset, so it is a new phase.
2. **The deferred data-scaling experiment.** The A′ error on held-out
   expert states (RMSE about 0.058) is itself a generalization gap across
   layouts. If more expert layouts reduce it, both ranking and decisions
   should benefit, without changing the objective.

I recommend (1) if the question is specifically local ranking at
planner-visited states, and (2) if the question is whether the value head
is data-limited. The predicted-latent training arm (H ≥ 4) should wait
until one of these improves H = 1 decisions; until then, improving
robustness to input shift has little to act on.
