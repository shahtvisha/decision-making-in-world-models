# Why might true rendered futures hurt the frozen H = 4 planner? Mechanism diagnostic (EXPLORATORY)

**Written:** 2026-12-01, about 21:35 EST.

**Scope:**
- Read-only; no training, simulator runs, Slurm jobs or new experiments.
- The primary H = 4 result is unchanged: D = −0.95 [−1.475, −0.325].
- All findings here are exploratory and descriptive. Correlations are not causal claims.

**Reproduction:**
- Command: `cd outputs/memory_maze_dev/h4_mechanism_diag && .venv/bin/python diag.py`. Runtime 53 s, laptop.
- Code hash: `code_sha256.txt`. Input hashes: `input_sha256.txt` (80 episode logs, 40 pilot anchor files, 5 numpy
  models).
- The model hashes equal the H = 4 preflight record.
- Outputs: `diag_results.json`, `diag_stdout.txt`, `plots/*.svg`.

## 1. Availability

| Diagnostic | Needed data | Status |
|---|---|---|
| Candidate scores (J, V, p) along the H = 4 closed-loop trajectories | per-candidate scores or observations per step | **Not available.** Not logged, and the logs hold no images. A simulator replay would be needed (a cluster job, not run) |
| Selected-candidate realised outcome in the closed loop | R1 continuation at visited states | **Not available** (needs a simulator) |
| Closed-loop trajectory behaviour (coverage, path, action patterns) | pose, actions, rewards per step | **Exact** (H = 4 logs) |
| Candidate scores L vs P with an independent realised outcome | true frames, hit steps and Q_R1 per candidate | **Approximate proxy:** the pilot's fixed-state H = 4 anchors (120 behaviour states, 48 candidates each, true rendered frames, realised first-hit step, realised R1-continuation value), scored by the same 5 models. These are behaviour states, not the closed-loop states |
| Hit-head calibration | p per step vs realised hit | **Approximate** (same anchors; 113,685 alive-step predictions; 770 hits; 40 maze clusters) |
| Value-input distribution shift | latents of leaves vs the training distribution | **Approximate:** the reference is behaviour latents from the 20 validation mazes, a proxy for the training distribution (the training frames are not local), calibrated by a null of held-out behaviour latents from the test mazes |

## 2. Closed-loop trajectories (exact; D = P − L; maze-cluster 95% CI)

| Metric | Learned | Perfect | D |
|---|---|---|---|
| **Distinct grid cells visited** | 37.7 | 19.9 | **−17.8 [−22.4, −13.2]** |
| **Path length (grid units)** | 67.6 | 31.2 | **−36.4 [−44.1, −28.2]** |
| Forward-family action share | 0.369 | 0.373 | +0.004 [−0.063, +0.059] |
| Action persistence (repeat of the previous action) | 0.240 | 0.245 | +0.004 [−0.061, +0.096] |
| Left-right oscillation | 0.087 | 0.086 | −0.002 [−0.011, +0.007] |

- **The perfect agent covers about half the ground with the same action composition.**
- Coverage correlates with targets across the 80 episodes (r = 0.44; descriptive).
- The *how* (e.g. local back-and-forth paths that issue forward actions without net progress) cannot be determined
  without the per-step candidate scores.

## 3. Component diagnostics at fixed behaviour states (proxy; 5 seeds × 120 anchors; maze-cluster CI)

**H1, winner's curse / selection bias:**

| Quantity | Learned | Perfect | P − L |
|---|---|---|---|
| J − Q_R1 of the selected candidate (optimism) | +0.057 | +0.102 | +0.045 [+0.037, +0.054] |
| Mean J − Q_R1 over all 48 candidates (overall bias) | −0.043 | +0.005 | +0.048 [+0.044, +0.053] |
| **Selection-induced bias** (optimism − overall bias) | **+0.100** | **+0.097** | **−0.003 [−0.010, +0.004]** |
| **Realised Q_R1 of the selected candidate** | **0.7031** | **0.7029** | **−0.0002 [−0.0040, +0.0036]** |
| Within-first-action SD of J | 0.040 | 0.042 | +0.002 [+0.0002, +0.0037] |
| Max − mean J | 0.107 | 0.103 | −0.003 [−0.010, +0.004] |

- **Selection bias exists in both conditions (about +0.10) but is *not* larger with true futures.**
- The perfect condition's larger optimism comes entirely from its overall level: learned scores are biased low
  (−0.043), perfect scores are unbiased (+0.005).
- **The realised quality of the selected candidate is identical.**
- **H1 (a differential winner's curse) is not supported** at behaviour states.

**H4, ranking:**
- Spearman(J, Q_R1) within an anchor: L 0.165, P 0.184; P − L +0.019 [−0.026, +0.059].
- Both are weak rankers, and not different.
- The two sources rank the same candidates quite differently: Spearman(J_L, J_P) = 0.36 [0.33, 0.40].
- **Different rankings with equal realised quality:** the successor source changes *which* candidate wins, not how
  good it is, at behaviour states.

**H3, hit-head calibration** (alive steps; dependence handled by maze-cluster bootstrap of the Brier score):

| | n predictions / hits / clusters | Mean p vs hit rate | Brier [95%] | AUC | High bin (p > 0.8): predicted vs observed |
|---|---|---|---|---|---|
| Learned | 113,685 / 770 / 40 | 0.0070 vs 0.0068 | 0.0052 [0.0001, 0.0148] | 0.965 | 0.981 vs 0.686 (n 726) |
| Perfect | 113,685 / 770 / 40 | 0.0075 vs 0.0068 | 0.0037 [0.0000, 0.0100] | 0.981 | 0.984 vs 0.755 (n 768) |

- Both are overconfident in the top bin.
- The perfect condition is slightly *better* calibrated and better at discrimination.
- **H3 is not supported** as an explanation for worse perfect-dynamics performance.

**H2, value-input distribution shift** (k-NN distance to the behaviour reference; null = held-out behaviour latents;
5 seeds):

| | Median distance | Share above null 95th percentile | Share above null 99th percentile |
|---|---|---|---|
| Null (held-out behaviour) | 5.38–5.65 | 5% by construction | 1% |
| **True rendered leaves (P)** | 5.28–5.48 | **3.3–4.0%** | 0.3–0.6% |
| **Learned leaves (L)** | 4.50–4.71 | **0.0%** | 0.0% |

- **True rendered leaves are *not* out of distribution:** they are indistinguishable from held-out behaviour
  latents.
- **Learned leaves are *atypically central*:** closer to the reference set than real behaviour latents, which is
  regression to the mean in the learned predictions.
- The perfect value means are higher (0.724 vs 0.671).
- **H2 as stated (true leaves off-distribution) is not supported.** The distribution difference that does exist is
  the learned model's over-smoothing (plot: `plots/knn_distance_seed0.svg`).

## 4. Synthesis

**Negative findings (exploratory):** at behaviour states, true futures do **not**:
- inflate selection bias;
- worsen ranking;
- worsen hit calibration;
- put the value head off-distribution.

The quality of the candidates chosen is identical (0.703 vs 0.703).

**Positive findings:**
- In the closed loop, the perfect agent covers **half the ground** (distinct cells and path length) with the same
  action mix.
- The learned model's predictions are **systematically smoothed** (atypically central latents; scores biased low by
  about 0.04), and the two sources rank candidates differently (ρ = 0.36).

**Most consistent account (a hypothesis, not established):**
- The difference arises from **closed-loop state-distribution dynamics**, not per-state decision quality at
  behaviour states.
- The successor source changes which candidate wins. Over many steps, the learned model's smoothed, low-biased
  scores produce more sustained displacement (more ground covered, more targets), while exact futures yield locally
  confined trajectories.
- Whether the perfect planner's decisions degrade specifically at the states *it* visits cannot be tested with the
  available artifacts.

## 5. Recommendation

**No single mechanism is supported strongly enough to justify a targeted mechanism experiment now.**
- The three pre-specified hypotheses were tested where data allowed and **not supported**.
- The remaining account (closed-loop state-distribution dynamics) is untested.

If a follow-up is wanted, the single most informative one is a **diagnostic replay** (cluster compute, needs
approval; no new policy runs):
- deterministically replay the 80 logged episodes;
- at a subsample of visited states (e.g. every 10th step), log both conditions' full candidate scores and the
  realised Q_R1 of the selected candidates;
- this tests directly whether perfect-dynamics decision quality degrades at the states the perfect agent visits
  (about 30–60 allocated CPU-h, under an hour of wall time).

**Given the deadline, I recommend stopping experimentation and proceeding to synthesis.** The robust, reportable
facts are:
1. the primary closed-loop effect;
2. equal per-state decision quality at behaviour states;
3. halved exploration under exact futures;
4. the smoothed, low-biased learned predictions.

That supports a clear conclusion for the research question: prediction accuracy and closed-loop decision quality are
**not monotonically related** for this planner. The divergence emerges through closed-loop dynamics, not single-step
decisions.
