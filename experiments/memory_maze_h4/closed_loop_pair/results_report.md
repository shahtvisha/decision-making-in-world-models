# H = 4 paired closed loop: learned vs perfect next-state dynamics. RESULTS (2026-12-01, 21:10 EST)

**Order of reporting:** the execution and pairing audit (`execution_audit.md`, `execution_pairing_audit.json`) passed
**before** this analysis was run.
- The analysis is the pre-registered `analyze_h4cl.py`. Its sha256 (29678f50…) was recorded before any result and
  verified before running. No exclusions; no changes.
- **Development evidence:** 20 development mazes × 2 of the 5 pilot seeds; frozen V0 random-shooting planner.
- **Raw records:** `episodes/` (80 logs), `results.json`, `sacct_L.txt`, `sacct_rerun_P.txt`,
  `sacct_failed_P_260287.txt`.

## Primary outcome: targets per episode (40 pairs; D = perfect − learned)

| | Learned (L) | Perfect (P) | D |
|---|---|---|---|
| Mean targets per episode | **2.075** | **1.125** | **−0.950** |
| Maze-cluster 95% bootstrap (20 mazes, 10,000 draws) | | | **[−1.475, −0.325]** |
| Seed-level t (5 seed means of 8 pairs) | | | [−1.804, −0.096]; per seed +0.13, −1.75, −0.88, −1.00, −1.25 |
| Paired distribution | | | D < 0 in 27 / 40 pairs, 0 in 11, > 0 in 2 (values: −6, −3 ×4, −2 ×6, −1 ×16, 0 ×11, +1, +7) |
| Per maze | | | negative mean in 15 / 20 mazes; 0 in 4; positive in 1 (10200: +3.5) |
| Zero-target episodes | 8 / 40 | 15 / 40 | |

**Pre-registered reading** (the interval lies entirely below 0): **with this frozen planner, learned dynamics
increases closed-loop target collection relative to perfect (true rendered) next-state latents.** Perfect dynamics
lowered it by about 0.95 targets per episode (about 46%).

## Secondary outcomes (exploratory; Holm-adjusted)

| Metric | L | P | D [maze-cluster 95%] | Holm p |
|---|---|---|---|---|
| Time to first target (steps) | 407.3 | 608.3 | **+201 [+51, +352]** | 0.034 |
| Contact events (≥ 5 stuck steps) | 3.70 | 0.10 | **−3.6 [−6.1, −1.4]** | about 0 |
| Contact-stuck steps | 66.6 | 36.6 | −30.0 [−73.5, +8.1] | 0.42 |
| Motionless steps | 159.8 | 176.3 | +16.5 [−49.9, +87.6] | 1.0 |
| Noop share | 0.260 | 0.277 | +0.017 [−0.042, +0.100] | 1.0 |

- **Trajectory divergence:** the paired executed actions first differ at step 0 or 1 in most pairs (median 0;
  maximum 3; no pair stays identical).
- **Mediation:** in perfect episodes, the counterfactual learned choice differs from the executed perfect choice at
  80% of steps (83% at contact-stuck steps, 80% elsewhere).
- **Descriptive (not pre-registered):** action shares are similar. L: noop 0.26, forward 0.15, turns 0.19 / 0.18,
  forward-turns 0.11 / 0.11. P: 0.28, 0.13, 0.18 / 0.17, 0.12 / 0.12.

## What this establishes, and what it does not

**Established** (development; this frozen V0 random-shooting planner at H = 4; 20 mazes × 2 seeds):
- Replacing the learned model's predicted latents with the encoded **true** future observations, with everything
  else identical (candidate stream, objective, value, hit head, initial state), **reduces** closed-loop task
  performance by about 0.95 targets per episode.
- The perfect-dynamics agent takes longer to first reach a target. It wedges against walls far less often, so the
  learned agent's extra contact events do not cost it targets overall.
- Decisions differ from the first steps, and at 80% of steps.

**Not established:**
- that prediction errors are harmless, or that worse predictions are beneficial in general;
- *why* true successors hurt here;
- anything for a competent planner, other value functions, H = 8, or fresh confirmation (this is development
  evidence on development mazes).

**Hypotheses for the mechanism** (untested; listed so they can be tested, not claimed):
1. **Winner's curse:** the planner takes a max over 8 candidates per first action of J, whose leaf term is V0's
   estimate. True rendered futures are more diverse than the learned model's smoothed predictions, so V0's
   (substantial; R² ≈ 0.4) errors are spread over a wider set of leaves, and the max selects overestimated
   candidates more often. Learned predictions regress toward typical latents and damp this.
2. **Value-input distribution:** V0 was trained on true latents of *behaviour* states. True frames after random
   4-step continuations (e.g. facing walls) may be off its training distribution, while learned predictions stay
   nearer the latent manifold it saw.
3. **Hit-head calibration on true future latents** vs on predicted ones.

**Limitations (unchanged from the proposal):**
- the candidate set fails G-cand at H = 4, so the planner is not competent;
- precision about ±0.5–0.6 targets (the observed effect, −0.95, is larger);
- development mazes only;
- a disclosed small leak (post-hit rendered frames show the next target's border, weighted by about (1 − p_hit) ≈ 0).

**Relation to the research question** ("do better predictions lead to better decisions?"):
- In this pipeline, **better (exact) predictions led to worse closed-loop decisions.**
- The planner's value side interacts with the prediction source so strongly that prediction accuracy is not a
  monotone predictor of decision quality.
- This sharpens the earlier masking finding, but it remains development evidence for one planner. The hypotheses
  above are the next things to test.

## Compute

- **Experiment:** learned 260288, 2.6 allocated CPU-h; perfect rerun 260442, 336.9 allocated CPU-h. Total
  **339.5**, against the corrected estimate of about 350.
- **Failed attempt 260287:** 35.7 CPU-h, excluded and reported separately.
- **Wall:** perfect rerun 19:58:57 → 21:01:09 (62 min; second wave waited about 32 min behind the 28-job limit).
