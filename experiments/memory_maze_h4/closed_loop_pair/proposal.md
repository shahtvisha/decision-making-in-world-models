# Proposal: paired closed-loop H = 4, learned vs perfect dynamics (NOT launched; awaiting approval)

- **Written:** 2026-12-01, about 19:35 EST.
- **Status:** no compute submitted; no benchmark run. Basis: code inspection and existing records only.
- **Evidence status:** development, not confirmatory.

## 1. Setup (verified by reading code and existing records)

| Component | Exact specification |
|---|---|
| Checkpoints | Pilot seeds 0–4: `~/wm/xenv/models/seed{s}/model_np.npz` (numpy export of encoder, dynamics, hit head, V0 value), hashes already in `dev3/h1cl/sha256_at_preflight.txt`; parity vs torch checked at every load (≤ 2e-4) |
| Planner | `mm_closed_loop.py` configuration, unchanged. At each step: 48 candidates = 8 random 4-step sequences per first action; candidate RNG `default_rng([maze, 4])`, consumed at the same rate every step (48 × 3 integers) → **identical candidate sets at every step in both conditions** (common random numbers), independent of trajectory and training seed |
| Objective | `NPModel.objective` (TaskObjective H = 4): J(c) = Σ_k γ^k alive_k p_k γ + γ⁴ alive_4 V(leaf). p_k from the hit head on (latent before step k, action k) |
| First-action rule | fav(a) = max J over that first action's candidates; argmax, lowest id on ties; identical in both conditions |
| Action set / episode | 6 discrete actions; maze-seed reset; 1,000 steps; the environment's own reward |
| **Learned (L)** | latents along each candidate: dyn rolled out from z_t (as in the pilot) |
| **Perfect (P)** | for each candidate: restore the real simulator state, `env.step` its 4 actions (the agent's own rendered observation, border included), encode each frame with the same encoder; restore the state before the real step. The hit head then sees true latents at k ≥ 1 (the same definition as the fixed-state "perfect" condition) |
| Only difference | the source of the latents fed to the same objective (one switch, as in the H = 1 driver) |

**Privileged-information review:**
- P uses only true future observations, which is the privileged reference condition by design.
- Pose is logged for evaluation only.
- **Known leak, disclosed:** if a candidate hits the target before step 4, the rendered later frames show the *next*
  target's border (its identity is drawn by the environment RNG, which is restored per candidate). Those frames
  enter p_k and V(leaf) weighted by the survival product (1 − p), which is about 0 once the hit head detects the hit.
  This is the same convention as the fixed-state A1 rule. It is not masked, so the definition stays consistent.

**Correctness hazard (must be fixed and tested before launch):**
- For real steps t ≥ 997, rendering 4 candidate steps passes the 1,000-step limit. composer's `env.step` then
  returns LAST and, on the next call, **resets the episode**, which regenerates the maze and could corrupt the real
  episode.
- **Proposed guard:** stop a candidate's rendering at the LAST time step and repeat that frame for the remaining
  steps. This affects at most the final 3 decisions, a negligible and disclosed asymmetry.
- **Preflight test:** before and after rendering at t = 997–999, the model / layout hash and the internal
  fingerprint are unchanged, and the L-render actions equal the L-no-render actions.

## 2. Is H = 4 worth testing?

- **There is no floor.** Pilot learned H = 4: 1.82 targets per episode (SD 1.43; 23% of episodes with 0); median noop
  share 0.26. H = 1 had 0.025 and 0.999.
- **Can perfect dynamics be evaluated faithfully with the existing implementation?** Yes, by extending the validated
  H = 1 driver: the same restore-render pattern (bitwise successor equality was verified in D1b and in the H = 1
  preflight), applied to 4-step candidates, plus the end-of-episode guard.
- **The candidate-adequacy failure limits interpretation, and is not ignored.**
  - At H = 4 the ideal-head ceiling removes only about 35% of random first-action regret (N = 8: C0 / rand 0.72).
  - So **neither condition is a competent planner**; random shooting with V0 is noisy.
  - What this experiment can identify is narrower: **for this frozen random-shooting V0 planner, does replacing
    learned latents with true ones change closed-loop task performance?**
  - A null result may mean that candidate and value noise mask the dynamics error. **It is not evidence of
    harmlessness.**
  - A positive result shows prediction errors degrading the outcomes of *this* planner. It does not show the effect
    for a competent planner, or optimality.

## 3. Resource estimate (no benchmarks; from measured E5 costs)

**Per-render cost:**
- The H = 1 perfect episode took 400 s, the H = 1 learned no-render episode 52 s, with 6 renders per step × 1,000
  steps.
- So about **0.058 s per rendered step**, including restore and numpy encoding.

**H = 4 perfect episode:**
- 48 candidates × 4 rendered steps = 192 renders per real step, so about 11.1 s per step.
- That gives **about 3.1 h per episode** (realistic range 2.5–4 h on E5; single-threaded; node-to-node variance
  about ±30%).

**H = 4 learned episode:** about 45 s (no rendering needed).

**The earlier "2–6 h per episode" vs "3–6 h wall" discrepancy:**
- The first range was a pre-measurement guess *per episode*.
- Episodes are independent and run as **one job each, in parallel**, so wall time ≈ the slowest single episode plus
  queueing, not the sum.

**Plan:**

| Item | Estimate |
|---|---|
| 40 P episodes | 40 × 3.1 h × 2 allocated CPUs ≈ **250 allocated CPU-h** (range 200–320) |
| 40 L episodes | about 1 CPU-h |
| Mediation | logged **in P episodes only** (the learned choice there is free). Counterfactual P-choices in L episodes would need the same 192 renders per step: +250 CPU-h. Not proposed. The first divergence step comes from the paired action sequences instead |
| Concurrency | 80 jobs; E5 currently about 460 / 480 threads idle, so all can run at once |
| Memory | about 4 GB per job (same as H = 1) |
| Wall | about 3–4 h for P (L about 1 min); + about 20 min analysis |
| Time limit | 6 h per job |
| Retry cost | a P failure late in an episode loses up to about 4 h |
| Preflight (needs approval) | about 25 min wall, about 1 CPU-h (§5) |

**Deadline fit:**
- If preflight starts by about 20:00 and the main run by about 20:30, results arrive by about 00:00–00:45.
- That leaves one partial retry window before about 02:00. **There is no room for a full retry after about 22:00.**

## 4. Smallest defensible design

**Schedule:**
- 20 mazes (10200–10219) × 2 seeds = **40 pairs** (80 episodes).
- Maze i (0–19) gets seeds i mod 5 and (i + 2) mod 5, so **each seed appears in exactly 8 pairs**.
- Every pair shares the initial state (maze-seed reset, hash logged) and the candidate stream.

| Maze | Seeds | Maze | Seeds |
|---|---|---|---|
| 10200 | 0, 2 | 10210 | 0, 2 |
| 10201 | 1, 3 | 10211 | 1, 3 |
| 10202 | 2, 4 | 10212 | 2, 4 |
| 10203 | 3, 0 | 10213 | 3, 0 |
| 10204 | 4, 1 | 10214 | 4, 1 |
| 10205 | 0, 2 | 10215 | 0, 2 |
| 10206 | 1, 3 | 10216 | 1, 3 |
| 10207 | 2, 4 | 10217 | 2, 4 |
| 10208 | 3, 0 | 10218 | 3, 0 |
| 10209 | 4, 1 | 10219 | 4, 1 |

(10215 and 10219 contain catastrophic fixed-state anchors from the diagnostic. This is noted; no reselection.)

**Outcomes:**
- **Primary:** D = targets(P) − targets(L) per pair.
- **Secondary:** noop share; motionless steps; contact-stuck events (pose-based, frozen H = 1 definitions); time to
  first target; **first divergence step** (the first step where paired executed actions differ); in P episodes, the
  rate of disagreement with the counterfactual learned choice.

## 5. Preflight checklist (to run after approval; about 25 min)

1. The new driver (H = 4 extension of `mm_cl_h1pair.py`, with the end-of-episode guard), L no-render, full episode
   (seed 0, maze 10200): its action counts and targets **must equal** the pilot `closed/seed0_H4_10200.json` exactly.
   This shows the planner configuration and candidate RNG are reproduced.
2. L with rendering ON for steps 0–99 and 990–999 (fast-forward unrendered in between): actions identical to the
   no-render run. Physics, layout and model hashes are unchanged across rendering at t ≥ 997, and no reset occurs.
3. Code check: one switch selects which latents are scored; candidate arrays are identical across conditions (logged
   hash per step).
4. Hashes of all checkpoints, the code and this plan recorded.

**Stop if any check fails.**

## 6. Analysis plan (frozen with approval)

- **Unit:** the pair.
- **Primary estimate:** mean D, with a maze-cluster bootstrap 95% interval (20 mazes, both pairs kept together;
  10,000 draws). The seed-level t interval (5 seed means of 8 pairs) is reported separately.
- **Also reported:** per-maze and per-seed tables, the full distribution of D, and the sign counts.
- **Reading:** "learned dynamics reduces closed-loop target collection" only if the interval lies entirely above 0.
  Otherwise "no detectable difference" (not harmlessness).
- **Expected precision:**
  - pilot within-maze SD 1.38 and maze SD 0.73; paired-difference SD assumed about 1.5–2.0, since trajectories
    decorrelate after divergence;
  - **95% half-width about ±0.5–0.6 targets.** Only effects of about ≥ 0.6 targets per episode (about one-third of
    the learned agent's level) are detectable;
  - resolving about 0.3 would need about 4× the pairs, which is not feasible before your deadline.
- **Secondaries:** the same paired bootstrap, Holm-adjusted, labelled exploratory.
- **Mediation:** the distribution of the first divergence step, plus the P-episode disagreement rate at contact-stuck
  vs other steps.

## 7. Recommendation: **CONDITIONAL GO**

Conditions:
1. The guard is implemented and preflight checks 1–3 pass.
2. The main run is launched by about 20:30 for deadline margin.
3. You accept the limited precision (it detects only large effects, ≳ 0.6 targets per episode) and the narrowed
   interpretation (a random-shooting V0 planner that is candidate-limited).

**Choose NO-GO** if a null result at this precision would not change a decision, or if the about-4 h unretryable wall
time is too close to your deadline. In that case the H = 1 result stands as the closed-loop evidence: step-level
decision changes without outcome changes, because the planner is degenerate.
