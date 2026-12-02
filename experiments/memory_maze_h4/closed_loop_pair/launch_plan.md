# H = 4 paired closed loop: terminal handling, preflight results, launch schedule (NOT launched)

- **Written:** 2026-12-01, 19:40 EST.
- **Main jobs:** not submitted; awaiting your explicit approval.
- **Evidence status:** development only.

## 1. Terminal handling (final; implemented in `mm_cl_h4pair.py`)

**Rule:** H_eff = min(4, 1000 − t), where t is the 0-based real step. It is identical in both conditions:
- **learned:** roll the dynamics H_eff times;
- **perfect:** render H_eff environment steps per candidate from a restored copy of the real state.

**Objective:**
- The objective is `NPModel.objective` on the first H_eff columns: the same TaskObjective, with hit terms for the
  H_eff executable steps and V at the last executable latent.
- **There are no imagined positions after termination**, so no masking or padding asymmetry exists.
- Candidates are always drawn at full length, so the RNG stream equals the pilot's, and are then truncated.

**Effect:** only the last 3 decisions (t = 997, 998, 999, with H_eff = 3, 2, 1) differ from the pilot planner, which
rolled the learned model past the end. At t = 996, the 4th rendered step is the final step: it returns LAST and does
not reset (asserted).

**Safety:** after every candidate evaluation, the internal and derived simulator fingerprints, the model / maze hash
and the reset flag must equal their pre-evaluation values. Otherwise the run aborts.

## 2. Preflight results (seed 0, maze 10200; jobs 260113–260118, all COMPLETED; `pre/preflight_checks.json`)

| Check | Result |
|---|---|
| PF1: learned, no truncation, reproduces the pilot `seed0_H4_10200` (counts, targets) | **PASS** |
| PF2: truncated = PF1 for all t < 997 (only the last 3 actions differ: [0, 1, 1] → [2, 5, 3]) | **PASS** |
| H_eff at t = 995–999 = 4, 4, 3, 2, 1 in all truncated runs | **PASS** |
| Candidate-stream hash identical per step across all runs | **PASS** |
| PF3: rendering on (110 steps) gives actions identical to no-render | **PASS** |
| State, maze and reset flag unchanged after every candidate evaluation, including t = 996, 997, 998, 999 (learned and perfect paths, serial and workers) | **PASS** (all rendered steps) |
| PF4: perfect path from t = 990; executed = perfect choice; 1,000 steps; no reset | **PASS** |
| PF5 / PF6: 8 worker processes: rendered frames bitwise identical to serial at every rendered step; actions and perfect-dynamics choices identical | **PASS** |
| Render time per step (t < 100, full H = 4) | serial 7.00 s; **8 workers 1.62 s** |
| Projected perfect episode | serial 1.9 h; **8 workers about 0.45 h** |

## 3. Further parallelisation

- Candidate rendering is parallelised across 8 worker processes per episode; each holds its own environment of the
  same maze, restored to the broadcast state. This is validated bitwise (PF5, PF6).
- That makes each perfect episode about **4.3× faster** (1.9 h → about 27 min).
- Episodes themselves are sequential; no further safe split exists.
- More than 8 workers per job reduces concurrency at constant cores, so it gains nothing overall.

## 4. Launch schedule (proposed)

**Cluster at 19:39:** all 10 E5 nodes idle (480 / 480 threads; 36–79 GB free per node); 5 pending jobs in the
partition.

| Array | Tasks | Resources | Concurrency limit | Expected |
|---|---|---|---|---|
| **P** (perfect, 8 workers) | 40 (`mm_cl_h4_schedule.py TASKID P …`) | `-c 16 --mem=12G --time=02:00:00`, E5 only | **%28** (3 per node = 48 threads; leaves headroom for others and avoids memory pressure on the 36 GB nodes) | 2 waves × about 30 min ≈ **60–70 min** |
| **L** (learned, no rendering) | 40 | `-c 2 --mem=4G --time=00:30:00`, E5 only | %40 | about 1–2 min each |

**Totals:** about 40 × 16 × 0.5 h ≈ **320 allocated CPU-h** (P) + about 2 (L). Wall about **65–75 min** including
queueing and the analysis.

**Schedule:**
- maze 10200 + ⌊id / 2⌋;
- seed = i mod 5 (even id) or (i + 2) mod 5 (odd id);
- 40 unique pairs; each seed exactly 8 pairs.

**Recorded:**
- pairing; per-step candidate hash and frames hash; reset-observation hash;
- code / checkpoint hashes (`sha256_at_preflight.txt`); all raw episode logs;
- Slurm Submit / Start / End per task, giving queue time and runtime separately;
- allocated CPU-h; failures, recorded separately and not silently re-run.

**Memory caveat:** the cluster does not record used memory (`JobAcctGatherType` null). 12 GB for 8 workers is an
estimate. An out-of-memory failure would surface as FAILED, would be reported, and would only be re-run with your
approval.

## 5. Unresolved concerns

1. Precision: about ±0.5–0.6 targets per episode (proposal §6). Only large effects are detectable.
2. Candidate adequacy fails at H = 4, so this is a random-shooting V0 planner, not a competent one (interpretation
   narrowed as in the proposal).
3. The leak of the next target's border in rendered post-hit candidate frames is disclosed (weighted by about 0).
4. The worker pool was validated on one maze and seed. A different maze is the same code path. As a guard,
   per-step state fingerprints are checked in every episode, and any mismatch aborts.

**Request:** approve the main launch (P %28 and L arrays as above), or adjust.
