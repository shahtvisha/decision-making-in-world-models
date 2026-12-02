# Proposal (future; NOT executed): 6 render workers / 12 CPUs per perfect-dynamics job

**Written:** 2026-12-01, during the H = 4 run (arrays 260287 / 260288), which is left untouched.

**Purpose:** decide whether a 6-worker / 12-CPU configuration lets all 40 perfect-dynamics episodes run in one wave,
with results bitwise identical to the serial path.

## Rationale

| Configuration | CPUs per job | Concurrent jobs on 480 E5 threads | Waves for 40 jobs | Render time per step (measured or expected) |
|---|---|---|---|---|
| Current: 8 workers | 16 | 30 (28 with headroom) | 2 | 1.62 s measured |
| Proposed: 6 workers | 12 | 40 | 1 | about 2.1 s expected (48 / 6 = 8 candidates per worker vs 6) |

**Expected per-episode time:** 54 s + 1,000 × (2.1 + 0.24) + about 35 s spawn ≈ 2,430 s ≈ 0.68 h, against 0.54 h.

**Expected wall:** one wave of about 41 min, against two waves of about 33 min (66 min). That saves about 25 min,
*if* the whole E5 pool is free.

## 1. Serial-equivalence test (correctness, required first)

- **Setup:** reuse the audited preflight procedure (PF3 / PF4) with `--workers 6`, on seed 0 / maze 10200, plus one
  additional maze and seed (seed 3 / maze 10213), to extend coverage beyond the single validated maze.
- **Pass criteria (all exact):**
  - rendered-frame hashes per step equal the serial runs at every rendered step (0–99, 990–999);
  - identical executed actions and perfect-dynamics choices;
  - state fingerprints unchanged at every rendered step, including t = 996–999;
  - candidate-stream hashes identical.
- **Cost:** 4 jobs, about 15 min wall, about 3 allocated CPU-h.

## 2. Controlled 8-vs-6 throughput comparison

**Design:** the same 100 full-horizon steps (t = 0–99, seed 0 / maze 10200), rendered with 6 and with 8 workers.
- Run as 3 replicate jobs per configuration, interleaved in submission order.
- All on the same node family (E5), ideally the same node (`-w`), to remove node variance.

**Measure:**
- per-step `render_s` (mean, p90);
- worker start-up time;
- total job time;
- derived projected episode time: 54 s + 1,000 × (render + 0.24 s) + spawn.

**Decision quantity:** projected total campaign wall time for 40 episodes, which is waves × episode time, plus
measured queue wait.

**Cost:** 6 jobs × about 5 min, about 6 allocated CPU-h.

## 3. CPU allocation accounting (to verify, not assume)

- Confirm `AllocCPUS` = 12 for `-c 12` (6 whole cores; no hyperthread doubling expected, as with `-c 16` → 16).
- **Allocated CPU-h per campaign:**

  | Configuration | Calculation | Allocated CPU-h |
  |---|---|---|
  | 8 workers | 40 × 16 × 0.54 h | ≈ 346 |
  | 6 workers | 40 × 12 × 0.68 h | ≈ 326 |

  The two are expected to be about equal; the gain is wall time, not CPU.
- Report allocated CPU-h, measured runtime and queue time separately. Used CPU time is not recorded on Hydra
  (`JobAcctGatherType` null).
- **Memory:** 6 environments vs 8. Request 10 GB (vs 12 GB) only if the 8-worker run shows no out-of-memory
  failures; used memory itself cannot be measured.

## 4. Concurrency recommendation (accounting for contention)

**Rule at launch time:** read `sinfo` idle threads on the E5 nodes (I_E5) and the pending queue length.

| Cluster state | Recommendation |
|---|---|
| I_E5 ≥ 480 and few pending jobs | 6 workers, `%40`: one wave, about 41 min |
| 384 ≤ I_E5 < 480 | 6 workers, `%⌊I_E5 / 12⌋ − 2` (leave headroom). Waves = ⌈40 / limit⌉; choose 6 workers only if ⌈40 / limit⌉ × 0.68 h < ⌈40 / ⌊I_E5 / 16⌋⌉ × 0.54 h |
| I_E5 < 384, or other users' jobs pending | keep 8 workers / 16 CPUs (fewer, faster jobs reduce exposure to queue variability), `%⌊I_E5 / 16⌋ − 2` |

- **Never** extend to other node families (cross-family determinism is unverified) or pack multiple processes per
  core (not approved).
- Respect fairshare: if pending jobs from other users exceed about 10, cap at 75% of idle E5 threads.

## Go / no-go for adopting 6 workers

**Adopt only if:**
- (a) every serial-equivalence check is exact on both mazes;
- (b) the measured projected campaign wall time with 6 workers is at least 15% lower than with 8 at the concurrency
  available at launch;
- (c) no out-of-memory failure or abnormal start-up time is observed.

Otherwise keep the audited 8-worker configuration.
