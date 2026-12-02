# H = 4 paired closed loop: execution audit (2026-12-01, 19:56 EST)

**Result: FAILED execution.** The perfect-dynamics array produced no episodes. The scientific analysis was **not run**.
Nothing was rerun.

| Array | Job | Tasks | State / exit | Elapsed | Max queue wait | Allocated CPU-h |
|---|---|---|---|---|---|---|
| Learned (L) | 260288 | 40 | 40 COMPLETED (0:0) | 69–337 s | 201 s | 2.6 |
| Perfect (P) | 260287 | 40 | **40 FAILED (1:0)** | 72–388 s | 182 s | 35.7 |

**Learned episodes, execution checks only (no outcomes examined):**
- 40 / 40 present, matching the schedule; 0 unexpected files;
- all 1,000 steps; executed = learned choice; H_eff tail 4, 4, 3, 2, 1; no rendering;
- parity ≤ 1.9e-6; one code hash (driver 685e89f0…).

**The pairing audit cannot pass:** 0 / 40 perfect episodes exist, so 0 complete pairs.

**Root cause (mine):**
- The launch used the array wrapper `mm_cl_h4_schedule.py`, written after the preflight. It calls the driver at
  module import time and has **no `if __name__ == "__main__":` guard**.
- With `multiprocessing` in "spawn" mode, each of the 8 render workers re-imports the job's main module, so every
  worker tried to run its own episode (and spawn its own pool). Python raised the spawn-bootstrapping RuntimeError and
  the job exited 1 before writing any output.
- Log evidence (`logs/mmdev_H4P-260287_0.out`): the traceback passes through
  `multiprocessing/spawn.py: _fixup_main_from_path → mm_cl_h4_schedule.py line 15`.
- **The preflight did not exercise the wrapper with workers.** The preflight called the driver directly, and the
  driver has the guard. That is the validation gap.

**Proposed fix (needs approval):**
- Add the `__main__` guard to the wrapper only.
- The driver, objective, terminal handling, worker code, checkpoints, schedule and resources are all unchanged; the
  driver hash stays 685e89f0….
- Rerun **only** the 40 P tasks, with the identical submission line.
- Keep the existing 40 L episodes: they used the unchanged driver and are paired by maze, seed, reset hash and
  candidate stream.
- Abort if any P task fails in the first minutes.

---

## Chronology (appended 2026-12-01 20:02 EST; the text above is preserved as written at 19:56)

The pre-launch documents (`proposal.md`, `launch_plan.md`, `objective_audit/`, `pre/`) are preserved unchanged as
historical evidence. They describe the state **before** the first launch.

| Time (EST) | Event | Job | Outcome |
|---|---|---|---|
| 19:24 | Preflight PF1–PF6 (driver called directly) | 260113–260118 | all PASS (`pre/preflight_checks.json`) |
| 19:4x | Terminal-objective audit | — (local) | PASS (`objective_audit/`) |
| 19:47:35 | Main launch, learned array | **260288** | 40 / 40 COMPLETED; execution audit clean (above) |
| 19:47:35 | Main launch, perfect array (via the wrapper `mm_cl_h4_schedule.py` v1, without a `__main__` guard) | **260287** | **40 / 40 FAILED** (exit 1, spawn bootstrapping); no episode written |
| 19:56 | Root cause diagnosed; this audit written; no rerun | — | — |
| 19:58 | Your approval: **wrapper-only fix** (body wrapped in `if __name__ == "__main__":`; otherwise byte-identical; v1 kept as `mm_cl_h4_schedule_v1_unguarded.py.txt`). Driver / model / env hashes re-verified identical to launch (`dev3/h4cl/sha256_at_relaunch_P.txt`) | — | — |
| 19:58:57 | Perfect rerun, identical submission line (40 tasks, -c 16, 12G, 2 h, %28, 8 workers) | **260442** | running (20:02: 28 running, 12 pending, 0 tracebacks) |

**CPU-hours, kept separate (allocated, from sacct):**

| Category | Job | CPU-h |
|---|---|---|
| Successful experiment, learned | 260288 | 2.6 |
| **Failed attempt** (not part of the experiment) | 260287 | **35.7** |
| Successful experiment, perfect rerun | 260442 | to be recorded at completion |

**Pairing:**
- The 40 learned episodes from 260288 will be paired with the 40 perfect episodes from 260442.
- Both use the same driver hash (685e89f0…), checkpoints, schedule and candidate stream.
- Pairing will be verified per pair: maze, seed, reset-observation hash, candidate-stream hash.
- **The scientific analysis runs only after all 40 perfect episodes complete and this audit passes.**

## Completion (appended 2026-12-01 21:05 EST)

- **Perfect rerun 260442:** 40 / 40 COMPLETED (0:0), elapsed 1,569–2,309 s, 336.9 allocated CPU-h, 19:58:57 → 21:01:09.
- **Execution and pairing audit: PASS** (`execution_pairing_audit.json`):
  - 80 / 80 episodes; 0 missing, 0 unexpected, 0 duplicates; 40 / 40 complete pairs;
  - maze, seed and reset observation identical per pair; candidate stream identical at every step; one driver hash;
  - executed = own choice; perfect rendered every step with state fingerprints unchanged at every step; 8 workers;
  - H_eff tail 4, 4, 3, 2, 1; parity ≤ 1.9e-6.
- **CPU-h:** experiment 2.6 (L) + 336.9 (P rerun) = 339.5. Failed attempt 260287: 35.7, separate.
- **Analysis hash:** verified (29678f50…) before running. Results in `results_report.md`.
