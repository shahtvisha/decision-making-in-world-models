# Asset provenance and replay audit (2026-12-01)

Every simulation frame in the deck comes from a verified simulator replay of a logged H = 4 episode. Every trajectory,
count and statistic comes from the H = 4 episode logs, `results.json`, or a cited report. Hashes:
`source_and_asset_sha256.txt`.

## 1. Sources of truth

| Quantity | Source | Notes |
|---|---|---|
| Maze identity, seed, condition | `memory_maze_dev/h4_closed_loop_pair/episodes/ep_s{seed}_{L,P}_{maze}.json` fields `maze`, `seed`, `cond`; schedule in `mm_cl_h4_schedule.py` | Maze = 10200 + task // 2; 2 of 5 seeds per maze |
| Episode initialisation | the maze seed → `make_env(9, maze)`; logged `reset_obs_sha256` | Replay checks the reset-image hash |
| Actions, rewards | log `action`, `reward` (1,000 steps) | Replay executes logged actions; no planning |
| Agent position / heading | log `xy`, `heading` (1,001 entries) | Trajectories on slides are drawn from the log, not from images |
| Target events | log `reward > 0` | Frame index = step index + 1 |
| Maze layout, target positions/colours, current target | replay (`free_layout`, task targets, `_current_target_ix`) | **Privileged**; used only for the labelled top-down view |
| Aggregate H = 4 statistics | `h4_closed_loop_pair/results.json` (pre-registered analysis, sha256 29678f50… script) | Means, D values, both intervals |
| Coverage / path length | recomputed from logs in `build/build_assets.py`; asserted against `h4_mechanism_diag/report.md` §2 (37.7 / 19.9 cells; 67.6 / 31.2 units) | CI for the difference copied from that report |
| Mechanism-diagnostic numbers | `h4_mechanism_diag/report.md` §3 | Exploratory |
| H = 1 null | `h1_closed_loop_pair/paired_episodes.csv` (198 / 200 with D = 0, 2 with D = +1, 0 with D < 0); no-op shares from `report.md` line 46 | |
| MiniGrid | `docs/synthesis_table.md` (success at H = 8, 95% t-CI, 5 seeds); R-all uses head A (`docs/dynamics_blocked_spec.md` §48–54) | |

## 2. Representative-pair selection (fixed before any replay)

`selection.json` was computed from the logs before replay:
- **Hero pair:** the pair whose paired difference D equals the median D (−1).
- **Other two pairs:** the 25th percentile (D = −2) and the 75th percentile (D = 0).
- **Tie-break:** closest (targets_L, targets_P) to the condition means, then coverage difference closest to the mean,
  then the lowest schedule index.

| Role | Maze, seed | Targets L / P | Cells L / P |
|---|---|---|---|
| Hero (median) | 10218, s0 | 2 / 1 | 39 / 24 |
| 25th percentile | 10206, s1 | 3 / 1 | 48 / 23 |
| 75th percentile | 10206, s3 | 1 / 1 | 45 / 37 |

## 3. Replay audit (`replay/replay_episode.py`)

**Protocol:**
1. Audit one episode first (job 261515).
2. Only after it passed, replay the other 5 episodes (jobs 261532–261536).
3. Each episode is one individual Slurm job (not an array): 1 CPU thread, 2 CPUs allocated, E5 nodes, `job_sim.sh`.
4. Nothing ran on the login node; it was used only to submit jobs and copy files.

**Per-step checks:**
- the reset-image sha256 equals the logged value;
- every pose (xy and heading, exact float equality) equals the log, across 1,001 poses;
- every reward equals the log;
- the episode is terminal at step 1,000.

| Episode | Reset hash | Pose mismatches | Reward mismatches | Targets (replay / log) | Runtime |
|---|---|---|---|---|---|
| 10218 s0 L | ok | 0 | 0 | 2 / 2 | 48.4 s |
| 10218 s0 P | ok | 0 | 0 | 1 / 1 | 48.3 s |
| 10206 s1 L | ok | 0 | 0 | 3 / 3 | 49.0 s |
| 10206 s1 P | ok | 0 | 0 | 1 / 1 | 47.6 s |
| 10206 s3 L | ok | 0 | 0 | 1 / 1 | 48.6 s |
| 10206 s3 P | ok | 0 | 0 | 1 / 1 | 47.8 s |

- **Raw audit output:** `replay/audit_261515.txt`, `replay/replay_batch2.txt` (in the research repo: `outputs/presentation_wm/replay/out/*.log`).
- **Total compute:** 6 jobs × about 57 s × 2 allocated CPUs ≈ **0.19 allocated CPU-h**.
- **Frame alignment:** the image border shows the current target's colour. It switches from red to blue to green
  exactly at the frames after the logged reward steps (steps 136 and 608 for 10218 s0 L).
- **Remote location:** replays were written to a new directory, `~/wm/xenv/dev3/viz/` on Hydra. No experiment
  directory was modified.

## 4. Asset inventory

| Asset | Source experiment | Authentic or derived | Reproducible | Used for |
|---|---|---|---|---|
| `assets/video/ego_10218_s0_{L,P}.mp4` | H = 4, maze 10218, seed 0 | **Authentic** simulator frames (64×64, nearest-neighbour ×6, 40 fps, H.264 CRF 16; no other processing) | Yes: replay + `build_assets.py` | Title, slide 5, hero |
| `assets/video/ego_10218_s0_{L,P}{,_last}.jpg`, `_L_f139.jpg` | same | Authentic frames 0, 1000 and 139, by exact frame index | Yes | Posters; PDF / static views |
| `replay/out/h4_s*_*.npz` | 6 H = 4 episodes | Authentic frames + logged poses + privileged layout | Yes (`replay_episode.py`) | Build input |
| `data/deck_data.js` | H = 4 logs, `results.json`, H = 1 CSV, cited reports | Derived (numbers only) | Yes (`build_assets.py`, with assertions) | All scenes |
| Top-down maps and paths (rendered live) | logs + replay layout | Derived visualisation, **privileged** | Yes | Slides 5–7, 9 |
| `presentation.pdf` | the deck in print mode (frozen final frames) | Derived | Yes (Chrome `?print`) | Static export |
| Existing, not used: `docs/*_figures/*.svg` (MiniGrid report figures), `outputs/m1/g1_frames.npz` | MiniGrid reports; Memory Maze G1 | Authentic figures / frames | — | Possible backup slides |

## 5. Deck engine

`slides.js` and the `slides.css` layout mechanics are adapted from the EyeRobot 2.0 deck
(github.com/shahtvisha/eyerobot2.0, commit 477d5de), cloned read-only into a scratch directory. The original repository
was not modified.

**Changes to the copied engine:**
- a `scene` element kind (`scenes.js`);
- font stacks;
- a print mode (`?print`, `?print&only=N`);
- the identity changed to maroon / blue on white;
- type: Montserrat for display text (bundled in `assets/fonts/`, SIL Open Font License, from github.com/google/fonts)
  and Helvetica for body text, as in EyeRobot 2.0. All text is near-black (#252B35) or black; grey is used only for
  rules and neutral marks.

## 6. Rebuild

```
cd outputs/presentation_wm
# replay (on Hydra, compute node; one job per episode):
#   sbatch -J mmviz_<ep> --exclude=... --time=00:20:00 --mem=4G job_sim.sh viz/replay_episode.py h4cl/episodes/ep_<ep>.json viz/out/h4_<ep>.npz
../../.venv/bin/python build/build_assets.py <path-to-ffmpeg>
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --allow-file-access-from-files \
  --no-pdf-header-footer --virtual-time-budget=8000 --print-to-pdf=presentation.pdf "file://$PWD/index.html?print"
```
