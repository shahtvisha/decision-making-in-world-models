# Scientific-fidelity audit of the deck (2026-12-01)

Each displayed claim or number, checked against its source. "Checked by running" means recomputed or asserted in
`build/build_assets.py` (the build fails on mismatch) or measured in the live deck. "Checked by reading" means
compared with the cited report.

## Numbers

| Slide | Displayed | Source | Check |
|---|---|---|---|
| 8 | 40 pairs, 20 mazes; means 2.075 / 1.125; D −0.950 | `results.json` (n_pairs, mean_L/P/D) | running: recomputed from the 80 logs; per-pair D list asserted equal |
| 8 | Maze-cluster CI [−1.475, −0.325]; seed-t [−1.804, −0.096] | `results.json` | read from file at render time |
| 8 | 27 favour learned / 11 tie / 2 favour true futures | counted from the per-pair targets | running: matches `share_D_pos_zero_neg` (0.675 / 0.275 / 0.05) |
| 9 | Cells 37.7 vs 19.9; path 67.6 vs 31.2; difference −17.8 [−22.4, −13.2] | logs; `h4_mechanism_diag/report.md` §2 | running: means asserted; CI by reading |
| 6, 7 | Per-episode targets, cells, path length; divergence at step 2 | logs | running |
| 10 | Selection bias +0.100 vs +0.097; realised Q 0.7031 vs 0.7029; Brier 0.0037 vs 0.0052; latents in-distribution / central | `h4_mechanism_diag/report.md` §3 | reading |
| 10 | H = 1: 198 / 200 identical, 2 with +1; no-op share 0.97 vs 0.97 | `paired_episodes.csv`; `report.md` line 46 (0.972 / 0.966) | running (counts); reading (shares) |
| 4 | MiniGrid success at H = 8: 0.129, 0.341, 0.349, 0.358, 0.856 with CIs | `docs/synthesis_table.md` | reading |
| 11 | "2.8×" | 0.358 / 0.129 = 2.78 | arithmetic |

## Claims and framing

| Requirement | How the deck meets it |
|---|---|
| Frames are authentic | Only verified-replay frames, upscaled by pixel repetition. No generated, reconstructed or generic imagery. |
| The top-down view is never presented as agent information | Labelled "Privileged top-down · not seen by the agent" or "visualisation only" wherever it appears. Slide 5 contrasts it explicitly with the agent's input. |
| Illustrative ≠ aggregate | The hero carries a footer with the selection rule and "Not aggregate evidence". The multiples slide says "Illustrations only". Aggregate statistics appear only on slides 8–9, from all 40 pairs. |
| No cherry-picking | Pairs were chosen by a pre-computed rule (median and quartiles of D), documented in `selection.json` before replay. |
| The intervention is described precisely | Slide 3: only the successor source differs; simulator restored, rendered and passed through the same encoder; same candidates; "oracle-like for prediction only", with the same imperfect value and hit heads. |
| Primary result is scoped | Caption: frozen H = 4 random-shooting planner, development mazes, no fresh confirmation, "not evidence that accurate observations are generally harmful". |
| Confirmatory vs exploratory | Slide 8 is labelled "pre-registered primary". Slides 9 and 10 are labelled exploratory. Slide 11 sorts findings into "supported / descriptive only / not established". |
| Fixed-state vs closed-loop | Slide 10 caption: diagnostics at fixed states from the data-collection policy, not states the agents visited. Slide 2 names the levels. |
| No mechanism claimed | The three hypotheses are each marked "tested · not supported". The state-distribution account is called "our best guess, untested" in the notes only, and the slides do not assert it. Coverage is "describes behaviour; does not identify a mechanism". |
| H = 1 null interpreted correctly | Presented as a degenerate-planner null (no-op attractor), not as evidence that dynamics errors don't matter. |
| Cross-environment | MiniGrid is shown as one tested setting with its planner / reference stated. The sign difference from Memory Maze is not attributed to the environment. No H1 × H4 horizon interaction is implied. |

## Residual risks (for the presenter)

- **The title says "Exact futures reduced…"** (slide 11) and "True futures reduced…" (slide 8). Both refer to the
  true-rendered-futures condition. Say "for this planner" aloud.
- **The MiniGrid slide title** ("identical prediction error gave very different success") refers to rows A–D only.
  R-all differs in dynamics.
- **The heading tick on the top-down agent marker** uses the logged heading. The 64×64 camera's field of view is not
  drawn, deliberately: it is not in the logs.
- **The hero's path-length figures** (81 / 29) are per-episode values. The means (67.6 / 31.2) appear only on slide 9.
- **Video playback depends on the browser's H.264 support.** Verified in Chrome only, by a live run: videos play,
  synchronised at 5.02 s ↔ step 201, with no console errors. Safari was not tested. The PDF uses frozen frames.

## v2 additions (content revision after AUDIT.md)

| Slide | New claim | Source | Check |
|---|---|---|---|
| 2 | Prediction error and control can diverge (Lambert et al., L4DC 2020; Lu et al., arXiv 2611.28919, 2026) | `docs/research_specification.md` §2 (papers read 2026-11-28) | reading |
| 2 | The chain is the conventional assumption; the project's H1 states the opposite | `README.md` §Hypotheses; spec §1–2 | reading |
| 3 | Value head ranks first actions only weakly, κ = 0.14, 0.5 required | `memory_maze_dev/d5_h1_analysis.json`, gate `V0_feas`: κ = 0.136 [−0.021, 0.292] | reading (file) |
| 3 | Best of 128 random H = 4 plans keeps 65% of a random choice's regret (≤ 35% allowed) | `memory_maze_dev/d2_report.md` §3: C0 / rand 0.652 at N = 128 | reading |
| 4 | Row labels = value-head training data; pre-registered contrast C − A = +0.133 [+0.064, +0.202], 5 / 5, H = 1 | `docs/synthesis_table.md` ("change" column); `docs/closed_loop_eval_results.md` l.10 | reading |
| 5 | 1,000 steps; +1 per target | H4 logs: all 128 nonzero rewards equal 1.0 (= 83 L + 45 P targets) | running |
| 10 | No-op trap mechanism: a no-op leaves the image unchanged, so a memoryless H = 1 planner keeps choosing it | `h1_closed_loop_pair/report.md` l.68–69 | reading |

Unchanged numbers: `data/deck_data.js` is byte-identical to v1 (built with assertions against `results.json` and the
reports).
