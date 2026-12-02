# Deck audit before revision (2026-12-01)

**Scope:**
- Audit of the v1 deck: `outputs/presentation_wm/`, left unchanged.
- Revision in `outputs/presentation_wm_v2/`.
- Process: the `frontend-slides` skill (github.com/zarazhangrui/frontend-slides @ 9906a34), Mode C (enhancement).

**Rules applied from that skill:**
- low density / speaker-led;
- no overflow or overlap;
- split or rewrite rather than shrink;
- verify at 1280×720 and on one phone viewport.

**Deviations from the skill:**
- **Stage size:** the deck keeps its existing 1324×745 fixed 16:9 stage, which scales as a whole, rather than the
  skill's 1920×1080. Rebuilding the stage is a rewrite, not an enhancement.
- **Body font:** Helvetica is kept for body text at the user's direction (the EyeRobot 2.0 face). The display face is
  Montserrat, bundled.

**Priority:** C = critical, I = important, K = cosmetic.

## Corrections the audit found in the source material

1. **The chain on slide 2 is not the project's hypothesis.** The proposal's H1 states the opposite: *models with
   comparable prediction error can differ in action ranking* (`README.md` §Hypotheses; `docs/research_specification.md`
   §1). The chain is the **conventional assumption** being questioned. The spec also records that this premise is
   already shown in prior work:
   - Lambert et al., *Objective Mismatch in MBRL*, L4DC 2020;
   - Lu et al., *When Do Better Visual World Models Make Better Plans?*, arXiv 2611.28919, 2026.

   The talk's contribution is the controlled intervention measured in closed loop, not the premise.
2. **The deck never says that the H4 planner failed its own pre-registered competence checks.** Without that, a
   listener could read slide 8 as a statement about world models in general.
   - Value head V0: κ = 0.136 [−0.02, 0.29] vs a required 0.5 (`memory_maze_dev/d5_h1_analysis.json`, gate `V0_feas`).
   - Candidate adequacy at H = 4: even N = 128 random plans retain 65% of random-choice regret (criterion ≤ 35%); N = 32
     retains 76% (`memory_maze_dev/d2_report.md` table §3).
3. **The MiniGrid rows were labelled "value head A–D".** That hides what was manipulated: the data the value head was
   trained on (true vs predicted latents). The pre-registered MiniGrid contrast is at H = 1 (C − A = +0.133
   [+0.064, +0.202], 5 / 5 seeds; `docs/closed_loop_eval_results.md` l.10), whereas the chart shows H = 8, which is
   descriptive.

## Slide-by-slide

| # | Current message | Scientific / content problems | Visual / design problems | Proposed revision | Evidence | Pri. |
|---|---|---|---|---|---|---|
| 1 | Title + footage | None. | Title and video are balanced. The caption is a two-line sentence. | Keep. Shorten the caption to one fact: whose camera, which experiment. | — | K |
| 2 | "Better predictions → … → better outcomes", each arrow "?" | Presented as our intuition; it is the conventional assumption (correction 1). No explanation of *why* it should hold (MPC acts only by comparing imagined outcomes) or *why* it may fail (only the ordering of plan scores matters). Prior work is not acknowledged. | No title after the user's change, so the chain floats. The caption line is about 1,100 px, too long for one line. | Keep the chain and its "?" marks (they carry the slide's meaning). Add two short columns: **Why it should hold** and **Why it may not**, plus one line citing the two papers and stating our addition (controlled swaps, closed loop). Lines ≤ 75 characters. | spec §1–2; `README.md` | **C** |
| 3 | Pipeline; only the successor source differs | Correct but incomplete: it does not say the planner itself is weak (correction 2). | Footer is two 150-character lines at 15.5 px; this is the slide's real content and it reads like fine print. | Keep the diagram. Replace the footer with two short labelled lines: **Held fixed** (models, candidates, maze, start) and **Caveat** (V0 κ 0.14 vs 0.5; random plans fail the adequacy check). | `d5_h1_analysis.json`; `d2_report.md` | **C** |
| 4 | MiniGrid: exact dynamics help; identical dynamics, different success | Row labels hide the manipulation (correction 3). Confirmatory vs descriptive is not separated. An internal file path is printed on the slide. | Long caption. The bracket label is small. | Rows: "Value trained on true latents (A)", "…on predicted latents (B)", "50/50 mix (C)", "1–8-step predicted (D)", "Perfect dynamics, value A". Caption: exhaustive search, exact Q\*, 5 seeds; "H = 8 shown, descriptive; pre-registered contrast at H = 1: C − A +0.133 [+0.064, +0.202]". No file path. | `docs/synthesis_table.md`; `docs/closed_loop_eval_results.md` | I |
| 5 | Agent sees 64×64 image | Task and reward never stated (1,000 steps, +1 per target reached). | A note floats at the right edge; captions sit at two different weights. | Add the task as one line under the title area. Move the "target reached" note under the map so it is anchored. | `episodes/*.json` (1,000 steps; reward per target) | I |
| 6 | Synchronised pair | Fine. | Empty band under the counters until the end. | Keep. Raise the end statistics to sit directly under the counters. | logs | K |
| 7 | Quartile pairs | Fine. | Caption at 15 px; generous space below. | Keep. Enlarge the maps slightly to use the space. | logs | K |
| 8 | Primary paired result | Does not say why the result is surprising, or why it cannot be generalised (correction 2). | Caption 13.5 px, about 190 characters on one line. | Keep the chart. Replace the caption with two short lines: what it shows ("Exact futures removed prediction error and lowered return") and the boundary ("one planner whose value head and candidate set failed our own checks; development mazes; no fresh confirmation"). | `results.json`; gates as above | **C** |
| 9 | Coverage halved | Fine (labelled exploratory). | Lower-left empty; the right text block mixes two registers. | Keep. Tighten the text to two lines plus the status line. | `h4_mechanism_diag/report.md` §2 | K |
| 10 | Three hypotheses not supported + H1 null | Hypotheses correct. The H1 explanation does not give the actual mechanism of the no-op trap: a no-op leaves the image unchanged, so a memoryless H = 1 planner that prefers it once keeps preferring it (`h1_closed_loop_pair/report.md` l.69). It is not said that the diagnostics compare against the R1 reference at fixed states. | Dense. The title is a 60-character two-clause phrase. | Title: "Three explanations tested, none supported". Hypothesis rows stay. H1 text: state the absorbing-state mechanism in one sentence. | `h1_closed_loop_pair/report.md`; `h4_mechanism_diag/report.md` §3 | I |
| 11 | Conclusion in three tiers | Content correct. "2.8×" is fine. | Three bullet blocks with 110-character lines at 19 px read as a document. | Three columns (Supported / Descriptive / Open), with short phrases. Next question below. | as cited | I |

**Global items:**
- **Type scale is irregular:** 13, 13.5, 14, 15, 15.5, 16 and 19 px all appear. Normalise to a few tiers:
  - title 31 (Montserrat 700);
  - lead 19;
  - body 16;
  - caption 14;
  - axis 13.
- **Captions run across the full stage width** (> 1,200 px). Cap them at about 900 px.
- **The notes contain a few generic phrasings** ("Here is one pair…", "To sum up"). Rewrite them in the first person,
  with specific content.

## Revised five-minute narrative

The user is happy with the current flow, so the 11 states keep their order. The changes are what each state argues.

1. **Question:** do better predictions give better decisions? (0:20)
2. **Why they should, and why they may not.** MPC compares imagined outcomes; only the ordering matters. This is known
   in prior work; our addition is controlled swaps measured in closed loop. (0:30)
3. **Setup:** one planner, two successor sources; what is held fixed; the planner is weak by our own checks. (0:40)
4. **MiniGrid:** exact dynamics helped under exhaustive search. At identical dynamics, the value head's training data
   changed success; the confirmatory result is at H = 1. (0:30)
5. **Memory Maze:** the task, the partial observability, what the agent sees. (0:20)
6. **H4 pair:** illustration. (0:35)
7. **Quartile pairs:** not cherry-picked. (0:15)
8. **Primary result**, and why it is surprising and bounded. (0:35)
9. **Coverage:** what changed in behaviour (descriptive). (0:20)
10. **What the diagnostics ruled out**, and why the H1 null is uninformative. (0:35)
11. **What is supported / descriptive / open**, and the next question. (0:25)

Total about 5:05; the duration is checked from the final notes at 150 wpm.
