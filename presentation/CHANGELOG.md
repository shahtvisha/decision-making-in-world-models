# Change log: v1 → v2 (2026-12-01)

v1 (`outputs/presentation_wm/`) is preserved unchanged. The rationale for every change is in `AUDIT.md`.

## Content

- **Slide 2:** the chain is presented as the conventional assumption, not as our hypothesis (correction from
  `README.md` / spec). Added **Why it should hold** (MPC acts only by comparing imagined outcomes) and **Why it may not**
  (only the ordering of plan scores matters; decisive transitions). Prior work (Lambert 2020; Lu et al. 2026) and our
  addition are now stated.
- **Slide 3:** the footer is replaced by **Held fixed** and a **Caveat** with the pre-registered competence results
  (V0 κ = 0.14 vs 0.5; best of 128 random plans keeps 65% of random regret vs ≤ 35%).
- **Slide 4:**
  - rows name what was manipulated (value-head training data);
  - title changed to "Same dynamics, same prediction error, different decisions";
  - the caption separates the descriptive H = 8 numbers from the pre-registered H = 1 contrast;
  - the internal file path was removed.
- **Slide 5:** the task is stated (1,000 steps, +1 per target). The event note is anchored under the map in ink (it was
  maroon, which encodes the other condition).
- **Slide 8:** a scope caption states why the result is surprising and why it does not generalise (weak planner,
  development mazes, no fresh confirmation).
- **Slide 10:**
  - title "Three explanations tested, none supported";
  - the diagnostic scope now names the privileged reference controller;
  - the H = 1 text gives the actual no-op absorbing-state mechanism.
- **Slide 11:** three columns (Supported / Descriptive / Open) with short claims. The status tiers no longer use the
  condition colours.
- **Speaker notes:** rewritten in the first person with specific content; generic openers were removed. They total 725
  words (about 4:50 at 150 wpm).

## Design (frontend-slides, Mode C)

- **Type tiers normalised:**
  - title 31 Montserrat 700;
  - lead 19;
  - body 16–17;
  - caption 14;
  - axis 13.
- **Captions capped at about 900 px** instead of running the full stage width.
- **Section labels** are in Montserrat bold, ink.
- **Slide 2 re-centred vertically**; slide 3 rows widened to avoid an awkward line break.
- **Hero:** the duplicated target count was removed from the end statistics, and the footer was rewritten.
- **Engine:** a `wrap: true` option for text elements (the original text kind does not wrap).

## Verification

- All 11 slides rendered at 1324×745. Also checked: 1280×720, and a 390×844 phone viewport with device emulation
  (the stage stays 16:9; the inherited control bar clips slightly on phones).
- A live run in Chrome over DevTools of every state: no console errors. Hero videos stay synchronised
  (5.09 s ↔ step 203 at 40 fps).
- **Not tested:** Safari.
