# Do Better Predictions Lead to Better Decisions? (talk deck, v2)

A five-minute, 11-state, code-driven deck. It works offline: open `index.html` in Chrome; all assets are local.

**Controls:**
- → or click to advance; ← to go back;
- **S** opens the speaker view (notes and timer), **N** shows notes, **T** shows thumbnails, **F** goes fullscreen.

**Static export:** `presentation.pdf` holds frozen final frames. `index.html?print` renders all states, and
`?print&only=N` a single one.

| File | Purpose |
|---|---|
| `index.html`, `slides.js`, `slides.css` | Deck runtime (adapted from EyeRobot 2.0) |
| `states.js`, `scenes.js` | Slide text and notes; data-driven animations |
| `data/deck_data.js` | All numbers and trajectories (built from the H = 4 logs with assertions) |
| `assets/video/` | Authentic agent-camera footage from verified simulator replays |
| `assets/fonts/` | Montserrat (SIL OFL) |
| `AUDIT.md`, `CHANGELOG.md` | Pre-revision audit and the v1 → v2 changes |
| `PROVENANCE.md`, `FIDELITY_AUDIT.md` | Sources, replay audit, claim-by-claim checks |
| `SPEAKER_NOTES.md` | Notes and timing |
| `replay/`, `build/` | Replay script with audit logs; asset build script (runs from `outputs/presentation_wm/` in the research repo) |
