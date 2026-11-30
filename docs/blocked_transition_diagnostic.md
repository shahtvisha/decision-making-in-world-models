# Blocked-transition diagnostic: results

Spec (written before implementation and any result): `docs/blocked_transition_spec.md`.
Tables: `docs/blocked_transition_tables.md`. Trajectories: `docs/blocked_transition_trajectories.md`.
Figures: `docs/blocked_transition_figures/*.svg`. Raw outputs (git-ignored): `outputs/blocked_transition_diagnostic/`.
Nothing was trained, and no model, data or planner was changed.

## Result

**Stage 1: the dynamics model does mispredict blocked moves.** On held-out layouts, the rendered
frame of a blocked forward move is unchanged (verified in the simulator for all 2,241 blocked
moves per seed). Even so:
- the model predicts a latent displacement of 1.10 [0.88, 1.31], i.e. 21% of a real forward step;
- its prediction decodes to the correct, unchanged pose in only **0.656 [0.566, 0.747]** of
  blocked moves, against 0.823 for clear forward moves and 0.856 for turns (blocked − clear
  −0.167 [−0.239, −0.094]);
- it invents a position change in 19% of blocked moves and an orientation change in 29%;
- termination and reward are predicted correctly (P(term) ≈ 0.001);
- averaged over all blocked moves there is **no** systematic value inflation (V̂(ẑ′) − V̂(z′)
  ≈ 0 for every head).

**Stage 2: the error is concentrated where the planner bumps, and explains most bumps at
H ≥ 4, but only about half at H = 1.**
- **Where the bumps happen:** at the planner's wall-bump decisions, compared with blocked states
  where it turned instead:
  - the predicted forward displacement is larger (2.1–2.7 vs 1.3–1.4);
  - the prediction decodes as stationary less often (0.40–0.55 vs 0.72–0.73);
  - forward's predicted value *rises* (V̂(ẑ_fwd) − V̂(z) = +0.018 to +0.035) where it falls
    at turned states (−0.009 to −0.014).
  - The model predicts progress exactly where the agent is stuck.
- **Counterfactual, re-scoring the same candidates with the true successor latents** (same
  value and termination heads): at the episode's first bump, forward would *still* be chosen in

  | head | H = 1 | H = 4 | H = 8 |
  |---|---|---|---|
  | A | 0.356 [0.318, 0.394] | 0.165 [0.067, 0.263] | 0.086 [−0.003, 0.176] |
  | B | 0.492 [0.393, 0.591] | 0.184 [0.065, 0.303] | 0.068 [−0.057, 0.193] |
  | C | 0.507 [0.346, 0.669] | 0.141 [0.037, 0.245] | 0.044 [−0.055, 0.142] |

  - **At H = 4 and 8,** correct dynamics would remove 82–96% of first bumps, so the bump is
    mostly a **dynamics error**.
  - **At H = 1,** it would remove only 49–64%. In the other 36–51%, the learned value ranks staying
    put above both turns even with correct dynamics: a **value-ranking error**.
  - This share is larger for the predicted-latent heads B and C (about 50%) than for A (36%).
- **Pre-registered reading:** "mixed" at H = 1; "the dynamics error explains the bump" at H = 4 and 8.

## Setup

- **Seeds and models:** 5 training seeds; frozen encoder, dynamics (`current_K4`), termination,
  and the A / B / C value heads.
- **Stage 1:** every eligible transition of the 50 labelled held-out layouts, per seed:
  - 2,241 blocked forward, 4,586 clear forward and 13,808 turn transitions;
  - goal transitions excluded.
- **Stage 2:**
  - the 200-episode closed-loop runs (`outputs/closed_loop_eval/`), H = 1 / 4 / 8, heads A / B / C;
  - each unique (layout, pose) decision is scored once: the policy is deterministic and
    memoryless, so a period-1 cycle repeats one identical decision;
  - the primary unit is the episode's first bump.
- **Statistics:** mean [95% t-interval over 5 seeds]. Transitions and decisions are not replications.

## Validation

- **Simulator semantics:** for every blocked move of every held-out layout, placing the agent and
  stepping forward leaves the rendered frame and the pose unchanged (2,241 per seed, all passed).
  The true latent displacement is therefore exactly 0.
- **Planner reproduction:** at every scored decision, re-scoring with the model reproduces the
  logged planner decision: **20,953 / 20,953 decisions.**
  - The largest score difference is 3.6e-4 (H = 8, seed 2), from float32 rounding over 8
    autoregressive steps.
  - **Tolerance change made after seeing it:** the check first required score differences
    ≤ 1e-4. Seeds 2 and 4 at H = 8 failed (1.2e-4, 3.6e-4). The check was changed to "every
    decision reproduced exactly, and scores within 1e-3", and all 5 seeds were rerun.
- **Tests (5):**
  - transition classes and simulator semantics;
  - identity dynamics is correct only for blocked moves;
  - perfect (lookup) dynamics decodes every transition and makes the counterfactual equal to the model;
  - the probe fitting.

## Detail

**Stage 1 by transition class** (held-out layouts; medians per seed, then mean [CI] over seeds):

| class | true displacement | predicted displacement | prediction error | decoded pose correct | decoded position changed | decoded orientation changed |
|---|---|---|---|---|---|---|
| blocked forward | 0.00 | 1.10 [0.88, 1.31] | 1.10 | **0.656** | 0.191 (true: 0) | 0.291 (true: 0) |
| clear forward | 5.18 | 4.63 | 1.09 | 0.823 | 0.938 (true: 1) | 0.111 (true: 0) |
| turn | 2.74 | 2.46 | 0.94 | 0.856 | 0.001 (true: 0) | 0.890 (true: 1) |

- **Raw latent error does not separate the classes:** the blocked and clear-forward prediction
  errors are equal (1.10 vs 1.09).
- **The semantic readout does:** a blocked prediction lands on the wrong pose 34% of the time,
  most often a wrong orientation.
- The relevant failure is therefore the *meaning* of the predicted latent, not its distance.

**Linear probes (secondary): unreliable.**
- The wall-ahead probe reaches only 0.21 accuracy on *true* blocked successors, all of which have a
  wall ahead. It predicts the majority class ("no wall"), and the earlier probe results already
  showed these features to be weakly linearly decodable.
- On every probe, predicted and true successors score within about 0.05 of each other.
- Probe results are therefore not used for conclusions. Nearest-pose decoding is the primary
  semantic readout, as pre-registered.

**Stage 2 by decision category** (head C, unique decisions):

| H | category | decisions per seed | prediction decodes stationary | predicted fwd displacement | V̂(ẑ_fwd) − V̂(z) | J(fwd) − J(best turn), model | same, true dynamics |
|---|---|---|---|---|---|---|---|
| 1 | bump (in cycle) | 46–63 | 0.550 | 2.09 | +0.018 | +0.022 | −0.000 |
| 1 | blocked, planner turned | 101–128 | 0.724 | 1.34 | −0.009 | −0.027 | −0.019 |
| 1 | clear forward chosen | 252–372 | 0.016 | 5.30 | +0.021 | +0.029 | +0.024 |
| 8 | bump (in cycle) | 43–57 | 0.397 | 2.66 | +0.018 | +0.025 | −0.021 |
| 8 | blocked, planner turned | 127–145 | 0.731 | 1.38 | +0.000 | −0.032 | −0.019 |

- **At H = 1, with true dynamics, the score gap at bump states falls to about 0** (−0.000),
  so forward and the best turn are almost tied. This is why about half of the first bumps
  persist under true dynamics: the value head barely separates staying from turning.
- **At H = 8 the gap becomes clearly negative (−0.021).** With longer lookahead and correct
  dynamics, turning wins.

**Representative trajectories** (fixed rule: seed 0, head C, H = 1, the first two episodes of each
outcome type; `docs/blocked_transition_trajectories.md`):
- **Wall bump from a dynamics error** (env seed 678):
  - at (3, 3, south), forward is blocked, but the prediction decodes as "facing east" (a turn
    that does not happen);
  - forward then scores 0.776 against 0.776 / 0.730 for the turns, and the agent bumps for 57 steps.
- **Wall bump from a value error** (env seed 3639):
  - the prediction correctly decodes as stationary, yet staying scores 0.748 against 0.744 for
    turning left;
  - left is optimal (Q\* 0.791 vs 0.773).
- **Turning failure** (env seed 4520):
  - every prediction decodes correctly, but the value margin between left and forward is 0.001
    (0.988 vs 0.987);
  - the agent alternates right and left three steps from the goal.
- **Successes:** predictions decode correctly at every step, and the value margins favour the
  optimal action.

## Answers to the questions

- **Does the model predict progress when the agent is stationary?** Yes. On held-out layouts it
  happens in 34% of blocked moves, and in about half of the planner's actual bump decisions.
- **Does the predicted value become artificially attractive?** At the bump decisions, yes:
  forward's predicted value rises (+0.018 to +0.035), while at blocked states where the planner
  turned it falls. Averaged over *all* blocked moves, no.
- **Does the planner repeat forward because of the incorrect prediction?** At H ≥ 4, mostly
  (correct dynamics would remove 82–96% of first bumps). At H = 1, for about half of the bumps;
  the other half are value-ranking errors.
- **Are the errors more common at wall-bump states than where forward is valid, or where the
  planner turned?** Yes. At bump decisions the prediction decodes as stationary 0.40–0.55 of the
  time, against 0.72–0.73 at blocked states where the planner turned. Valid forward moves are
  decoded correctly 82% of the time.

## What this establishes, and what it does not

**Established:**
- The frozen dynamics model mispredicts the semantics of blocked forward moves more often than
  those of valid moves.
- The mispredictions are concentrated at the states where the planner bumps.
- At H ≥ 4, correct transitions at those states would almost always change the decision.

**Not established:**
- That fixing blocked transitions would raise closed-loop success. The counterfactual replaces
  *all* predicted steps of every candidate with true ones, which also fixes other errors at H ≥ 4.
  At H = 1 it isolates the bump exactly.
- How much of the remaining H = 1 failure is value ranking. This diagnostic only shows that
  about half of the H = 1 bumps persist with correct dynamics.

## Limitations

- **Privileged readouts:** nearest-pose decoding and Q\* are evaluation-only. Decoding assumes the
  top-down latents of distinct poses are separable, which holds here (turns decode at 0.86–1.0).
- **Unreliable probes:** the linear probes are weak and are not used for conclusions.
- **Scope:** top-down only; one dynamics model; the existing 200 episodes per seed; uncorrected
  descriptive comparisons.

## Recommended next step (needs approval)

A **targeted dynamics intervention**, compared against the existing model, with the encoder,
value heads, planner and evaluation starts fixed. For example: training data augmented with
blocked-transition examples, or an explicit self-transition objective for blocked moves.
- **Primary outcomes:**
  - blocked-move decoding accuracy on held-out layouts (Stage 1);
  - first-bump persistence under the model (Stage 2);
  - closed-loop success on the same 200 episodes, H = 4 / 8 primary (where dynamics explains
    most bumps) and H = 1 secondary.
- **Expectations:** the diagnostic predicts a larger closed-loop effect at H = 4 and 8 than at
  H = 1. At H = 1 about half of the bumps, and the turning failures, are value-ranking problems
  that a dynamics fix would not reach.
