# Value head trained on dynamics-predicted successor latents: results

Spec (written before implementation and any result): `docs/value_predicted_spec.md`.
Tables: `docs/value_predicted_tables.md`. Representative states: `docs/value_predicted_examples.md`.
Figures: `docs/value_predicted_figures/*.svg`. Raw outputs (git-ignored): `outputs/value_predicted/`.

## Result

- **Fixed states: pre-registered primary criterion met.**
  - On held-out layouts, scored on the predicted successor latents the planner uses, the head
    trained on predicted latents (B) beats the head trained on true latents (A).
  - One-step greedy optimality: **+0.110 [+0.060, +0.160]**; sibling ranking |Δd| = 1:
    **+0.089 [+0.044, +0.133]**; regret −0.0036 [−0.0054, −0.0019]. All 5/5 seeds.
  - Input sensitivity |V̂(ẑ′) − V̂(z(s′))| falls from 0.020 to 0.013.
- **Visited states:** positive in 4/5 seeds, but not established (H = 1: greedy +0.061 [−0.043,
  +0.165], sibling +0.123 [−0.017, +0.264]). This is about 100 unique states per seed.
- **True latents:**
  - **B's non-inferiority on true latents is not established:** held-out −0.021 [−0.069, +0.027],
    lower bound below the −0.03 margin. In-sample, B is clearly worse on true latents (−0.076,
    0/5 seeds).
  - The mixed head C keeps true-latent performance (+0.013 [−0.014, +0.041]) and gains +0.089
    [+0.069, +0.109] on predicted latents (5/5).
- **Closed loop: the first value-head change in this project that moves closed-loop success.**
  - At H = 1 (the primary closed-loop horizon), success rises from 0.187 to **0.313**: **+0.127
    [+0.020, +0.234]** (4 better, 1 equal, 0 worse); return rises by +0.194 [+0.026, +0.363].
  - H = 4 and H = 8 point the same way (+0.113, +0.220), with intervals including 0.
  - C is numerically higher still (+0.167 / +0.153 / +0.260), with intervals including 0.
  - With 30 episodes per seed and many uncorrected outcomes, this is **suggestive, not conclusive**.
- **Per-visit decision quality in closed loop did not improve** (executed-action optimality −0.024
  at H = 1). The gain in success is not a uniform improvement of decisions; see Interpretation.

## Setup

- **Frozen:** encoder, dynamics (`current_K4`), termination head, planner, task and splits.
- **Training data:**
  - 22,100 training parents (the distinct start states of the training layouts) × 3 actions;
    247 terminal transitions excluded, so 66,053 examples;
  - 7,020 blocked forwards (s′ = s) kept;
  - 29,242 unique successors (36,811 examples repeat a successor);
  - validation: 13,403 examples from 4,484 parents on the validation layouts.
- **Conditions** (identical examples, targets V\*(s′), order, initialization and settings; only
  the input differs):
  - **A:** true successor latent z(s′);
  - **B:** predicted f(z_s, a);
  - **C:** a fixed 50/50 mix (50.1% predicted).
- **Head:** `ValueHead(64, [128, 128])`, 24,961 trainable parameters, MSE, Adam lr 1e-3, batch 256,
  ≤ 300 epochs, patience 15. All 15 heads converged.
- **Compute:** CPU, single-threaded, chosen after profiling (Apple MPS was 11× slower for the head
  and no faster for planning; no CUDA device).

## Validation

- **Targets:**
  - V\*(s′) of the true simulator successor;
  - a random 500 per split re-checked against an executed expert Monte Carlo return from s′
    (max |Δ| 3e-16);
  - immediate rewards kept separate (test).
- **Inputs:**
  - the one-step prediction equals the planner's first rollout step (test);
  - the true latent equals the encoder's latent of the successor's rendered frame (test);
  - the head receives only a 64-d latent.
- **Splits:** parents lie only on training (or validation) layouts; no test layout (asserted).
- **Terminal successors** are excluded from training and from the ranking and value metrics. A
  decision test shows that garbage values on goal successors change no decision.
- **Reproducibility:**
  - building the examples twice gives identical arrays;
  - retraining with the same seed gives bit-identical heads;
  - A and B share the initialization (test).
- **Closed loop:** all 15 runs (A / B / C × 5 seeds × 3 horizons) passed the encoder-consistency
  and score-recompute checks.
- **Tests:** 147 pass.

## Results

**Fixed states, predicted successor latents** (what the planner scores):

| set | A | B | C | B − A | C − A |
|---|---|---|---|---|---|
| held-out layouts, greedy optimal | 0.668 | 0.778 | 0.757 | **+0.110 [+0.060, +0.160] (5/0)** | +0.089 [+0.069, +0.109] (5/0) |
| held-out, sibling \|Δd\| = 1 | 0.653 | 0.742 | 0.727 | **+0.089 [+0.044, +0.133] (5/0)** | |
| visited H = 1, greedy | 0.720 | 0.781 | 0.760 | +0.061 [−0.043, +0.165] (4/1) | +0.040 |
| visited H = 1, sibling | 0.637 | 0.761 | 0.716 | +0.123 [−0.017, +0.264] (4/1) | |
| visited H = 8, greedy | 0.712 | 0.783 | 0.778 | +0.071 [−0.012, +0.155] (4/1) | +0.066 [+0.002, +0.131] (5/0) |
| training parents (seen), greedy | 0.738 | 0.913 | 0.872 | +0.175 [+0.092, +0.259] (5/0) | +0.134 |
| unseen poses of training layouts, greedy | 0.728 | 0.843 | 0.826 | +0.115 [+0.053, +0.177] (5/0) | +0.098 |

**Fixed states, true successor latents:**

| set | A | B | C | B − A | C − A |
|---|---|---|---|---|---|
| held-out, greedy | 0.814 | 0.792 | 0.827 | −0.021 [−0.069, +0.027] (2/3) | +0.013 [−0.014, +0.041] (3/2) |
| training parents, greedy | 0.963 | 0.886 | 0.954 | −0.076 [−0.116, −0.037] (0/5) | −0.008 |
| unseen poses of training layouts, greedy | 0.936 | 0.865 | 0.929 | −0.071 [−0.113, −0.029] (0/5) | −0.007 |

- **Value error on held-out predicted latents:** RMSE A 0.045 → B 0.033; calibration slope 0.83 → 0.90.
- **Counts:**
  - held-out: 6,904 states, 50 layouts, 20,712 state-action pairs, 77 terminal successors,
    3,926 tied sibling pairs, 1,890 states with more than one optimal action;
  - visited sets: 86–130 states in 20 layouts, varying by seed;
  - full table in `docs/value_predicted_tables.md`.

**The deployed planner's first action at fixed visited states** (learned reward, termination and dynamics):

| H | A | B | C | B − A | C − A |
|---|---|---|---|---|---|
| 1 | 0.722 | 0.777 | 0.753 | +0.055 [−0.049, +0.159] (4/1) | +0.031 |
| 4 | 0.679 | 0.753 | 0.768 | +0.075 [+0.020, +0.130] (5/0) | +0.089 [+0.037, +0.142] (5/0) |
| 8 | 0.670 | 0.734 | 0.747 | +0.065 [−0.033, +0.162] (4/1) | +0.077 |

**Closed loop** (receding-horizon planner; the same 30 held-out episodes; 5 seeds):

| H | success A / B / C | B − A success | B − A return | C − A success | executed action optimal, B − A |
|---|---|---|---|---|---|
| 1 | 0.187 / 0.313 / 0.353 | **+0.127 [+0.020, +0.234] (4/0)** | +0.194 [+0.026, +0.363] | +0.167 [−0.025, +0.359] | −0.024 [−0.089, +0.041] |
| 4 | 0.213 / 0.327 / 0.367 | +0.113 [−0.084, +0.311] (4/1) | +0.175 [−0.131, +0.481] | +0.153 [−0.009, +0.315] | −0.055 [−0.170, +0.061] |
| 8 | 0.153 / 0.373 / 0.413 | +0.220 [−0.026, +0.466] (4/0) | +0.340 [−0.041, +0.721] (5/0) | +0.260 [−0.017, +0.537] | −0.007 [−0.086, +0.072] |

- **Failure modes:** every failed episode is a 60-step timeout that oscillates (≥ 50% of its steps
  at poses visited ≥ 5 times). No head produces "wandering" failures.
  - Oscillating timeouts: A 0.81 → B 0.69 at H = 1; 0.85 → 0.63 at H = 8.
- **Steps to goal of successful episodes:** B 5.7 vs A 4.4 at H = 1. B succeeds in more episodes,
  including ones that start farther away. This is a selection effect, not slower paths.

## Interpretation (the diagnostic questions)

- **Better action ranking on predicted latents? Yes, on held-out layouts** (+0.089 sibling,
  +0.110 greedy, 5/5). Visited states point the same way but are not established.
- **Lower regret?** One-step regret on held-out predicted latents falls (−0.0036, 5/5). In closed
  loop, per-step regret falls slightly (−0.0005 [−0.0010, −0.0001] at H = 1).
- **Better agreement with the optimal action?** At fixed states yes: greedy on held-out
  predicted latents; the planner's first action at H = 4 (+0.075, 5/5). In closed loop, the
  per-visit executed-action optimality does not improve.
- **True-latent performance preserved?** For B, not established; in-sample it is clearly worse.
  B trades true-latent accuracy for predicted-latent accuracy. C avoids that trade.
- **Closed-loop success or return?**
  - Success rises at H = 1 (+0.127, CI excludes 0), with the same direction at H = 4 and 8.
  - Why success rises while per-visit optimality does not is a **hypothesis**: fewer episodes get
    trapped in oscillation (0.81 → 0.69), so the improvement acts at decisive states, while the
    per-visit average stays dominated by the oscillation states. That was not tested directly.
- **Generalization to held-out layouts?** Yes, partly. The gain is +0.175 on seen parents, +0.115
  on unseen poses of seen layouts, and +0.110 on held-out layouts.
- **A correction, or overfitting to predicted latents?** Mostly a transferable correction, with
  some fitting to the training distribution.
  - Supporting a correction: input sensitivity falls on held-out layouts (0.020 → 0.013), and
    held-out RMSE on predicted latents falls (0.045 → 0.033).
  - The fitting part: the gain is largest on seen parents. B also loses accuracy on true
    latents, which suggests it partly re-fits to the dynamics' output distribution, rather than
    learning a value that is invariant to it.

## What this establishes, and what it does not

**Established (5 seeds, pre-registered):**
- With frozen dynamics, training the value head on one-step predicted successor latents reduces
  the input-shift error at fixed states and transfers to held-out layouts.

**Suggestive only:**
- The closed-loop success gain at H = 1 (one interval excluding 0 among many outcomes);
- the advantage of C over B;
- the H = 4 / 8 gains (B was trained on one-step predictions only).

**Not established:**
- Non-inferiority of B on true latents.
- A gain at the planner's actually visited states.
- Any statement about other dynamics models, egocentric observations, or labels obtainable
  without simulator access.

## Limitations

- **Labels:** successor states and V\* come from the simulator ("privileged collection,
  agent-visible inputs"), and the parents were placed by the simulator.
- **Scale:**
  - 30 closed-loop episodes per seed, so intervals are wide;
  - about 100 unique visited states per seed;
  - many outcomes, uncorrected.
- **Distribution shift with H:** B and C are trained on one-step predictions; at H ≥ 4 the head
  scores multi-step predictions.
- **C is a single fixed 50/50 mix,** chosen in advance; no ratio was explored.
- **Scope:** top-down only; one dynamics model; one head architecture (the core-suite size; the
  representation results suggest a larger head would also help).
- **Mechanism:** the closed-loop mechanism (fewer oscillation traps) is inferred from failure
  modes, not tested.
