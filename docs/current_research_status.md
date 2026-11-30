# Current research status

Status: 2026-11-30. The V1/V2 dynamics-intervention evaluation is complete; first drafted while it was running. Detailed
records: `research_log.md` and the per-experiment results documents in `docs/`.

## 1. Research question

How do errors in vision-based world-model predictions affect sequential decision quality as the
planning horizon grows, and which component (dynamics, value, representation, termination) limits
decisions at each horizon?
- **Setting:** MiniGrid SimpleCrossing S9N2, top-down; exact search, exact oracles and a full
  per-decision decomposition.
- **Current sub-question:** why do deployable agents fail, and which targeted change fixes which
  failure?

## 2. Completed experiments (top-down, 5 training seeds unless noted)

- **Core suite:**
  - egocentric and top-down; current-frame vs history dynamics; K = 1 vs 4; H = 1–8;
  - factorial diagnostics: value {learned, V\*} × dynamics {learned, perfect}.
- **Supporting work:** inspection system; value-target audit; value diagnostics on
  planner-visited states.
- **Value experiments:**
  - local value ranking (RankNet term): negative;
  - value root cause (input × label factorial);
  - deployable dense labels (more expert episodes): criterion not met;
  - start-state labels: criterion met on fixed states;
  - value representation, stage 1 (pre-bottleneck grid + capacity control);
  - value head on predicted successor latents (A / B / C).
- **Larger closed-loop evaluation:** 200 episodes × 5 seeds; oscillation analysis.
- **Blocked-transition diagnostic:** no fix applied.
- **Targeted dynamics intervention for blocked moves** (V1 oversampling, V2 step weight, two privileged references): primary criterion not met.

## 3. Established findings

**Confirmatory (pre-registered primary outcome met, 5 seeds):**
- **Exploitation gap:** it grows with the planning horizon in every seed and condition. Multi-step
  dynamics training (K = 4) shrinks it 3–20×.
- **Start-state labels:** the distinct start-state value labels improve one-step greedy optimality
  on held-out layouts (+0.19). At an equal label count, distinct states beat expert-episode labels
  (+0.135), so *coverage*, not quantity, matters.
- **Value on predicted latents:**
  - training the value head on dynamics-predicted successor latents improves held-out ranking on
    predicted latents (+0.11 greedy);
  - **in closed loop, at H = 1, success rises by +0.133 [+0.064, +0.202]** (C − A, 200 episodes per
    seed, 5/5 seeds), confirmed on 170 episodes never analysed before.

**Exploratory (descriptive or secondary):**
- **Value head bottleneck:** the value head on real states is limited by label coverage *and*
  representation:
  - pre-bottleneck conv grid + dense labels: 0.97 held-out;
  - capacity-matched 64-d: 0.90; core-suite head size: 0.80.
- **Trajectory structure:** the policy is deterministic and memoryless, so every revisit starts a
  permanent cycle. Failures are almost entirely wall-bump loops or left-right turning loops,
  starting by step 1–2.
- **Matched episodes:** the gains of the new heads arise at the first divergent decision, where
  the winning head is Q\*-optimal about 91–95% of the time.
- **Blocked moves:** the dynamics model mispredicts them semantically (decoded correctly 0.66 vs
  0.82 for valid moves), and the error is concentrated at the planner's bump decisions.

**Counterfactual diagnostics (privileged; no intervention):**
- **Rollout attribution:** with the frozen dynamics, autoregressive pose accuracy falls 0.83 -> 0.24 over 8 steps (teacher-forced: flat 0.84). Removing accumulation restores most perfect-dynamics decisions at H = 4 / 8.
- **Fixing the value vs the input at H = 1:** fixing the value at the believed state recovers
  0.96 optimal first actions; fixing the input recovers 0.38.
- **True successor latents at bump states:** with them, forward stops being chosen at 82–96% of
  first wall bumps at H ≥ 4, but only about 50–64% at H = 1.
  - This counterfactual corrects *all* predicted steps, not only blocked ones.

## 4. Negative findings and corrected hypotheses

- **Ranking loss:** a RankNet ranking term on consecutive expert pairs does not improve planning.
- **Label quantity:** more expert episodes barely help, because expert paths overlap (29.6%
  coverage at 4× labels).
- **Corrected:** "conv-AE features do not transfer across layouts" was largely a small-head effect.
- **Corrected:** "C (mixed) is better than B" does not hold in closed loop (C − B +0.012).
- **Earlier deployed-agent figures:** some first-action-optimality numbers are below the
  constant-value baseline (0.37–0.40 on visited states). The baseline is now always reported.
- **Process deviation, recorded:** the score-reproduction tolerance was raised from 1e-4 to 1e-3
  after a failure. All 20,953 decisions were reproduced exactly.
- **V1 (blocked-window oversampling):**
  - blocked decoding improved only modestly (0.66 → 0.72) and other transition classes degraded;
  - no closed-loop improvement at any horizon (head A; H = 4 +0.014, H = 8 +0.009, CIs include 0);
  - details in `docs/v1_failure_analysis.md`.
- **V2 (blocked step weight):** the same pattern; no closed-loop improvement. A perfect blocked-only correction gives only +0.04 success at H = 4 / 8.
  - **Corrected hypothesis:** blocked moves are a real dynamics error, but they are not what limits planning. Fixing them converts wall-bump loops into turning loops.

## 5. V1/V2 status (complete; `docs/dynamics_blocked_results.md`)

- **Primary criterion not met for either variant** (head A, H = 4 / 8).
  - Both improve blocked decoding (+0.065 / +0.071) and degrade clear-forward and turn decoding.
  - Closed-loop success is unchanged: V1 +0.014 / +0.009, V2 −0.028 / +0.019, all CIs including 0.
- **Counterfactual references (privileged, not achievable):**
  - perfect blocked-only correction (R-blocked): +0.045 / +0.040 at H = 4 / 8;
  - perfect dynamics (R-all): +0.433 / +0.727;
  - blocked share of the R-all gain: 0.10 / 0.06; the gap R-all − R-blocked is positive in 5/5 seeds.
  - **Non-blocked dynamics errors dominate the dynamics-related gap.**
  - A perfect blocked fix mostly converts wall-bump loops into turning loops.
- **Head C** is harmed by the new dynamics at H = 1 (−0.07, 0/5 seeds). It was fitted to the baseline dynamics.

## 6. Unresolved scientific questions

- **The R-all gap: answered (diagnostic).** Accumulated autoregressive drift dominates at H >= 4 (`docs/rollout_attribution_results.md`): teacher forcing recovers 61% / 76% of the decision gap, no single transition class more than 45%. Open: can a *learned* model reduce the drift? A value head trained on multi-step predicted latents does not recover decisions beyond one-step predicted-latent training; sibling ranking at depth 8 is near chance for every head (`docs/value_multistep_results.md`). A K = 8 rollout loss under the K = 4 protocol did not (`docs/dynamics_k8_results.md`: lower mean success at every H, significantly at H = 1 and 4 (H = 8: −0.040 [−0.101, +0.021]); one-step accuracy collapsed; 4/5 runs early-stopped at about 10% of the budget). Not established: whether a well-optimized or warm-started K = 8 model can reduce drift.
- **Remaining H = 1 failures:** what fixes the value-ranking failures of about half the wall bumps
  and all turning loops, which occur with correct predictions?
- **H ≥ 4:** can value robustness to *multi-step* predicted latents be learned? Heads B and C are
  trained on one-step predictions only.
- **Representation:** would a value-shaped representation reduce input shift? It would require
  retraining the dynamics.
- **Generality:** do the findings hold egocentrically (partial observability), with history
  models, and with labels obtainable without simulator access?

## 7. Next recommended experiment

See `docs/next_experiment_plan.md`, selected branch. Branch rules were fixed before the V2 and reference results.
Done: the multi-step rollout error attribution (accumulation dominates at H >= 4; turn errors matter most at H = 1).
Done: K = 8 vs K = 4 rollout-loss dynamics (negative, reading C; `docs/dynamics_k8_results.md`).
Done: multi-step predicted-latent value heads (`docs/value_multistep_results.md`): D ≈ B at H = 4 / 8 (primary not met), H = 1 worse (guardrail violated); D > D-true (exposure to predicted inputs matters, coverage alone does not). Cross-experiment synthesis: `docs/synthesis_table.md`.
Done: egocentric replication of predicted-latent value training (`docs/value_predicted_ego_results.md`): H = 1 success B − A +0.116 [+0.043, +0.189], 5/5, replicated (top-down +0.121); same environment, memoryless agent, no POMDP or memory claim.
Next: none started; to be decided after review.

## 8. Papers informing the direction

See `docs/literature_integration_memo.md`:
- **HIQL** (Park et al., NeurIPS 2023): the value signal-to-noise argument for action-level
  ranking, and hierarchical subgoals;
- **QRL** (Wang et al., ICML 2023): quasimetric value structure, local constraints and global
  separation;
- **Value-Guided JEPA** (Destrade et al., 2025): a value-shaped representation geometry, where
  separate training beats joint training.

## Hypotheses not yet tested

- **Optimizer's curse:** the planner is drawn to states whose value the head overestimates.
- **Mechanism of the success gain:** the predicted-latent heads help by reducing turning-loop
  entry at early decisions (descriptively supported, not causally tested).
- **Value-shaped geometry:** it would make V̂ less sensitive to dynamics errors in irrelevant
  directions.
- **Quasimetric structure:** it would fix "stay vs turn" ranking at blocked states.
