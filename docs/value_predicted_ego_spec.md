# Egocentric replication of predicted-latent value training (A-ego vs B-ego): specification

Status: approved 2026-11-30; written before any egocentric value head was trained or evaluated.
Original experiment: `docs/value_predicted_spec.md`, `docs/value_predicted_results.md`,
`docs/closed_loop_eval_results.md` (top-down: B − A closed-loop success at H = 1 +0.121 [+0.067, +0.175], 5/5 seeds).

## Claim scope

An **observation-regime replication** of the predicted-latent value-training effect, under egocentric (partially
observed) frames, in the **same** MiniGrid environment (SimpleCrossingS9N2), with the same layouts, splits and
evaluation episodes. It is **not** evidence of general POMDP competence, memory, or generalization to a new
environment. The agent is memoryless (single-frame encoder and dynamics, receding-horizon planner).

## Conditions (only the value head's training input differs)

- **A-ego:** value head trained on the true egocentric latent of the successor, z(s′) = φ(o_ego(s′)).
- **B-ego:** value head trained on the one-step prediction ẑ′ = f(φ(o_ego(s)), a) of the frozen egocentric
  `current_K4` dynamics.
- **Not trained:** C (skipped by configuration), D, D-true.
- **Frozen, per seed:** the core-suite egocentric encoder, `current_K4` dynamics, termination head, planner
  (exhaustive MPC, same objective). No retraining, no checkpoint selection. Hashes recorded before and after.
- **Identical between A-ego and B-ego** (asserted): parents, actions, targets V\*(s′), example count and order,
  architecture `ValueHead(64, [128, 128])`, Adam lr 1e-3, batch 256, ≤ 300 epochs, patience 15 on the condition's
  own validation loss, `seed_everything(seed)` before building each head, the same loader seed.
- **Data:** the existing start-state parents (`data/core_s9n2_topdown_start_labels_v1`), used only as
  (layout, pose): 22,100 train / 4,484 validation states. Audited: every parent lies in the egocentric train / val
  layouts (none in test); the egocentric and top-down splits have identical layouts (244 / 54 / 54). The labels
  were collected in a top-down run, but only poses are used; inputs are rendered egocentric frames.
- **Targets:** exact oracle V\*(s′) (PoseGraph), training and evaluation only. Terminal successors excluded and
  blocked forward kept (s′ = s), as in the original.

## Observation aliasing (documented in advance)

36% of poses (mean over 40 validation layouts) share their egocentric frame with at least one other pose of the same
layout. Identical inputs then carry different targets, which gives an irreducible value error for **both** heads.
This is what partial observability means here. It lowers both heads' ceilings and can shrink any B − A difference.

## Evaluation

- **Closed loop:** A-ego and B-ego, the same 200 paired held-out episodes per seed as the top-down evaluation
  (identical episode list, verified), H = 1 / 4 / 8.
- **Fixed states:**
  - the original one-step held-out diagnostics on predicted and true successor latents (sibling ranking at
    |Δd| = 1 and overall, one-step greedy Q\*-optimality, regret, value RMSE / bias / calibration slope);
  - first-action Q\*-optimality and regret of the deployed objective at H = 1 / 4 / 8 on the 1,000 held-out states
    of the rollout attribution sample (same layouts and sample seed);
  - prediction diagnostic: one-step latent error of the frozen dynamics on the held-out successors
    (‖ẑ′ − z(s′)‖). Decoded pose accuracy is not used: nearest-pose decoding is ill-defined for aliased frames.
- **Unavailable, recorded as such:** visited-state sets and the A′ / s4 reference heads (never built for egocentric).

## Pre-registered criteria

Seeds are the replication unit (n = 5); per seed, the paired mean over the same episodes / states; mean [95% t-CI
over seeds]; all five seed-level differences reported.

- **Sole confirmatory primary outcome:** closed-loop success at **H = 1**, B-ego − A-ego.
  - **Replicated:** lower 95% CI bound > 0.
  - **Directionally consistent but inconclusive:** mean > 0, CI includes 0.
  - **Not replicated:** mean ≤ 0.
- **Secondary (descriptive, with CIs):** success and return at H = 4 / 8; the fixed-state metrics above (the
  original B spec's fixed-state primary, held-out one-step greedy optimality on predicted successors, is reported
  first among them).
- **Exploratory (no criteria):** aliased vs non-aliased start states (first-action optimality at H = 1 / 4 / 8;
  one-step greedy optimality); V\* variation among poses that share an egocentric frame.

## Gates (all before any training; stop and report on any failure)

1. **Frame audit:** per-pose rendered egocentric frames equal the dataset's stored frames (replayed trajectories).
2. **A / B identity:** identical parents, actions, targets, count and order; only the input differs.
3. **Targets:** equal PoseGraph V\* exactly; expert Monte Carlo cross-check as in the original.
4. **Evaluator reproduction:** with the core egocentric value head, the closed-loop evaluator must reproduce the
   core suite's logged egocentric run (`current_K4`, learned dynamics and value, H = 1, 30 episodes) on every
   quantity the log records: per episode env seed, success, length and return; per step steps-to-goal (exact) and
   regret V\*(s) − Q\*(s, a) (|Δ| ≤ 1e-12).
   - Correction made before running: the Phase 1 plan said "action for action", but the core log does not record
     actions. The per-step regret and steps-to-goal sequences are the strongest available fingerprint (the same
     kind of check that validated earlier value-diagnostics reruns against core logs). It is not literal action
     identity.
5. **No privileged inference input:** the deployed agent receives only the egocentric observation; the existing
   separation test and the evaluator's agent path are unchanged.
6. **Frozen models unchanged:** encoder, dynamics, termination and core value parameters hashed before and after.

## Compute

Local CPU, single-threaded jobs in parallel (about 10 min head training per seed, 45–75 min closed loop for
10 jobs, about 15 min fixed states). The Brown CPU cluster is not needed at this scale.

## Deliverables

`docs/value_predicted_ego_results.md` (primary result first, then secondary, then exploratory), tables, figure,
research-log entry, status update. No commit without approval.
