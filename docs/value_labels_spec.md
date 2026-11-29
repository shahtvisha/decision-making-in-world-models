# Deployable dense value labels: specification

Status: written 2026-11-29, before implementation. This is step 1 of the plan in
`docs/value_rootcause_results.md` (approved).

## Question

The root-cause experiment found that labelling every pose (privileged V\*) raises the AE value
head's one-step greedy optimality on held-out layouts from 0.566 to 0.801. Redistributing the
same number of labels did not help.

**Can agent-visible labels obtained by the existing collection mechanism, in larger numbers on
the same layouts, recover that gain?**

## What changes, and what does not

- **New data:** more goal-directed episodes of the *existing* kind on the *same* training (and
  validation) layouts. Each episode is:
  - a random goal-connected start;
  - U{0..16} uniformly random actions;
  - then the shortest-path expert to the goal (`PrefixedExpertPolicy`).
- **Labels:** the Monte Carlo return of the expert segment, computed from recorded rewards. These
  are the same agent-visible labels as before; no simulator value is used.
- **Layouts:** only the 219 training layouts (and 49 validation layouts) that already have expert
  labels, identified by layout content.
  - New env seeds come from outside the core-suite range ([5000, 20000)). A seed is used only if
    its layout is one of these; seeds with other layouts are skipped.
  - Layout-disjointness from the test split is therefore preserved, and the layout count stays
    fixed: this is *not* data scaling across layouts.
- **Balance:** episodes are assigned round-robin over layouts (sorted by layout key), each with a
  fresh seed (a new start pose).
- **Fixed:** encoder, termination head, dynamics (`current_K4`), planner, task, test split.
- **Retrained:** only the value head, with the existing objective (`train_value_head`,
  weight 0), the existing settings, and `seed_everything(seed)` before building.
- **Storage:** observations as in the core-suite datasets (about 16 kB per frame). Free disk is
  about 12 GB, so the largest budget is capped at +4×.

## Conditions (nested)

Budgets are **added** labelled states, in units of the base count (train 5,525; val 1,121):

| condition | train labelled states | validation labels (early stopping) |
|---|---|---|
| +0 | base EXP only (= baseline A′) | base EXP |
| +1× | base + about 5.5k new | base + 1× new |
| +2× | base + about 11k new | base + 2× new |
| +4× | base + about 22k new (total about 27.6k, close to DENSE's 30k) | base + 4× new |

- Smaller budgets are prefixes of the larger one: episodes are taken in collection order until
  the label budget is reached.
- **Check:** +0 must reproduce A′ (`outputs/value_ranking/.../w0/value.pt`) bit for bit; same
  data, initialization and order.

## Evaluation (held-out test layouts only; no decision uses them)

1. **Fixed states** (functions of `world_model/evaluation/value_rootcause.py`, AE input). For
   TestAll, expert test, visited H = 1 / 4 / 8, and train layouts:
   - one-step greedy optimality;
   - sibling ranking |Δd| = 1;
   - RMSE, calibration slope, MAE by steps-to-goal.
2. **Closed loop** with learned dynamics (`run_value_diagnostics --value-checkpoint`; the same
   30 episodes; H = 1 / 4 / 8), for **+4× only**, against A′ (closed-loop outputs of the ranking
   experiment):
   - success, per-step regret, executed-action optimality, oscillation;
   - each reported next to the constant-value baseline where it applies.

**References:**
- constant value (0.476 TestAll);
- AE × DENSE (privileged; 0.801);
- SYM × DENSE (0.943).

**Statistics:** per seed (5), differences within seed, mean [95% t-CI].

## Pre-registered criteria

- **Primary:** greedy optimality on TestAll and on visited H = 1, +4× minus +0. Both 95% CIs
  must exclude 0.
- **Recovery fraction:** (+4× − +0) / (AE × DENSE − AE × EXP) on TestAll, reported as is.
- **Closed loop:** reported separately. A planning improvement is not inferred from fixed-state
  metrics.
- **Budget curve:** reported in full; no budget is selected on test data.

## Caveats stated in advance

- **Expert segments converge on the goal,** so even many episodes label off-path poses (wrong
  headings, dead ends) less densely than DENSE. Partial recovery is a possible outcome, not a
  failure of the pipeline.
- **The representation limit found in the root cause is not addressed.** At best the AE head
  approaches AE × DENSE (0.80), not 0.9.
- **More data in total:** the comparison is at fixed layouts but not at a fixed transition
  budget. That is the point of the question (label quantity); it is stated, not hidden.
