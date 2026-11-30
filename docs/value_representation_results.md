# Value representation, stage 1: results

Spec (written before any run, with the capacity-control addendum also written before the run):
`docs/value_representation_spec.md`. Tables: `docs/value_representation_tables.md`.
Raw outputs (git-ignored): `outputs/value_representation/`.

## Result

- **Pre-registered reading: the 64-d bottleneck loses value-relevant, layout-general
  information.** A value head on the encoder's pre-bottleneck conv grid, with dense labels,
  reaches **0.972 [0.955, 0.989]** one-step greedy optimality on held-out layouts.
  - That is above the symbolic state (0.943). The difference is −0.029 [−0.061, +0.003] in favour
    of the grid, though at unequal capacity.
- **Capacity explains part of the old gap.** The capacity-matched control (64-d input, hidden
  [792, 792], 680,329 parameters vs 680,321) reaches 0.901, against 0.801 for the core-suite head
  size:
  - **capacity alone:** +0.100 [+0.045, +0.156] (5/0);
  - **spatial information at equal capacity:** +0.071 [+0.042, +0.099] (5/0) held-out, +0.098
    [+0.052, +0.144] on visited H = 1 states.
- **Correction to an earlier conclusion.** The root-cause statement "the conv-AE features do not
  carry value across layouts" (`docs/value_rootcause_results.md`, interpretation 2) was largely an
  effect of the small head.
  - With more capacity the 64-d latent generalizes much better (0.901). The in-sample–held-out gap
    shrinks from 0.151 to 0.094.
  - The remaining gap to the grid (0.071) is the information the bottleneck discards.
- **With the existing expert labels (EXP), no representation is enough:** grid 0.650, wide 0.584,
  base 0.566. Label coverage remains necessary.

## Setup

- **Root-cause protocol unchanged:** the same value-head training, exact V\* labels {EXP, DENSE},
  5 seeds, one-step greedy optimality with true successors.
  - Held-out = the 50 labelled test layouts (6,904 poses); in-sample = the 219 training layouts.
- **AEGRID input:** the frozen conv map (64 × 9 × 9 = 5,184 features; one position per grid cell),
  standardized with training-layout statistics only.
- **Encoders:** the core-suite encoders, unchanged. Nothing else is trained.

**Trainable parameters:**

| head | input | hidden | parameters |
|---|---|---|---|
| AE (core suite) | 64 | [128, 128] | 24,961 |
| SYM | 247 | [128, 128] | 48,385 |
| AEGRID | 5,184 | [128, 128] | 680,321 |
| AE-wide (control) | 64 | [792, 792] | 680,329 |

## Validation

- **Grid features:** a unit test shows that the grid is exactly the input of the encoder's linear
  layer, i.e. `fc(grid)` equals the encoder's raw latent.
- **Smoke run:** a 1-epoch run checked the cells and the recorded parameter counts before the full run.
- **References:** reproduce the root-cause run (exact V\* 1.0, constant 0.476, original head 0.556 in seed 0).
- **Convergence:**
  - AEGRID × EXP converged in 3/5 seeds and AEGRID × DENSE in 4/5; the others hit the 300-epoch
    cap, so these are lower bounds on what the cells can reach;
  - all AE-wide cells converged.

## Results (one-step greedy optimality; mean [95% t-CI over seeds] (signs))

| cell | held-out layouts | training layouts (in-sample) | gap in − out | visited H = 1 |
|---|---|---|---|---|
| AE × EXP | 0.566 [0.486, 0.645] | 0.566 | 0.000 | 0.609 |
| AE-wide × EXP | 0.584 [0.498, 0.670] | 0.581 | −0.003 | 0.640 |
| AEGRID × EXP | 0.650 [0.616, 0.684] | 0.657 | +0.007 | 0.753 |
| SYM × EXP | 0.755 [0.733, 0.776] | 0.746 | −0.009 | 0.821 |
| AE × DENSE | 0.801 [0.759, 0.843] | 0.952 | +0.151 [+0.124, +0.178] | 0.793 |
| AE-wide × DENSE | 0.901 [0.882, 0.920] | 0.995 | +0.094 [+0.079, +0.109] | 0.868 |
| **AEGRID × DENSE** | **0.972 [0.955, 0.989]** | 0.997 | +0.025 [+0.012, +0.038] | **0.966** |
| SYM × DENSE | 0.943 [0.919, 0.968] | 0.981 | +0.038 | 0.952 |

**Per seed, held-out:**
- AEGRID × DENSE: 0.987, 0.960, 0.981, 0.978, 0.955.
- AE-wide × DENSE: 0.891, 0.916, 0.918, 0.884, 0.896.
- AE × DENSE: 0.854, 0.782, 0.784, 0.815, 0.770.

## Limitations and warnings

- **Value scale of the grid head.** RMSE is erratic (held-out RMSE up to 1.25 in one seed),
  because a small share of poses gets impossible values: |V̂| up to 29, while every V\* is ≤ 1.
  - The share is usually ≤ 0.25% of poses, but 3.7% in seed 3, whose EXP run did not converge.
  - Ranking (greedy, sibling) is barely affected. A planner that adds V̂ to rewards *would*
    exploit such values.
  - *Hypothesis:* grid features that are almost constant on training layouts are blown up by the
    standardization (std floor 1e-6) on new layouts. Not tested.
- **SYM vs AEGRID is at unequal capacity** (48k vs 680k parameters). A wide SYM head was not run.
- **These are value-head results on true successor states.** The grid is not a latent the dynamics
  model predicts. Using it for planning would require dynamics (and termination) in that space.
- **Labels:** DENSE uses privileged V\* labels. The deployable analogue (start-state labels) was
  tested with the 64-d AE input only.
- **Scope:** top-down only; one dataset; 5 seeds; uncorrected multiple contrasts.
