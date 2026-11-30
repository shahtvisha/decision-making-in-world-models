# Do Better Predictions Lead to Better Decisions?

**Evaluating Vision-Based World Models in Sequential Planning**

## Research overview

**Research question.** How do errors in vision-based world-model
predictions affect sequential decision quality, particularly as the planning
horizon increases, in partially observed environments?

The aim is not the most accurate predictor. It is to find out whether
predictions support good decisions, how errors propagate through imagined
trajectories, and when longer-horizon planning helps or hurts. The full
protocol and literature positioning are in
[`docs/research_specification.md`](docs/research_specification.md).

**Hypotheses.**
1. Models with comparable feature-prediction error can differ in their
   ability to rank candidate actions correctly.
2. Action-ranking errors are associated with greater cumulative regret and
   lower task success, particularly as planning horizons increase.

**Setup.**
- MiniGrid SimpleCrossing with egocentric, partially observed RGB (primary),
  and top-down RGB for debugging; actions left, right, forward.
- A frozen conv-autoencoder encoder (DINOv2 later, after validation).
- A lightweight latent dynamics model z_hat_{t+1} = f(z_t, a_t); history
  models are the next milestone.
- Exhaustive receding-horizon MPC on a shared task objective (goal reward,
  step cost, discount, learned termination/value heads).
- The agent sees images and rewards only. Simulator state is used only by
  evaluation, oracles, and the data-collection expert.

The model is evaluated at three levels:
- feature-prediction error
- action-ranking accuracy against simulator-evaluated oracle values
- closed-loop success and cumulative regret

These are measured across planning horizons, task difficulty, and random
seeds. A decision-aware planning intervention is a secondary, optional goal.

## Current status

**MiniGrid pipeline implemented end to end; first smoke experiments run.**
The following are implemented and tested:
- the MiniGrid adapter, with exact oracles validated against the simulator
- layout-disjoint data collection
- conv-AE encoder, dynamics, and head training
- per-horizon prediction evaluation
- closed-loop planning evaluation with the full decision decomposition

Milestone 6 adds:
- the value × dynamics factorial diagnostics (privileged upper bounds);
- the observation-constrained reference agent and per-step stratification;
- linear probes;
- capacity-matched history dynamics;
- early stopping with convergence flags;
- a resumable multi-seed suite with seed-level aggregation (spec §12).

**Not implemented yet:** DINOv2, and history-conditioned heads.

See `research_log.md` for the current status and results.

## Repository structure

```text
configs/             default.yaml (all settings, null = undecided) + experiments/
data/                local trajectory/feature storage (git-ignored except README)
experiments/         per-experiment documentation and result summaries
scripts/             thin CLI entry points (collect, train, evaluate)
tests/               unit/ and integration/ tests; toy_env.py test simulator
world_model/
├── envs/            interface.py (agent-facing) | privileged.py (simulator contract)
│                    minigrid.py (adapter, PoseGraph exact oracle, expert, layout splits; privileged)
├── models/          encoder.py (ConvEncoder/Decoder) | dynamics.py (MLP, rollout) | heads.py | world_model.py
├── planning/        mpc.py (enumeration, plan, MPCAgent) | objectives.py (TaskObjective, goal distance)
├── data/            trajectory.py (.npz I/O) | dataset.py (group splits, windows) | collection.py (budgeted)
├── training/        loop | train_encoder | train_dynamics | train_heads | run (orchestration, reload)
├── evaluation/      prediction | ranking | oracle | regret | rollout (harness)
│                    prediction_experiment | planning_experiment (DecisionProbe)
└── utils/           config | reproducibility | checkpoint | logging
```

### Dependency flow

```text
utils <── models <── planning
envs.interface <── data
envs.privileged <── evaluation            (evaluation is the only consumer of privileged code)
scripts ──> data / training / evaluation entry points
```

`models`, `planning`, `data`, `training`, and `utils` never import
`envs.privileged` or `evaluation`. `tests/unit/test_separation.py` enforces
this rule. The agent pipeline therefore cannot access simulator state.
`evaluation` uses `planning` results only through objects passed to it at
runtime (e.g. `MPCAgent.last_plan`).

### Quantities the evaluation distinguishes

For a state s, goal image o_g, and candidate set C of length-H sequences:

| Symbol | Meaning | Code |
|---|---|---|
| J_model(c) | objective on learned-dynamics predictions (what MPC maximizes) | `planning.mpc.plan` |
| J_sim_latent(c) | same objective on phi(true future observations) | `evaluation.oracle.simulate_observations` |
| G_sim(c) | true open-loop return in the simulator (planning-aligned oracle) | `evaluation.oracle.open_loop_sequence_values` |
| Q_H^pi(s, a) | take a, then fixed policy pi for H-1 steps (proposal's oracle) | `evaluation.oracle.fixed_continuation_q` |

First-action values: V(a) = max over c with c_0 = a of J(c)
(`planning.mpc.first_action_values`).
- J_model vs. J_sim_latent isolates **dynamics** error.
- J_sim_latent vs. G_sim isolates **objective** error.

The two oracles are never treated as interchangeable.

## Environment setup

Requires Python >= 3.11. Use a project-local virtual environment, which
leaves any system or ROS conda environment untouched:

```bash
uv venv .venv --python 3.12          # or: python3 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest           # add -m "not slow" to skip the end-to-end test
```

`requirements.lock.txt` records the exact versions used for reported runs.

## Usage

Scripts run from the repository root as modules. They resolve the config
(`configs/default.yaml` ← `--experiment FILE` ← `key.path=value` overrides)
and call the corresponding package function:

```bash
python -m scripts.collect_data        --experiment configs/experiments/<name>.yaml
python -m scripts.train_world_model   --experiment configs/experiments/<name>.yaml
python -m scripts.evaluate_prediction --experiment configs/experiments/<name>.yaml
python -m scripts.evaluate_planning   --experiment configs/experiments/<name>.yaml
```

Probes, perfect-dynamics cells, and the reference agent (per seed):

```bash
python -m scripts.evaluate_diagnostics --experiment configs/experiments/<name>.yaml
```

**Core suite** (spec §12; resumable, skips stages whose outputs exist):

```bash
python -m scripts.run_core_suite --observation egocentric --seeds 0 1 2 3 4 --workers 5
python -m scripts.aggregate_core_suite            # -> outputs/core/results.{json,md}
# Brown CS cluster: one array task per (observation, seed), CPU only
sbatch -p <cpu_partition> --array=0-9 slurm/core_suite.sh
python -m scripts.plot_core_suite                 # -> outputs/core/figures/index.html (95% t-intervals over seeds)
```

**Inspection** (re-runs logged episodes, validates them against the logs, and
writes step-through HTML viewers). Episodes are chosen by a fixed seeded rule:
random successes and failures, plus the highest- and lowest-gap episodes.

```bash
python -m scripts.inspect_episodes --experiment configs/experiments/core_egocentric.yaml --horizon 8 \
    reproducibility.seed=0 logging.run_name=egocentric_seed0 logging.model_name=current_K4 \
    dynamics.history_length=1 training.dynamics.rollout_steps=4
# -> outputs/core/egocentric_seed0/models/current_K4/inspection/H8/index.html
```

**Value diagnostics** (`docs/value_diagnostics_spec.md`): collect per seed, then aggregate.

```bash
python -m scripts.run_value_diagnostics --experiment configs/experiments/core_topdown.yaml --horizons 1,4,8 \
    --out outputs/value_diagnostics/topdown_seed0 reproducibility.seed=0 logging.run_name=topdown_seed0 \
    logging.model_name=current_K4 dynamics.history_length=1 training.dynamics.rollout_steps=4
python -m scripts.report_value_diagnostics       # -> outputs/value_diagnostics/{results.json,tables.md,figures/}
```

**Local value ranking** (`docs/value_ranking_spec.md`): retrain the value head per seed over the λ grid
(seeds 0–4), apply the validation-only λ rule, evaluate at fixed states and in closed loop, then report.

```bash
python -m scripts.train_value_ranking --experiment configs/experiments/value_ranking_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.select_value_ranking_weight     # after all seeds -> outputs/value_ranking/selection.json
python -m scripts.eval_value_ranking --experiment configs/experiments/value_ranking_topdown.yaml --weight 0.003 \
    --out outputs/value_ranking/topdown_seed0/fixed_state reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.run_value_diagnostics --experiment configs/experiments/value_ranking_topdown.yaml --horizons 1,4,8 \
    --value-checkpoint outputs/value_ranking/topdown_seed0/w0.003/value.pt \
    --out outputs/value_ranking/topdown_seed0/closed_loop/w0.003 reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.report_value_ranking            # -> outputs/value_ranking/{results.json,tables.md,figures/}
python -m scripts.compare_reruns outputs/value_ranking outputs/value_ranking_rerun   # reproducibility check
```

**Value root cause** (`docs/value_rootcause_spec.md`; needs the value-diagnostics outputs for the visited states):

```bash
python -m scripts.run_value_rootcause --experiment configs/experiments/value_rootcause_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0     # repeat for seeds 0-4
python -m scripts.report_value_rootcause            # -> outputs/value_rootcause/{summary.json,tables.md,figures/}
```

**Added value labels** (`docs/value_labels_spec.md`; needs the ranking-experiment A' heads and the root-cause results):

```bash
python -m scripts.collect_value_labels --experiment configs/experiments/value_labels_topdown.yaml
python -m scripts.train_value_labels --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0     # repeat for seeds 0-4
python -m scripts.eval_value_labels --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.run_value_diagnostics --experiment configs/experiments/value_labels_topdown.yaml --horizons 1,4,8 \
    --value-checkpoint outputs/value_labels/topdown_seed0/m4/value.pt \
    --out outputs/value_labels/topdown_seed0/closed_loop/m4 reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.report_value_labels               # -> outputs/value_labels/{summary.json,tables.md,figures/}
```

**Start-state labels and value representation** (`docs/value_startlabels_spec.md`, `docs/value_representation_spec.md`):

```bash
python -m scripts.collect_start_labels --experiment configs/experiments/value_labels_topdown.yaml
python -m scripts.train_start_labels --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # repeat for seeds 0-4
python -m scripts.eval_start_labels --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.diagnose_value_input_shift --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.report_start_labels
python -m scripts.run_value_rootcause --experiment configs/experiments/value_rootcause_topdown.yaml \
    --section value_representation reproducibility.seed=0 logging.run_name=topdown_seed0
python -m scripts.report_value_representation
```

**Predicted-latent value training** (`docs/value_predicted_spec.md`; needs the start-state labels):

```bash
python -m scripts.run_value_predicted --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # repeat for seeds 0-4
python -m scripts.run_value_diagnostics --experiment configs/experiments/value_labels_topdown.yaml --horizons 1,4,8 \
    --value-checkpoint outputs/value_predicted/topdown_seed0/B/value.pt \
    --out outputs/value_predicted/topdown_seed0/closed_loop/B reproducibility.seed=0 logging.run_name=topdown_seed0   # A, B, C
python -m scripts.report_value_predicted
```

**Larger closed-loop evaluation** (`docs/closed_loop_eval_spec.md`; uses the predicted-latent heads):

```bash
python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # repeat for seeds 0-4
python -m scripts.report_closed_loop_eval          # -> outputs/closed_loop_eval/{summary.json,tables.md,figures/}
```

**Blocked-transition diagnostic** (`docs/blocked_transition_spec.md`; needs the closed-loop evaluation):

```bash
python -m scripts.run_blocked_transition --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # repeat for seeds 0-4
python -m scripts.report_blocked_transition        # -> outputs/blocked_transition_diagnostic/{summary.json,tables.md,figures/}
```

**Blocked-transition dynamics intervention** (`docs/dynamics_blocked_spec.md`):

```bash
python -m scripts.train_dynamics_blocked --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # baseline retrain + V1 + V2; repeat for seeds 0-4
python -m scripts.eval_dynamics_blocked --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # mechanism: semantics, MSE, first-bump persistence
R=outputs/dynamics_blocked/topdown_seed0; ARGS="reproducibility.seed=0 logging.run_name=topdown_seed0"
python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml --conditions A --horizons 1 \
    --dynamics-checkpoint $R/baseline_retrain/dynamics.pt --out $R/closed_loop/baseline_check \
    --compare-to outputs/closed_loop_eval/topdown_seed0 $ARGS                      # reproduction check
python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml --conditions A,C \
    --dynamics-checkpoint $R/v1_oversample/dynamics.pt --out $R/closed_loop/v1_oversample $ARGS   # same for v2_stepweight
python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml --conditions A \
    --agent blocked_oracle --out $R/closed_loop/ref_blocked $ARGS                 # and --agent perfect_dynamics -> ref_all
python -m scripts.report_dynamics_blocked
python -m scripts.analyze_v1_failure               # V1 failure analysis (reads completed outputs)
```

**Rollout error attribution** (`docs/rollout_attribution_spec.md`; diagnostic, uses the existing closed-loop runs):

```bash
python -m scripts.run_rollout_attribution --experiment configs/experiments/value_labels_topdown.yaml \
    reproducibility.seed=0 logging.run_name=topdown_seed0      # repeat for seeds 0-4
python -m scripts.report_rollout_attribution       # -> outputs/rollout_attribution/{summary.json,tables.md,figures/}
```

**K = 8 vs K = 4 rollout-loss dynamics** (`docs/dynamics_k8_spec.md`):

```bash
ARGS="reproducibility.seed=0 logging.run_name=topdown_seed0"; R=outputs/dynamics_k8/topdown_seed0   # repeat for seeds 0-4
python -m scripts.train_dynamics_k8 --experiment configs/experiments/value_labels_topdown.yaml $ARGS   # k4_check + k8
python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml --conditions A --horizons 1,4,8 \
    --dynamics-checkpoint $R/k8/dynamics.pt --out $R/closed_loop $ARGS
python -m scripts.run_rollout_attribution --experiment configs/experiments/value_labels_topdown.yaml --heldout-only \
    --dynamics-checkpoint $R/k8/dynamics.pt --out $R/rollout_attribution $ARGS
python -m scripts.report_dynamics_k8               # -> outputs/dynamics_k8/{summary.json,tables.md,figures/}
```

**Multi-step predicted-latent value heads** (`docs/value_multistep_spec.md`) and the cross-experiment synthesis:

```bash
ARGS="reproducibility.seed=0 logging.run_name=topdown_seed0"; R=outputs/value_multistep/topdown_seed0   # repeat for seeds 0-4
python -m scripts.run_value_multistep --experiment configs/experiments/value_labels_topdown.yaml $ARGS   # B_check, D, D_true
python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml --conditions B --horizons 1 \
    --heads-root outputs/value_predicted/topdown_seed0 --out outputs/value_multistep/gate_seed0 \
    --compare-to outputs/closed_loop_eval/topdown_seed0 $ARGS          # evaluator gate (exact reproduction of B)
for c in D D_true; do python -m scripts.run_closed_loop_eval --experiment configs/experiments/value_labels_topdown.yaml \
    --conditions $c --horizons 1,4,8 --heads-root $R --out $R/closed_loop_$c $ARGS; done
python -m scripts.eval_value_multistep --experiment configs/experiments/value_labels_topdown.yaml $ARGS  # fixed-state depths
python -m scripts.report_value_multistep           # -> outputs/value_multistep/{summary.json,tables.md,figures/}
python -m scripts.report_synthesis                 # -> outputs/synthesis/{summary.json,table.md,figure.svg}
```

**Egocentric replication of predicted-latent value training** (`docs/value_predicted_ego_spec.md`):

```bash
EXP=configs/experiments/value_predicted_egocentric.yaml; ARGS="reproducibility.seed=0 logging.run_name=egocentric_seed0"
R=outputs/value_predicted/egocentric_seed0                                       # repeat for seeds 0-4
python -m scripts.audit_egocentric_frames --out outputs/value_predicted/ego_gates/frame_audit.json   # frame gate
python -m scripts.run_closed_loop_eval --experiment $EXP --core-value-head --horizons 1 --num-episodes 30 \
    --compare-to-core outputs/core/egocentric_seed0/models/current_K4/planning/learned_dynamics_learned_value \
    --out outputs/value_predicted/ego_gates/core_seed0 $ARGS                     # evaluator gate
python -m scripts.run_value_predicted --experiment $EXP --conditions A,B $ARGS   # A-ego, B-ego (gates inside)
for c in A B; do python -m scripts.run_closed_loop_eval --experiment $EXP --conditions $c --horizons 1,4,8 \
    --out $R/closed_loop_$c $ARGS; done
python -m scripts.eval_value_multistep --experiment $EXP --heads A,B --no-attribution-check --out $R/fixed_states $ARGS
python -m scripts.report_value_predicted_ego       # -> outputs/value_predicted/egocentric_report/
```

Example single-run config: `configs/experiments/smoke_s9n2_egocentric.yaml`. Data goes to
`data/<dataset_id>/`, and models, features, and metrics go to
`outputs/<run_name>/`.

## Reproducibility

- Every run is defined by a config file plus explicit overrides. The resolved
  config is saved with its outputs.
- Run metadata records the git commit (with a dirty flag), the command,
  package versions, and the seed (`world_model/utils/reproducibility.py`).
- Oracle rollouts use explicit, derived seeds with common random numbers
  across candidates.
- Data splits are made by layout/seed group to avoid leakage between
  correlated episodes.
- Datasets, checkpoints, and run outputs are git-ignored. See
  `experiments/README.md` and `data/README.md` for how they are organized
  and referenced.
