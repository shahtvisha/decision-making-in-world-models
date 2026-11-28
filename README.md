# Do Better Predictions Lead to Better Decisions?

**Evaluating Vision-Based World Models in Sequential Planning**

## Research overview

World models are usually judged by how well they predict future
observations. A prediction error matters for control, though, only when it
changes which action the agent selects. This project asks whether
decision-level measures of world-model error predict sequential-planning
failures better than conventional visual prediction metrics.

**Hypotheses.**
1. Models with comparable feature-prediction error can differ in their
   ability to rank candidate actions correctly.
2. Action-ranking errors are associated with greater cumulative regret and
   lower task success, particularly as planning horizons increase.

**Setup (from the proposal).**
- An image-based, discrete-action environment, likely a MiniGrid-style maze.
- A frozen pretrained visual encoder phi (initially DINOv2), and a
  lightweight action-conditioned latent dynamics model
  z_hat_{t+1} = f(z_t, a_t).
- Receding-horizon MPC toward a goal image.
- The agent sees only images. Simulator state is used only by evaluation and
  oracle components.

The model is evaluated at three levels:
- feature-prediction error
- action-ranking accuracy against simulator-evaluated oracle values
- closed-loop success and cumulative regret

These are measured across planning horizons, task difficulty, and random
seeds. A decision-aware planning intervention is a secondary, optional goal.

## Current status

**Architecture and foundational interfaces are in place. No experiments
yet.** The following are implemented and tested on synthetic inputs and a toy
gridworld:
- the metrics and oracle machinery
- exhaustive MPC
- the data containers and splits
- the config system

These are **not implemented** and raise `NotImplementedError` (see
`research_log.md` for the open decisions):
- the MiniGrid adapter
- the DINOv2 encoder
- the training loop
- the config-driven entry points

## Repository structure

```text
configs/             default.yaml (all settings, null = undecided) + experiments/
data/                local trajectory/feature storage (git-ignored except README)
experiments/         per-experiment documentation and result summaries
scripts/             thin CLI entry points (collect, train, evaluate)
tests/               unit/ and integration/ tests; toy_env.py test simulator
world_model/
├── envs/            interface.py (agent-facing) | privileged.py (simulator contract, evaluation only)
├── models/          encoder.py (phi) | dynamics.py (f, rollout) | world_model.py (composition)
├── planning/        mpc.py (enumeration, plan, MPCAgent) | objectives.py (goal-conditioned scores)
├── data/            trajectory.py (container, .npz I/O) | dataset.py (group splits, windows) | collection.py
├── training/        train_dynamics.py (contract only)
├── evaluation/      prediction | ranking | oracle | regret | rollout (closed-loop harness)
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

Requires Python >= 3.11.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

No MiniGrid or DINOv2 dependency has been added yet.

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

All four currently stop with `NotImplementedError`, which states what is
missing.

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
