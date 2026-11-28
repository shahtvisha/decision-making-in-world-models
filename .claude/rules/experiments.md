# Experiments and reproducibility

Specific practices that support CLAUDE.md §D. The concrete tooling (config
library, logging backend, output layout) is not yet chosen. It will be decided
after the research proposal is reviewed. Until then, follow these requirements
with the simplest mechanism that satisfies them.

## Configuration

- Every run is fully defined by a config file plus explicit command-line
  overrides. Nothing that affects results should live only in code or in a
  shell history.
- Save the fully resolved config (after overrides) with the run's outputs.
- Changing a default that affects earlier experiments must be a deliberate,
  logged decision. Prefer adding a new option.

## Run metadata

Each run's output directory should contain at least:

- the resolved config
- the random seed(s)
- the git commit hash, plus whether the working tree was dirty
- the versions of key dependencies (Python, the main frameworks, and
  CUDA/hardware if relevant)
- the command that launched the run

## Randomness

- Seed every RNG in use (Python, NumPy, and the framework's RNGs, including
  dataloader workers).
- Note any known sources of nondeterminism (e.g. non-deterministic GPU
  kernels) rather than claiming bitwise reproducibility.
- Report results over several seeds whenever a conclusion depends on small
  differences.

## Checkpoints

- A checkpoint must be sufficient to resume or evaluate: model state,
  optimizer and scheduler state, step/epoch, RNG state when resuming, and the
  config it was trained with.
- Checkpoints and other large artifacts are never committed (see
  `.gitignore`).

## Evaluation integrity

- Keep training and evaluation code paths separate. Evaluation must not
  modify model state (eval mode, no gradient updates, no statistics updates).
- Fix and record the evaluation settings: split, metrics and their exact
  definitions, preprocessing, number of samples, and decoding/sampling
  settings.
- Use the test split only for final reporting. Do model selection and
  hyperparameter tuning on validation data.
- Compare baselines under the same data, budget (steps, compute, tuning
  effort), and evaluation protocol. Report any asymmetry.
- Check for data leakage: overlap between splits, normalization statistics
  computed on test data, and features that encode the label.

## Recording

- Log meaningful experiments, including failed ones, in `research_log.md`
  with a pointer to the run directory and commit.
