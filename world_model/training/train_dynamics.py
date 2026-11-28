"""Dynamics training. Contract only; not implemented yet.

Planned responsibilities of `train(config)`:
  1. seed (`utils.reproducibility.seed_everything`), create the run directory,
     and save the resolved config and run metadata into it;
  2. load the train/val trajectory files. With a frozen encoder, features
     should be precomputed once and cached under an encoder identifier, so
     training never re-runs the encoder;
  3. build `WindowDataset`s and DataLoaders (worker seeding included);
  4. build the dynamics model and optimizer from config;
  5. run the training loop and validation, writing metrics to JSONL;
  6. save checkpoints with `utils.checkpoint.save_checkpoint`.

Open decisions, to be made before implementing:
  * the loss: one-step teacher forcing vs. multi-step rollout loss (DINO-WM
    trains with teacher forcing and a squared-L2 latent loss, Zhou et al.
    2025, Eq. 1). This choice directly shapes multi-step prediction error,
    so it interacts with the hypotheses;
  * the optimizer, schedule, batch size, and training duration;
  * the checkpoint-selection criterion. It must use validation data only.

This module must not import `world_model.evaluation` or
`world_model.envs.privileged`.
"""

from __future__ import annotations

from typing import Any


def train(config: dict[str, Any]) -> None:
    raise NotImplementedError(
        "Dynamics training is not implemented yet: loss, optimizer, and schedule are undecided. "
        "See the module docstring and research_log.md."
    )
