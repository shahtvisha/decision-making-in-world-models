# Data

Local storage for trajectory files and cached encoder features. Everything in
this directory except this README is git-ignored.

## Layout

```text
data/
└── <dataset_id>/
    └── train.npz, val.npz, test.npz   # world_model.data.trajectory format; each file embeds
                                       # its metadata (resolved config, git commit,
                                       # transitions per behavior)
```

Cached encoder features live with the trained run, in `outputs/<run_name>/features/`.

- A `dataset_id` names one collection run. Experiments refer to datasets by
  this id, which is how results are tied to data versions.
- Splits are made by **layout content**: seeds are grouped by a hash of the
  wall/goal layout (`envs.minigrid.allocate_layout_seeds`). Never by seed
  range (S9N1 has only 42 distinct layouts), and never by transition.
- Trajectory files contain only agent-visible data: observations, actions,
  rewards, termination flags, the behavior policy name, and ids. They
  contain no simulator state. Evaluation recovers poses by deterministic
  replay (`envs.minigrid.replay_poses`).
- Data conditions (random / expert / mixed) use equal *transition* budgets.
- Regenerate with `python -m scripts.collect_data --experiment <config>`.
