# Data

Local storage for trajectory files and cached encoder features. Everything in
this directory except this README is git-ignored.

## Intended layout (not yet created)

```text
data/
└── <dataset_id>/
    ├── train.npz, val.npz, test.npz   # world_model.data.trajectory format
    ├── metadata.json                  # environment, behavior policy, seeds, resolved config, git commit
    └── features/<encoder_id>/         # cached frozen-encoder features (same .npz format)
```

- A `dataset_id` names one collection run. Experiments refer to datasets by
  this id, which is how results are tied to data versions.
- Splits are made by environment seed / layout group, never by individual
  transition (see `world_model/data/dataset.py`).
- Trajectory files contain only agent-visible data: observations, actions,
  termination flags, and ids. They contain no rewards or simulator state.
- Data is regenerated with `scripts/collect_data.py`. That script is not
  implemented yet.
