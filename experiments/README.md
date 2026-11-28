# Experiments

Documentation and small result summaries for each experiment. Large
artifacts (checkpoints, rollouts, raw metrics) live in `outputs/` (git-ignored).

## Organization

```text
experiments/<experiment_name>/
└── README.md     # question, hypothesis, config file, dataset id, evaluation
                  # protocol, run ids, results table, conclusion (incl. negative results)

outputs/<experiment_name>/<run_id>/       # generated, git-ignored
├── config.yaml          # fully resolved config
├── metadata.json        # git commit + dirty flag, command, package versions, seed
├── checkpoints/
└── metrics.jsonl
```

Every reported number must trace back to:

| Item | Where it is recorded |
|---|---|
| configuration | `outputs/.../config.yaml` (resolved) and `configs/experiments/<name>.yaml` |
| git commit | `metadata.json` (`git.commit`, `git.dirty`) |
| random seed | resolved config `reproducibility.seed` |
| checkpoint | `outputs/.../checkpoints/` path cited in the experiment README |
| dataset version | `data/<dataset_id>/`, cited in the experiment README |
| evaluation protocol | `evaluation.*` section of the resolved config, which names the oracle used |
| metrics | `metrics.jsonl`, summarized in the experiment README |

Results computed under different oracles (fixed-continuation vs.
planning-aligned) are always reported in separate, labelled columns.

No experiment-tracking service is used. Plain files are sufficient at this
scale. Reconsider if the number of runs makes manual comparison error-prone.
