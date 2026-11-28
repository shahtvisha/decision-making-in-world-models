# Experiment configs

One YAML file per experiment. Each file contains **only** the keys that
differ from `configs/default.yaml`. Keys that do not exist in the default
are rejected.

```bash
python -m scripts.train_world_model --experiment configs/experiments/<name>.yaml [key.path=value ...]
```

Command-line overrides are applied last. Every run saves its fully resolved
config, so the result does not depend on remembering the command.

No experiment configs exist yet. The first ones will be created once the
environment, encoder, and evaluation conventions are decided
(see `research_log.md`).
