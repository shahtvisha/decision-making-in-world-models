# Configurations

YAML, following RayZer's approach: one shared default file plus explicit
overrides.

```text
configs/
├── default.yaml          # every setting, with null placeholders for undecided values
└── experiments/<name>.yaml   # only the keys that differ from default.yaml
```

Resolution order, implemented in `world_model/utils/config.py`:
`default.yaml` ← experiment file ← `key.path=value` command-line overrides.

- **Strict keys.** An override of a key that is not in `default.yaml` is an
  error. This catches typos that would otherwise be silently ignored.
- **No silent defaults.** `null` means undecided. Code reads required values
  with `require(config, "a.b")`, which raises on null.
- **Traceability.** Every run saves its fully resolved config next to its
  outputs (see `experiments/README.md`).

## Principles

1. **Experiments are explicit.** A run is fully determined by its config
   file plus overrides.
2. **Shared defaults stay separate from experiment overrides.** Experiment
   files contain only differences.
3. **No unnecessary duplication.** Never copy a whole config to change one
   value.
4. **Configs are reviewed like code.** Changing a shared default changes
   every experiment that uses it. Record such changes in `research_log.md`.

Secrets never go in configs. Use environment variables or a git-ignored
local file.
