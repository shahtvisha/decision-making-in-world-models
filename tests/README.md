# Tests

```bash
python -m pytest            # from the repository root; config in pytest.ini
python -m pytest tests/unit
```

- `unit/`: single functions and modules on small synthetic inputs (config,
  models, planning, metrics, data, utils, agent/privileged separation).
- `integration/`: oracle, regret, closed-loop MPC, and collection against
  hand-computed values on `toy_env.GridSim`, a tiny deterministic or
  stochastic gridworld. It is not a research environment.

`tests/` is a regular package (it has `__init__.py`) so that an unrelated
`tests` package installed in site-packages cannot shadow it.

## What to test

Prioritize tests that catch silent errors that would invalidate results:

- **Shapes and dtypes**, including batch size 1 and token-shaped features.
- **Mathematical correctness:** hand-computed cases, a naive reference
  implementation, limiting cases, gradient flow.
- **Determinism:** the same seed and config give the same result.
- **Data integrity:** split disjointness by group, windows that never cross
  episodes.
- **Information separation:** agent-side code never imports privileged
  modules.
- **Config handling:** unknown keys and unset placeholders raise errors.

## Conventions

- Tests must be fast and run without datasets, GPUs, or pretrained weights.
  Mark slow or GPU tests explicitly.
- When a tolerance is needed, justify it. Never loosen a tolerance to make a
  failing test pass without diagnosing the cause.
- Some integration tests *document failure modes* (e.g. terminal-only
  objectives oscillating). Their docstrings say so. Do not "fix" them by
  changing the expected behavior.
