---
paths:
  - "**/*.py"
  - "**/*.ipynb"
---

# Python style

Specific conventions that support CLAUDE.md §B.

## Conventions

- Follow PEP 8. Use descriptive names: `num_views`, not `nv`. Math-style short
  names (`x`, `W`, `sigma`) are fine when they match a cited equation, but the
  docstring must say so.
- Add type annotations to public functions and wherever they clarify intent.
  Do not annotate trivial locals just to have annotations.
- Public functions and classes get docstrings that state purpose, arguments,
  return value, and raised errors. For array or tensor arguments, include the
  shape and dtype, e.g. `x: (B, N, D) float32`.
- Import order: standard library, third-party, local. No wildcard imports.

## Structure

- One responsibility per function. If a function needs section-header
  comments, split it.
- Pass configuration in explicitly. Do not read global state or environment
  variables deep inside library code.
- Prefer plain functions and small dataclasses. Add a class hierarchy or a
  registry only when there are at least two concrete implementations that
  need it.
- Entry-point scripts parse config and wire components together. Core logic
  lives in importable modules so it can be tested.
- Do not copy-paste blocks across files. Extract a function once the same
  logic appears a second time with the same meaning.

## Errors

- Validate inputs at module boundaries (config loading, data loading, public
  APIs) and raise informative errors that include the offending value or
  shape.
- Do not use a bare `except:`, and do not use `except Exception: pass`.
  Catch only exceptions you can handle meaningfully.
- Use `assert` for internal invariants during development (it is stripped
  under `-O`). Use explicit exceptions for user-facing validation.
- Never fall back silently to a default (e.g. CPU instead of GPU, a different
  dataset split). Either raise or log a clear warning.

## Comments

- Explain non-obvious math, numerical tricks, shape manipulations, and design
  decisions.
- Leave out comments that restate the code, commented-out code, and stale
  TODOs. A TODO needs enough context to be acted on.

## Notebooks

- Notebooks are for exploration and visualization. Move any logic that
  experiments depend on into modules.
