---
name: research-implementation
description: Translate an approved research or experiment plan into working, tested code in small milestones. Use when the user asks to implement a component, method, baseline, or experiment that has an agreed plan. If no agreed plan exists, run research-planning first. Keeps scope to the agreed methodology, explicit configs, and tests at each step.
argument-hint: "[milestone or component to implement]"
---

# Research implementation

Implement `$ARGUMENTS` according to the agreed plan. Follow CLAUDE.md §E.

## Preconditions

- An agreed plan exists, recorded in `research_log.md` or agreed explicitly
  in the conversation. If not, stop and suggest `research-planning`.
- If the task implements a published method, have the paper available. Know
  which equations or algorithm steps the task covers.

## Steps

1. **Restate scope.** Summarize what will be built, what is explicitly out of
   scope, and which part of the plan it serves. Surface any ambiguity in the
   plan and ask. Do not resolve it by assumption.

2. **Inspect.** Read the existing code, configs, and tests the new code will
   touch. Reuse existing utilities rather than duplicating them.

3. **Design interfaces first.** Before writing logic, define:
   - module and file placement (and justify any new directory)
   - function and class signatures, with input/output shapes and dtypes
   - which config fields are needed, with their defaults, and where they live
   - any new dependency, with a justification. Ask before adding one.
   Present this briefly to the user when the design is non-trivial or deviates
   from the plan.

4. **Break into milestones.** Each milestone should be small and testable on
   its own, e.g. data loading → model forward pass with shape checks → loss on
   a toy batch → overfitting a tiny subset → full training loop → evaluation.

5. **For each milestone:**
   1. Implement the simplest correct version. No speculative features, flags,
      or generalization.
   2. Put hyperparameters in config, not in code.
   3. Document paper references and deviations in docstrings or comments
      (`.claude/rules/research-integrity.md`).
   4. Add tests under `tests/` or sanity checks: shape tests, comparisons with
      a naive reference, determinism under a fixed seed, tiny-overfit runs.
   5. Run the tests and report the actual results. If something fails, fix it
      or report it. Never paper over a failure.

6. **Verify.** For math-heavy components, apply `math-verification`. Before
   declaring the task done, apply `research-code-review` to the changes.

7. **Record.** If a meaningful implementation decision or deviation was made,
   offer to add it to `research_log.md`.

## Report

```
## Implemented          (files and what each does)
## Tested               (tests run, with actual results)
## Verified             (checks against the math/plan, and how)
## Decisions/deviations (with the reasoning)
## Not done / uncertain
## Suggested next milestone
```

Do not add features, refactors, or optimizations outside the agreed scope.
Mention them as suggestions instead.
