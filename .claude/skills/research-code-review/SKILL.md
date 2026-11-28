---
name: research-code-review
description: Rigorous correctness-first review of research/ML code before a task is considered complete. Use after implementing or modifying code, before merging or running expensive experiments, or when the user asks for a review. Examines logic, math, tensor shapes, numerical stability, data handling, reproducibility, tests, unnecessary complexity, and silent failures, prioritizing serious correctness issues over style.
argument-hint: "[files, directory, or 'diff' for uncommitted changes]"
---

# Research code review

Review `$ARGUMENTS`. If it is empty or `diff`, review the uncommitted changes
(`git diff` and `git status`, including untracked files). Review as an
independent skeptic. Do not assume the code is correct because it runs or
because it was just written.

## Steps

1. **Context.** Find out what the code is supposed to do: the task, the plan
   in `research_log.md`, and the referenced paper or equations. Read the
   changed code and enough of its callers and callees to understand the data
   flow.

2. **Review in priority order.** Look for real defects first:

   1. **Logical correctness:** wrong control flow, off-by-one errors, wrong
      variables, unhandled cases, incorrect resume or step logic.
   2. **Mathematical correctness:** does the code match the formulation? For
      math-heavy code, apply the `math-verification` procedure to the
      relevant parts.
   3. **Tensor shapes and numerics:** unintended broadcasting, wrong reduction
      axes, dtype or device mismatches, unstable operations, mixed-precision
      hazards.
   4. **Data handling:** split leakage, wrong preprocessing at eval time,
      shuffling or ordering bugs, label misalignment, dataloader worker
      seeding.
   5. **Silent failures:** swallowed exceptions, silent fallbacks, NaN/inf
      propagation, config keys that are read but ignored (or set but never
      read), and paths that skip work without warning.
   6. **Train vs. eval behavior:** `train()`/`eval()` modes, `no_grad`,
      gradient accumulation, optimizer/scheduler step order.
   7. **Reproducibility:** hardcoded hyperparameters, unrecorded seeds or
      configs, nondeterminism (see `.claude/rules/experiments.md`).
   8. **Tests:** do the tests exist, do they exercise the risky logic, and do
      they assert the right things? Run them if possible and report the
      actual output.
   9. **Complexity:** unnecessary abstractions, duplication, dead code, and
      dependencies without a justification.
   10. **Style and readability:** per `.claude/rules/python-style.md`. Lowest
       priority.

3. **Check each finding.** For every potential issue, confirm it by tracing
   the code or by running a small check. Give a concrete failure scenario
   (input or state → wrong result). Drop findings you cannot substantiate, or
   mark them clearly as uncertain.

## Severity

- **Critical:** produces wrong results or invalidates experiments, possibly
  silently.
- **Major:** a likely bug, a significant reproducibility gap, or a missing
  test for risky logic.
- **Minor:** maintainability, clarity, or small inefficiencies.
- **Nit:** style. Report it briefly, or skip it.

## Output format

```
## Summary     (overall assessment and whether the code is ready)
## Findings    (most severe first: severity | file:line | issue | failure scenario | suggested fix)
## Tests       (what was run, with the actual result; what is missing)
## Verified    (what was checked and found correct, and how)
## Uncertain   (what could not be verified)
```

Do not apply fixes unless the user asks. A task is not complete while any
Critical or Major finding is unresolved, unless the user explicitly accepts
it.
