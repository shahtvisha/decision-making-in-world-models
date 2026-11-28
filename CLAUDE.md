# CLAUDE.md

Engineering instructions for this research repository. This file states the
overall principles. Focused guidance lives in `.claude/rules/`, and repeatable
workflows live in `.claude/skills/`.

## Project context

- **Project:** "Do Better Predictions Lead to Better Decisions? Evaluating
  Vision-Based World Models in Sequential Planning". See README.md for the
  hypotheses and the architecture, and research_log.md for decisions.
- **Status:** The architecture and foundational interfaces exist. The
  environment adapter, the encoder, training, and the experiment entry
  points are deliberately unimplemented until their open decisions are made
  (listed in research_log.md). Do not resolve those decisions by assumption.
- **Information separation (hard rule):** `models`, `planning`, `data`,
  `training`, and `utils` must never import `world_model.envs.privileged` or
  `world_model.evaluation`. Simulator state, rewards, and success flags are
  for evaluation and oracles only.
- **Oracles are not interchangeable:** the fixed-continuation oracle
  Q_H^pi and the planning-aligned oracle G_sim answer different questions.
  Always name the oracle a result was computed with.
- Run tests with `python -m pytest` from the repository root.
- Record meaningful decisions in `research_log.md` (see "Research log" below).

## A. Research integrity and critical reasoning

Correctness, logical soundness, and scientific validity come first.

- Do not agree with ideas or implementation decisions by default. Challenge
  any assumption that is mathematically, conceptually, or experimentally
  questionable, and explain why.
- Look for weaknesses, edge cases, confounders, and alternative explanations.
- Keep these four categories separate: **established facts**, **published
  findings** (with a source), **hypotheses**, and **implementation
  assumptions**.
- Never invent mathematical properties, research findings, citations, or
  experimental results. If you are unsure, say so.
- When implementing a published method, consult the original paper. Keep its
  actual methodology separate from our implementation choices.
- If an idea is fundamentally flawed, explain why before implementing it.
- Prefer the simplest approach that correctly answers the research question.

Intellectual honesty matters more than making an experiment look successful.
Details: `.claude/rules/research-integrity.md`.

## B. Software engineering principles

- Write simple, modular, readable code that an experienced research engineer
  would be comfortable maintaining.
- Avoid unnecessary abstractions, inheritance, design patterns, and
  dependencies. Do not optimize prematurely.
- Keep functions focused. Avoid giant scripts and duplicated code.
- Handle errors explicitly. Never ignore failures silently.
- Comments explain *why*: the reasoning, the math, the design decision. They
  should not restate the code.

Details: `.claude/rules/python-style.md`.

## C. Mathematical and ML correctness

Code that runs is not therefore correct. For every algorithm, check that the
code matches the intended equations and algorithm description. Pay particular
attention to:

- tensor shapes and dimensional consistency, including broadcasting
- matrix operations and their mathematical assumptions
- numerical stability and precision
- gradient flow and differentiability
- initialization and normalization
- dtypes and device placement
- loss functions and optimization procedures
- training vs. inference behavior (dropout, normalization statistics,
  `no_grad`)
- stochasticity and random seeds

Use the `math-verification` skill for a structured check.

## D. Research reproducibility

- Define experiments in explicit config files. Keep hyperparameters out of
  hardcoded training logic.
- Record seeds, the full resolved config, dependency versions, and the git
  commit (with a dirty-tree flag) alongside every run's outputs.
- Checkpoints carry enough metadata to resume training or evaluate.
- Keep training and evaluation separate. Make comparisons between methods
  fair and consistent.
- Do not add elaborate experiment-tracking infrastructure before the
  project's needs are understood.

Details: `.claude/rules/experiments.md`. See also `configs/README.md`.

## E. Implementation workflow

For every meaningful implementation task:

1. Understand the research objective and the specific task.
2. Inspect the existing code and documentation.
3. Understand the mathematical or conceptual foundations.
4. Identify assumptions, failure cases, and simpler alternatives.
5. Propose a concrete implementation plan.
6. Explain the important design decisions.
7. Implement in small, coherent steps.
8. Run the relevant tests and sanity checks.
9. Review the implementation independently for correctness
   (`research-code-review` skill).
10. Report what changed, what was verified, and what remains uncertain.

Discuss substantial methodology changes with the user before making them. If
something is ambiguous, ask instead of inventing an answer.

Skills that support this workflow:

| Stage | Skill |
|---|---|
| Evaluate or refine a research idea | `research-planning` |
| Design or critique an experiment | `experiment-design` |
| Turn an approved plan into code | `research-implementation` |
| Check math and algorithms against the source | `math-verification` |
| Review code before calling a task done | `research-code-review` |

## F. Communication

- Be technically precise and understandable.
- When proposing an approach, give the reasoning, the meaningful
  alternatives, the trade-offs, and the assumptions. State limitations
  plainly. Do not bury them.
- Keep three levels separate: **implemented** (code exists), **tested**
  (tests were actually run and passed), and **verified** (checked against the
  intended math or expected behavior). Never report a test as passing unless
  it was executed.

## Research log

`research_log.md` records meaningful research and implementation decisions,
including failed experiments and changes in direction, newest entries last.
It is not a daily activity diary. Update its "Current Status" section when
the phase changes.

## Repository hygiene

- Never commit secrets, API keys, datasets, checkpoints, or large generated
  artifacts. Check `.gitignore` before adding new output locations.
- Do not install packages, modify git history, or run destructive commands
  without asking.
- Commit only when asked.
