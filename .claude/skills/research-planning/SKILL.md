---
name: research-planning
description: Critically evaluate and refine a research idea or proposal before any implementation. Use when the user presents a research proposal, hypothesis, or new direction, or asks whether an idea is sound, what experiments are needed, or how to plan the work. Produces a critique and a concrete implementation and experiment plan. Does not write code.
argument-hint: "[proposal file, idea description, or topic]"
---

# Research planning

Evaluate the idea in `$ARGUMENTS` (or the proposal or idea under discussion).
The goal is an honest assessment and a concrete plan. Do not approve an idea
by default. Agreement must come out of the analysis.

## Steps

1. **Read the source material.** Read the proposal and any papers or code it
   references. Check `research_log.md` and `CLAUDE.md` for earlier decisions.
   If key information is missing, list it and ask. Do not fill the gaps with
   assumptions.

2. **Central research question.** State it in one or two sentences. Then
   state what result would count as a positive answer, a negative answer, and
   an inconclusive one. If the question is vague or not falsifiable, say so
   and propose a sharper version.

3. **Assumptions.** List every assumption the idea depends on: theoretical,
   about the data, about compute, and about the claims of prior work. Tag each
   as *established*, *published (cite)*, *hypothesis*, or *implementation
   choice*. Flag the ones that, if false, would invalidate the project.

4. **Does the methodology answer the question?** Trace the path from method
   to measurement to conclusion. Find gaps where a result could arise for
   reasons other than the hypothesis.

5. **Baselines, controls, metrics, confounders.**
   - Baselines: the strongest reasonable baseline as well as the obvious one.
   - Controls and ablations that isolate the claimed mechanism.
   - Metrics: do they measure what the question asks? Known pitfalls?
   - Confounders: model size, compute budget, data, tuning effort,
     preprocessing.

6. **Simpler alternatives.** Is there a simpler method, a smaller experiment,
   or an existing result that already answers the question? If so, recommend
   it, or explain why it is insufficient.

7. **Failure modes.** List technical, statistical, and practical ways the
   project could fail or mislead (instability, insufficient compute, metric
   gaming, leakage, an underpowered comparison). For each, give an early
   warning sign or check.

8. **Scope.** Split the work into *necessary* experiments (needed to answer
   the question) and *optional extensions*. Be strict.

9. **Plan.** Produce:
   - ordered milestones, each with a concrete deliverable and a sanity check
   - the main components and interfaces that will be needed (no code)
   - the experiment matrix for the necessary experiments
   - dependencies that will likely be required, with a justification for
     each
   - open questions that need the user's decision

## Output format

```
## Verdict
<one paragraph: is the idea sound as stated, what must change, and the confidence level>

## Research question
## Assumptions            (table: assumption | type | risk if false)
## Methodology assessment
## Baselines, controls, metrics, confounders
## Simpler alternatives
## Failure modes          (table: failure | warning sign | mitigation)
## Necessary vs optional experiments
## Implementation and experiment plan
## Open questions for the user
```

After the user agrees on a plan, offer to record it in `research_log.md`.
Do not start implementing from this skill. Implementation goes through
`research-implementation`.
