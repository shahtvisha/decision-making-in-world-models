---
name: experiment-design
description: Design a new experiment or critically review an existing experiment, its results, or its evaluation protocol. Use when planning which runs to do, choosing baselines/ablations/metrics, interpreting results, deciding whether a result is meaningful, or diagnosing whether a negative result reflects the idea or a bug. Checks hypothesis alignment, confounders, baseline fairness, leakage, and statistical reliability.
argument-hint: "[hypothesis, experiment config, or results to review]"
---

# Experiment design and review

Apply this to `$ARGUMENTS`. In **design** mode (no results yet), produce an
experiment spec. In **review** mode (results exist), assess what the results
actually support.

## Steps

1. **Hypothesis.** State the hypothesis being tested and the prediction it
   makes. State the outcome that would falsify it. If the experiment cannot
   produce that outcome, say the experiment does not test the hypothesis.

2. **Variables.** List the independent variable(s), the dependent metric(s),
   and everything that must be held fixed. Check whether anything else varies
   along with the independent variable: parameter count, compute or steps,
   data seen, tuning effort, preprocessing, or code path.

3. **Baselines and fairness.**
   - Are the baselines strong and appropriate, or chosen to be easy to beat?
   - Same data, splits, budget, and evaluation code?
   - Comparable hyperparameter tuning effort? If not, state the asymmetry.
   - If numbers are taken from papers, is the setup really comparable?

4. **Controls and ablations.** Which ablations isolate the claimed mechanism?
   Is there a sanity control (random, trivial, or oracle baseline) that brackets
   the expected range?

5. **Metrics and protocol.** Does each metric measure what the hypothesis is
   about? Check the exact metric definitions and implementations, the
   aggregation (micro vs. macro, per-sample vs. per-batch), any known biases,
   and the evaluation settings (split, sample count, decoding/sampling, view
   or sample selection).

6. **Leakage.** Check for overlap between splits (including near-duplicates),
   statistics or vocabularies fitted on eval data, model selection on the test
   set, features that encode the target, and future information in
   sequential data.

7. **Statistical reliability.** Ask how many seeds there are and how large
   the variance is relative to the effect. Report mean ± std (or a CI) over
   seeds. Ask whether the comparison is powered to detect the claimed effect,
   and whether there are multiple comparisons or cherry-picked checkpoints or
   settings.

8. **Reproducibility.** Check that the config, seed, commit, and environment
   are recorded per `.claude/rules/experiments.md`, and that the run can be
   re-run from its saved metadata.

9. **Negative or unexpected results (review mode).** Before concluding the
   idea fails, rule out implementation failure:
   - Does the method beat trivial baselines and overfit a tiny subset?
   - Is the loss decreasing, and are the gradients non-zero where expected?
   - Do the components behave as intended in isolation
     (`math-verification`)?
   - Is the evaluation pipeline validated on a known-good model?
   - Were the hyperparameters reasonable for this method, not just copied
     from the baseline?
   Classify the result as: **supports**, **contradicts**, **inconclusive**, or
   **likely implementation issue**.

## Output format

Design mode:
```
## Hypothesis and falsifying outcome
## Experiment matrix   (run | varied factor | fixed factors | seeds)
## Baselines and controls
## Metrics and evaluation protocol
## Leakage checks
## Expected compute and priority order
## Risks and open questions
```

Review mode:
```
## What the results support    (with the confidence level)
## Issues                      (ordered by how much they threaten the conclusion)
## Missing controls / runs
## Classification: supports | contradicts | inconclusive | likely implementation issue
## Recommended next steps
```

Offer to record the conclusions, including negative results, in
`research_log.md`.
