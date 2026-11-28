---
name: math-verification
description: Independently verify that code faithfully implements a mathematical formulation, equation, or algorithm from a paper or spec. Use when implementing or reviewing a loss, model component, sampling procedure, optimizer, metric, or other math-heavy code, or when results look suspicious and the math might be wrong. Checks shapes, operations, numerical stability, and gradients, and proposes minimal sanity tests.
argument-hint: "[file/function to verify] [paper, equation, or algorithm reference]"
---

# Mathematical and algorithmic verification

Verify `$ARGUMENTS`. Work from the specification toward the code, not the
other way round. Do not reverse-engineer the "intended" math from the
implementation.

## Steps

1. **Establish the reference.** Find the source of truth: paper equations,
   pseudocode, or a spec the user agreed to. Quote or reproduce the relevant
   equations with their numbers. If no reliable reference is available, stop
   and ask. Do not verify against a guess.

2. **Symbol table.** For every symbol in the formulation, record its meaning,
   its shape, its domain or constraints (e.g. positive, normalized, in
   [0, 1]), and the variable that represents it in the code.

3. **Implementation requirements.** Translate the math into concrete
   requirements: which axis each reduction runs over, the broadcasting
   semantics, mean vs. sum, the normalization constants, the indexing
   convention (0- or 1-based, inclusive or exclusive), and conventions such as
   row- vs. column-major or a log base.

4. **Line-by-line comparison.** Walk through the code and check each
   operation against the requirements. Check especially:
   - shapes at every step (annotate them), and any implicit broadcasting
   - transposes, matrix-product order, and `reshape` vs. `permute`/`transpose`
   - the axes of reductions, softmax, and normalizations
   - sign errors, missing factors (1/2, 1/N, temperature), and off-by-one
     indexing
   - masking: applied before or after normalization, and the fill values
   - whether the paper's loss is per-sample, per-token, or per-batch, and
     whether the code averages the same way

5. **Numerical stability.** Look for log of values that may be zero, division
   by quantities that may be zero, exp overflow (use log-sum-exp, stable
   softmax/sigmoid), catastrophic cancellation, precision loss under fp16 or
   bf16, and epsilons that are inappropriately large or small, or placed
   wrongly.

6. **Gradients and differentiability.** Check for unintended `detach`, no-grad
   regions, or in-place ops that break autograd, non-differentiable operations
   where gradients are expected (argmax, rounding, indexing), stop-gradients
   that the method requires, and which parameters actually receive gradients.

7. **Train vs. inference.** Check that the behavior differs where the method
   says it should (dropout, normalization statistics, sampling vs. argmax,
   teacher forcing) and nowhere else.

8. **Discrepancies.** Classify each finding as:
   - **Bug:** contradicts the formulation.
   - **Deviation:** intentional or defensible, but must be documented.
   - **Ambiguity:** the reference itself is unclear. State the
     interpretations.
   - **Risk:** correct in principle, but numerically or practically fragile.

9. **Sanity tests.** Propose minimal tests that would catch the issues found,
   for example: a comparison with a naive loop-based reference, hand-computed
   small cases, known limiting cases (zero input, identity, a single element),
   invariances and symmetries, finite-difference gradient checks
   (`torch.autograd.gradcheck` in float64 when PyTorch is used), and shape
   tests on odd sizes (e.g. batch 1, non-square). Offer to write them.

## Output format

```
## Reference          (source + equations)
## Symbol table       (symbol | meaning | shape | constraints | code variable)
## Findings           (ordered by severity: Bug > Deviation > Risk > Ambiguity, each with file:line and explanation)
## Verified           (what was checked and found consistent, and how: read, hand-derived, or executed)
## Proposed sanity tests
## Remaining uncertainty
```

Mark each verified item as "checked by reading" or "checked by running".
Never claim a test passed unless it was executed.
