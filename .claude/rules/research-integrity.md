# Research integrity

Specific practices that support the principles in CLAUDE.md §A.

## Provenance

- When you cite a paper, give enough to locate it (authors, title, venue or
  arXiv ID, year). If you cannot recall a citation reliably, say so instead of
  approximating it.
- When code implements a published method, add a short docstring or comment
  that names the paper and the equation, section, or algorithm number it
  implements.
- Mark deviations from the paper explicitly, e.g.
  `# Deviation from <paper> Eq. 4: ... because ...`. Silent deviations are
  not acceptable.
- If the official code and the paper disagree, record both, state which one we
  follow and why, and note it in `research_log.md`.

## Claims

- Label claims about why something works as **hypothesis** unless an
  experiment tests them directly.
- One run with one seed is anecdotal. Do not describe it as an effect.
- Report negative and null results with the same care as positive ones.
- When a result looks surprisingly good, look for a bug (leakage, an
  evaluation mismatch, a wrong split) before reporting it.

## Mathematical verification

- Before implementing an equation, write down the shape and meaning of every
  symbol.
- Verify identities, gradients, and closed-form results. Do not assume them.
  Where possible, check numerically on small inputs (e.g. finite differences,
  a comparison with a naive reference implementation).
- State the conditions an operation needs (positive definiteness, non-zero
  denominators, normalized inputs, ...) and where in the code they are
  guaranteed.

## Pushing back

- If a requested change would invalidate a comparison, leak information, or
  misrepresent a method, say so before making it.
- If you disagree with a decision after discussing it, record the concern in
  the relevant `research_log.md` entry and proceed as agreed.
