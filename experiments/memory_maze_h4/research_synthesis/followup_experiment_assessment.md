# Follow-up experiment assessment (none launched)

## A. H = 4 trajectory replay (diagnostic)

**Estimand:** for each agent's own visited-state distribution, the per-state first-action decision quality of each
successor source:
- r(s, a) = max_a′ Q_R1(s, a′) − Q_R1(s, a) (fixed-reference regret in steps, capped), at s ~ d_L (states visited by
  the learned agent) and s ~ d_P (by the perfect agent);
- evaluated for a_L(s) and a_P(s) at the **same** s, which gives paired within-state contrasts on each distribution.

**What it can establish:**
- whether the perfect-source planner's decisions are worse *at the states it actually visits* (supporting a
  per-state account), or equal there (supporting a state-distribution / compounding account);
- whether the sources disagree more on d_P than on d_L.

**What it cannot establish:**
- optimal-policy regret (the reference is R1-conditioned);
- causal attribution of the closed-loop gap to specific decisions (compounding is not decomposed by single-step
  regret);
- anything beyond this planner.

**Faithfulness:**
- Deterministic: reset maze m, execute the logged actions with `env.step`.
- Validate per step that the pose equals the logged `xy` / `heading` and that the per-step candidate hash equals the
  logged `cand_sha`.
- Recompute J_L / J_P at sampled steps and require the recomputed choices to equal the logged `choice_L` (all
  episodes) and `choice_P` (P episodes).
- Determinism is verified within the E5 family (D1b, H = 1 / H = 4 preflights).

**Sampling (no selection bias):**
- a pre-registered systematic grid: every 10th step, t = 0, 10, …, 990 → 100 states per episode, the same for all
  episodes;
- weight episodes equally;
- analyse d_L and d_P separately, plus pooled.
- Do not condition on outcomes, contact or targets. A contact-state subset is reported only as a disclosed secondary
  analysis.

**Pairing:** the two sources are compared at identical states (paired). The distributions d_L and d_P differ; that
difference is the object of interest, not a nuisance.

**Common reference:** Q_R1(s, a) via R1 continuation is available at any state and is common to both sources. It is
valid as a common reference with the known R1 caveats (wedge tails; report caps 10 / 20 / uncapped).

**Needs:**
- the simulator on Hydra;
- rendering of 48 × 4 candidate frames at sampled steps (P scoring); R1 continuations (6 per sampled state);
- tests: pose / candidate replay fidelity, choice reproduction, fingerprint checks.

**Compute** (from measured unit costs): 8,000 sampled states × (192 renders × 0.058 s + 6 continuations × about
0.9 s + encode about 0.3 s) ≈ 36 single-thread hours, about 70 allocated CPU-h; under 1 h wall as an array.

**Necessity:**
- **Not necessary** for the primary claim C2, which is a closed-loop outcome.
- **Necessary** only if the paper claims the state-distribution mechanism (C3). Otherwise it is mechanistic
  enrichment.

## B. H = 8 with the existing frozen planner

- **Should not be run as a horizon test now.** At H = 8, candidate adequacy is worse than at H = 4: N = 128 C0 / rand
  0.65 and structured 0.87, while the pilot planner uses N = 8, which is worse still.
- An L-vs-P comparison at H = 8 would again measure a planner–dynamics interaction for a candidate-limited planner.
  Any H = 4 vs H = 8 difference would be confounded by candidate adequacy, candidate structure (7 random steps), the
  objective horizon and terminal weighting.
- **Conditions for an interpretable horizon comparison:**
  1. a candidate generator that passes G-cand at every compared H;
  2. matched candidate sets across H (e.g. the H = 4 candidates are prefixes of the H = 8 candidates, with common
     random numbers);
  3. horizon-specific objectives with identical terminal treatment (H_eff truncation, γ^H discounting) — audited, as
     for H = 4;
  4. a value function passing G-comp at each H;
  5. paired episodes with identical initial states and candidate streams, maze-cluster uncertainty, fresh mazes for
     confirmation.
- None of 1, 2 or 4 holds now.

## C. The one follow-up most valuable for the paper (if any)

**A confirmatory replication of C2 on fresh mazes** (identical frozen protocol, balanced seeds), not the replay or
H = 8. It addresses R2, the weakest link, directly.

**Cost:** about 350 allocated CPU-h and about 70–80 min wall (measured).
- The wall time could fall to about 40 min total if the 6-worker single-wave configuration
  (`proposal_6worker_benchmark.md`) is validated first; validation itself is about 5 min.
- A second configuration (e.g. a larger candidate set) would address R1, at about 2× the cost.
