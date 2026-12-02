# Terminal-objective audit (H = 4 driver), 2026-12-01, about 19:55 EST

**Result:** PASS. No change to the objective; no jobs launched.

**What was run:**
- `test_objective_terminal.py`: 3 tests, passed; output in `test_output.txt`.
- Inputs: the frozen `np_model.py` (sha256 c450c362…, identical to the copy used on Hydra) and a read-only copy of the
  seed-0 `model_np.npz` (sha256 4adccd01…, identical to the preflight record).

## 1. The equation implemented (`np_model.py` lines 56–64)

```
n, h = cand.shape                                                  # h = number of rollout steps
before = concat(z0, zs[:, :-1])                                    # latent BEFORE each step k
p = sigmoid(hit_logit(before, cand))                               # p_k, (n, h)
alive = cumprod(concat(1, 1 - p[:, :-1]))                          # A_k = prod_{j<k} (1 - p_j)
disc = gamma ** arange(h)
alive_end = alive[:, -1] * (1 - p[:, -1])                          # A_h
return (disc * alive * p * gamma).sum(1) + gamma ** h * alive_end * value(zs[:, -1])
```

J(c) = Σ_{k=0}^{h−1} γ^k A_k p_k γ + γ^h A_h V(z_h), with A_0 = 1, A_k = Π_{j<k}(1 − p_j), and γ = 0.99.

## 2. Code path for H_eff = 4, 3, 2, 1 (`mm_cl_h4pair.py`)

- **Line 101:** `h_eff = min(4, 1000 − t)`.
- **Line 102:** `cand = cand_full[:, :h_eff]`.
- **Learned:** lines 105–107 roll the dynamics h_eff times, so zs has shape (48, h_eff, 64), then
  `objective(z0, zs, cand)`.
- **Perfect:** lines 122–123 encode the (48, h_eff) rendered frames, then `objective(z0, zp, cand)`.
- **Both conditions:** h = `cand.shape[1]` = **H_eff**.
- **Consequences:**
  - the hit terms have exponents γ^k for k < H_eff, with alive masks over the H_eff executed steps;
  - **the terminal value is discounted by γ^{H_eff}** (not γ^4) and weighted by A_{H_eff};
  - no term refers to a step beyond H_eff.

## 3. Numerical checks

| Test | Content | Result |
|---|---|---|
| Controlled heads (float64), h = 4, 3, 2, 1 | p = (0.3, 0.5, 0.2, 0.4); V = (0.80, 0.55, 0.95) for 3 candidates; objective vs brute-force loop | equal to 1e-12, e.g. h = 4: [0.94464679, 0.90430175, 0.96885381]; h = 1: [0.8514, 0.67815, 0.95535] |
| Hand computation | h = 2, p = (0.3, 0.5), V = 0.8: 0.99·0.3 + 0.99·0.7·0.5·0.99 + 0.99²·0.35·0.8 = **0.914463** | objective 0.9144630000 |
| Terminal discount | raising V by 1 changes J by exactly γ^h · A_h for h = 1, 2, 3, 4 | PASS (1e-12) |
| Real seed-0 weights, real pre-hit frame (max p_hit 0.997), h = 4, 3, 2, 1 | numpy objective vs brute-force loop on the same heads, and vs the repository's torch `TaskObjective` (γ, 0, γ) | max diff 1.2e-7 and 1.4e-7: float32 rounding (the numpy model is float32) |
| Driver H_eff = 4 vs pilot | same RNG stream; 5 consecutive steps | candidates and J **bitwise identical**; same argmax |

## 4. CPU accounting (measured in preflight)

**Per-component costs:**
- unrendered episode (learned): 54 s;
- per rendered step: render with 8 workers 1.62 s + encoding and objective of 48 × H frames 0.24 s;
- worker start-up: 46 s.

**Projections:**
- **Perfect episode ≈ 1,961 s = 0.54 h.**
- P: 40 × 16 CPUs × 0.54 h = **349 CPU-h**.
- L: 40 × 2 × 54 s = **1.2 CPU-h**.
- **Total ≈ 350 allocated CPU-h** (about 245–455 at ±30% node variance).

**Difference from the earlier ~320:** that figure used the render-only projection (1.62 s per step → 0.45 h, rounded
to 0.5 h). It omitted encoding and objective (0.24 s per step) and worker start-up. The corrected figure is about 9%
higher.

**AllocCPUS:** a `-c 16` request was allocated exactly 16 in preflight (job 260117). There is no hyperthread doubling,
because 16 is a whole number of cores.

**Wall:** 2 waves (concurrency limit 28) × about 33 min + queue ≈ **70–80 min**.
