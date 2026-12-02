"""Terminal-objective audit for the H = 4 driver (read-only; local).

Checks NPModel.objective (the frozen np_model.py used by both the pilot and the new driver) against:
  (1) a hand-written brute-force loop of  J = sum_{k<h} g^k A_k p_k g + g^h A_h V(z_h),  A_0 = 1, A_k = prod_{j<k}(1 - p_j),
      with CONTROLLED nonzero hit probabilities and terminal values, for h = 4, 3, 2, 1;
  (2) hand-computed closed-form numbers for one candidate;
  (3) the repository's torch TaskObjective (goal_reward = g, step_cost = 0, discount = g) with the REAL seed-0 weights on a
      real development anchor whose hit probabilities are large, for h = 4, 3, 2, 1;
  (4) the driver's truncated code path at H_eff = 4 vs the pilot (mm_closed_loop.py) code path: identical arrays.
Run: .venv/bin/python -m pytest outputs/memory_maze_dev/h4_closed_loop_pair/objective_audit -q -s
"""
import glob, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "outputs/cross_environment_mission/memory_maze/code"), str(ROOT)]
from np_model import NPModel                                     # noqa: E402

G = 0.99
HERE = Path(__file__).resolve().parent


def brute(p, v, g=G):
    """p: (h,) hit probabilities per step; v: terminal value. Direct transcription of the equation."""
    h = len(p); J = 0.0; alive = 1.0
    for k in range(h):
        J += g ** k * alive * p[k] * g
        alive *= 1 - p[k]
    return J + g ** h * alive * v


class Stub(NPModel):
    """NPModel with controlled heads: hit logit depends only on the step position (via a marker in the latent)."""
    def __init__(self, probs, values):
        self.probs, self.values = probs, values

    def hit_logit(self, z, a):
        pos = z[:, 0].astype(int)                                   # latent[0] encodes the rollout position
        p = self.probs[pos]
        return np.log(p / (1 - p))

    def value(self, z):
        return self.values[z[:, 1].astype(int)]                     # latent[1] encodes the candidate id


def stub_inputs(n, h):
    z0 = np.zeros(8); z0[0] = 0
    zs = np.zeros((n, h, 8))
    for k in range(h):
        zs[:, k, 0] = k + 1                                         # "before" latent at step k+1 has position k+1
    zs[:, :, 1] = np.arange(n)[:, None]
    return z0, zs, np.zeros((n, h), int)


def test_controlled_terminal_and_hit_terms():
    probs = np.array([0.30, 0.50, 0.20, 0.40, 0.10]); values = np.array([0.80, 0.55, 0.95])
    m = Stub(probs, values)
    for h in (4, 3, 2, 1):
        z0, zs, cand = stub_inputs(3, h)
        J = m.objective(z0, zs, cand)
        ref = np.array([brute(probs[:h], values[i]) for i in range(3)])
        print(f"h={h}: objective={J.round(10)} brute={ref.round(10)} terminal_discount=g^{h}={G ** h:.6f}")
        assert np.allclose(J, ref, atol=1e-12)
    # hand-computed, h = 2, candidate 0: p = (0.3, 0.5), V = 0.8
    hand = 0.99 * 0.3 + 0.99 * (0.7) * 0.5 * 0.99 + 0.99 ** 2 * (0.7 * 0.5) * 0.8
    z0, zs, cand = stub_inputs(3, 2)
    assert abs(m.objective(z0, zs, cand)[0] - hand) < 1e-12
    print(f"hand h=2: {hand:.10f}")
    # terminal discount is g^h, not g^4: changing only V changes J by g^h * A_h * dV
    for h in (1, 2, 3, 4):
        z0, zs, cand = stub_inputs(3, h)
        Ja = Stub(probs, values).objective(z0, zs, cand); Jb = Stub(probs, values + 1.0).objective(z0, zs, cand)
        A_h = np.prod(1 - probs[:h])
        assert np.allclose(Jb - Ja, G ** h * A_h, atol=1e-12), (h, Jb - Ja, G ** h * A_h)


def test_real_weights_vs_torch_TaskObjective_truncated():
    from world_model.models.dynamics import MLPDynamics
    from world_model.models.encoder import ConvEncoder
    from world_model.models.heads import TerminationHead, ValueHead
    from world_model.planning.objectives import TaskObjective
    m = NPModel(str(HERE / "model_np_seed0.npz"))
    ck = torch.load(ROOT / "outputs/memory_maze_dev/catastrophe_diag/ckpt/seed0/model.pt", weights_only=False)
    enc = ConvEncoder((64, 64), [32, 64, 64], 64); enc.load_state_dict(ck["encoder"]); enc.eval()
    dyn = MLPDynamics(64, 6, [256, 256], True); dyn.load_state_dict(ck["dynamics"]); dyn.eval()
    hit = TerminationHead(64, 6, [128, 128]); hit.load_state_dict(ck["hit"]); hit.eval()
    val = ValueHead(64, [128, 128]); val.load_state_dict(ck["value"]); val.eval()
    obj = TaskObjective(hit, val, goal_reward=G, step_cost=0.0, discount=G)
    # a real development-trajectory frame immediately before a recorded target hit (large hit probability for that action)
    d = np.load(sorted(glob.glob(str(ROOT / "outputs/memory_maze_dev/d3_h1/anch_102*.npz")))[0])
    t = int(np.flatnonzero(d["rewards"] > 0)[0]); a_hit = int(d["actions"][t])
    rng = np.random.default_rng(0)
    cand_full = np.array([[a_hit] + rng.integers(6, size=3).tolist() for _ in range(8)] + [[f] + rng.integers(6, size=3).tolist() for f in range(6) for _ in range(5)])
    z0 = m.encode(d["images"][t:t + 1])[0]
    for h in (4, 3, 2, 1):
        cand = cand_full[:, :h]                                       # the driver's truncation (H_eff = h)
        cur, zl = np.repeat(z0[None], len(cand), 0), []
        for j in range(h):
            cur = m.dyn(cur, cand[:, j]); zl.append(cur)
        J_np = m.objective(z0, np.stack(zl, 1), cand)
        with torch.no_grad():
            z0t = enc(torch.from_numpy(d["images"][t:t + 1]))[0]; ct = torch.from_numpy(cand).long()
            cur_t, zt = z0t.expand(len(cand), -1), []
            for j in range(h):
                cur_t = dyn(cur_t, ct[:, j]); zt.append(cur_t)
            J_t = obj(z0t, torch.stack(zt, 1), ct).double().numpy()
        # brute force on the numpy model's own heads
        befores = np.concatenate([np.repeat(z0[None, None], len(cand), 0), np.stack(zl, 1)[:, :-1]], 1)
        P = 1 / (1 + np.exp(-np.stack([m.hit_logit(befores[:, j], cand[:, j]) for j in range(h)], 1)))
        V = m.value(np.stack(zl, 1)[:, -1])
        J_b = np.array([brute(P[i], V[i]) for i in range(len(cand))])
        print(f"real h={h}: max p_hit={P.max():.3f}  max|np - brute|={np.abs(J_np - J_b).max():.2e}  max|np - torch TaskObjective|={np.abs(J_np - J_t).max():.2e}")
        assert P.max() > 0.3                                          # nonzero hit probabilities exercised
        assert np.allclose(J_np, J_b, atol=1e-12)
        assert np.allclose(J_np, J_t, atol=5e-5)                      # float32 torch vs float64-ish numpy


def test_driver_H4_path_equals_pilot_path():
    m = NPModel(str(HERE / "model_np_seed0.npz"))
    d = np.load(sorted(glob.glob(str(ROOT / "outputs/memory_maze_dev/d3_h1/anch_102*.npz")))[0])
    obs = d["images"][100]
    # pilot (mm_closed_loop.py lines 27-33) vs driver (mm_cl_h4pair.py lines 99-108) with the same RNG stream
    rng1, rng2 = np.random.default_rng([10200, 4]), np.random.default_rng([10200, 4])
    for _ in range(5):                                                # several consecutive steps of the stream
        cand_pilot = np.array([[a] + rng1.integers(6, size=3).tolist() for a in range(6) for _ in range(8)])
        z0 = m.encode(obs[None])[0]; cur, zs = np.repeat(z0[None], len(cand_pilot), 0), []
        for j in range(4):
            cur = m.dyn(cur, cand_pilot[:, j]); zs.append(cur)
        J_pilot = m.objective(z0, np.stack(zs, 1), cand_pilot)
        fav_pilot = np.array([J_pilot[cand_pilot[:, 0] == a].max() for a in range(6)])
        cand_full = np.array([[f] + rng2.integers(6, size=3).tolist() for f in range(6) for _ in range(8)])
        h_eff = min(4, 1000 - 100); cand = cand_full[:, :h_eff]
        cur, zl = np.repeat(z0[None], len(cand), 0), []
        for j in range(h_eff):
            cur = m.dyn(cur, cand[:, j]); zl.append(cur)
        J_drv = m.objective(z0, np.stack(zl, 1), cand)
        assert np.array_equal(cand_pilot, cand_full) and np.array_equal(J_pilot, J_drv)
        assert int(np.argmax(fav_pilot)) == int(np.argmax([J_drv[cand[:, 0] == f].max() for f in range(6)]))
    print("driver H_eff=4 path: candidates and J bitwise identical to the pilot path over 5 consecutive RNG steps")
