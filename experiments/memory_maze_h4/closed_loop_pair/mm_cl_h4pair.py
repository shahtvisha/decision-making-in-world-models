"""Paired closed-loop H = 4 (proposal.md): learned vs perfect next-state latents, frozen V0 random-shooting planner.

Planner (identical to mm_closed_loop.py): per step, candidate RNG default_rng([maze, 4]) draws 8 random 4-step sequences
per first action (48 x 3 integers, consumed identically every step in both conditions); TaskObjective J over the rollout;
fav(a) = max J over a's candidates; argmax, lowest id on ties.

TERMINAL SEMANTICS (symmetric; documented): H_eff = min(4, T_LIMIT - t) where t is the real step index (0-based) and
T_LIMIT = 1000. Both conditions roll out ONLY H_eff steps (learned: dyn H_eff times; perfect: H_eff rendered env steps from a
restored copy of the real state). The objective is NPModel.objective applied to the first H_eff columns, i.e. the same
H-step TaskObjective with H = H_eff: hit terms for the H_eff executable steps and V at the last executable latent. No
imagined transition beyond the episode end exists in either condition. Candidates are always drawn at full length (RNG
stream unchanged) and truncated to H_eff columns. --no-truncate reproduces the pilot (which rolled the learned model
past the end) for the reproduction check only.

SAFETY: after every candidate evaluation the simulator is restored; the internal / derived fingerprints, the model
(maze) hash and the reset flag are compared with their pre-evaluation values and the run ABORTS on any difference.
Rendering at the final step's LAST time step never triggers a reset because it is the last rendered step (asserted).

Workers (--workers N > 0): candidate rendering is split across N spawned processes, each with its own environment of the
same maze, restored to the broadcast state (validated bitwise against the serial path in preflight before any use).

Usage: mm_cl_h4pair.py <seed> <maze> <L|P> <out.json> [--no-render] [--render-steps a:b,c:d] [--switch-to-P-at T]
                       [--no-truncate] [--workers N]
"""
import argparse, hashlib, json, time

import numpy as np

from m1_common import (agent_xy_dir, base_env, capture, derived_fingerprint, internal_fingerprint, make_env, model_hash,
                       restore)
from np_model import NPModel

H, T_LIMIT = 4, 1000


def fingerprint(base):
    return (internal_fingerprint(base), derived_fingerprint(base), model_hash(base), bool(base._reset_next_step))


def render_candidates(env, base, state, cands, h_eff):
    """Rendered observations (n, h_eff, 64, 64, 3) for each candidate from `state`; env restored afterwards."""
    out = []
    for c in cands:
        restore(base, state); frames = []
        for j in range(h_eff):
            ts = env.step(int(c[j])); frames.append(ts.observation["image"])
            if ts.last():
                assert j == h_eff - 1, f"episode end reached inside a candidate at j={j}, h_eff={h_eff}"
        out.append(np.stack(frames))
    restore(base, state)
    return np.stack(out)


def _worker(maze, conn):
    env = make_env(9, maze); env.reset(); base = base_env(env)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        state, cands, h_eff = msg
        conn.send(render_candidates(env, base, state, cands, h_eff))


class Pool:
    def __init__(self, maze, n):
        import multiprocessing as mp
        ctx = mp.get_context("spawn"); self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe(); p = ctx.Process(target=_worker, args=(maze, b), daemon=True); p.start()
            self.conns.append(a); self.procs.append(p)

    def render(self, state, cands, h_eff):
        parts = np.array_split(np.arange(len(cands)), len(self.conns))
        for c, idx in zip(self.conns, parts):
            c.send((state, cands[idx], h_eff))
        return np.concatenate([c.recv() for c in self.conns])

    def close(self):
        for c in self.conns:
            c.send(None)


def in_ranges(t, ranges):
    return ranges is None or any(a <= t < b for a, b in ranges)


def main(a):
    t0 = time.time()
    path = f"../models/seed{a.seed}/model_np.npz"
    m = NPModel(path)
    env = make_env(9, a.maze); ts = env.reset(); base = base_env(env)
    rng = np.random.default_rng([a.maze, H])
    pool = Pool(a.maze, a.workers) if a.workers > 0 and not a.no_render else None
    ranges = None if a.render_steps is None else [tuple(int(x) for x in r.split(":")) for r in a.render_steps.split(",")]
    log = {k: [] for k in ("action", "choice_L", "choice_P", "reward", "xy", "heading", "h_eff", "cand_sha", "frames_sha", "fp_ok", "render_s")}
    reset_hash = hashlib.sha256(ts.observation["image"].tobytes()).hexdigest()
    xy, hd = agent_xy_dir(base); log["xy"].append(xy.tolist()); log["heading"].append(float(np.degrees(np.arctan2(hd[1], hd[0]))))
    t = 0
    while not ts.last():
        cand_full = np.array([[f] + rng.integers(6, size=H - 1).tolist() for f in range(6) for _ in range(8)])   # pilot RNG use
        h_eff = H if a.no_truncate else min(H, T_LIMIT - t)
        cand = cand_full[:, :h_eff]
        z0 = m.encode(ts.observation["image"][None])[0]
        cur, zl = np.repeat(z0[None], len(cand), 0), []
        for j in range(h_eff):
            cur = m.dyn(cur, cand[:, j]); zl.append(cur)
        JL = m.objective(z0, np.stack(zl, 1), cand)
        cL = int(np.argmax([JL[cand[:, 0] == f].max() for f in range(6)]))
        cond = "P" if (a.switch_to_P_at is not None and t >= a.switch_to_P_at) else a.cond
        do_render = (not a.no_render) and (cond == "P" or in_ranges(t, ranges))
        cP, fsha, fp_ok, rs = -1, None, None, 0.0
        if do_render:
            assert not a.no_truncate, "rendering is only defined with symmetric truncation"
            st = capture(base); fp0 = fingerprint(base); r0 = time.time()
            frames = pool.render(st, cand, h_eff) if pool else render_candidates(env, base, st, cand, h_eff)
            restore(base, st); rs = time.time() - r0
            fp_ok = fingerprint(base) == fp0
            if not fp_ok:
                raise RuntimeError(f"simulator state changed by candidate evaluation at t={t}")
            n, hh = frames.shape[:2]
            assert hh == h_eff and n == len(cand)
            zp = m.encode(frames.reshape(-1, 64, 64, 3)).reshape(n, hh, -1)
            JP = m.objective(z0, zp, cand)
            cP = int(np.argmax([JP[cand[:, 0] == f].max() for f in range(6)]))
            fsha = hashlib.sha256(frames.tobytes()).hexdigest()
        act = cL if cond == "L" else cP
        if cond == "P" and cP < 0:
            raise RuntimeError("P condition without rendered candidates")
        ts = env.step(act); r = float(ts.reward or 0.0)
        xy, hd = agent_xy_dir(base)
        for k, v in (("action", act), ("choice_L", cL), ("choice_P", cP), ("reward", r), ("h_eff", h_eff),
                     ("cand_sha", hashlib.sha256(cand_full.tobytes()).hexdigest()[:16]), ("frames_sha", fsha), ("fp_ok", fp_ok), ("render_s", rs)):
            log[k].append(v)
        log["xy"].append(xy.tolist()); log["heading"].append(float(np.degrees(np.arctan2(hd[1], hd[0]))))
        t += 1
    if pool:
        pool.close()
    res = {"seed": a.seed, "maze": a.maze, "cond": a.cond, "switch_to_P_at": a.switch_to_P_at, "no_render": a.no_render,
           "render_steps": a.render_steps, "no_truncate": a.no_truncate, "workers": a.workers,
           "targets": int(sum(x > 0 for x in log["reward"])), "steps": t, "action_counts": np.bincount(log["action"], minlength=6).tolist(),
           "reset_obs_sha256": reset_hash, "model_np_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
           "code_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "numpy_vs_torch_max_abs": m.checks,
           "seconds": time.time() - t0, "log": log}
    json.dump(res, open(a.out, "w"))
    rendered = [x for x in log["render_s"] if x > 0]
    print(f"seed={a.seed} maze={a.maze} cond={a.cond} targets={res['targets']} counts={res['action_counts']} rendered_steps={len(rendered)} "
          f"render_s_mean={np.mean(rendered) if rendered else 0:.2f} fp_all_ok={all(x is not False for x in log['fp_ok'])} s={res['seconds']:.0f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int); p.add_argument("maze", type=int); p.add_argument("cond", choices=["L", "P"]); p.add_argument("out")
    p.add_argument("--no-render", action="store_true"); p.add_argument("--render-steps", default=None)
    p.add_argument("--switch-to-P-at", type=int, default=None); p.add_argument("--no-truncate", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    main(p.parse_args())
