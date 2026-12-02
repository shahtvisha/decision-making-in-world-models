"""Verified visual replay of one logged closed-loop episode (no planning; actions taken from the log).

Reconstructs the episode from the maze seed and the LOGGED action sequence, and verifies at every step:
  * reset observation hash == logged reset_obs_sha256;
  * reward == logged reward;
  * agent pose (agent_xy_dir) == logged xy / heading (exact float equality: the logs were produced by the same function).
Records the agent's actual 64x64 egocentric observations (authentic frames), and PRIVILEGED state for visualisation only:
maze free-cell layout, all target positions and colours, current-target index per step.
Usage: replay_episode.py <episode_log.json> <out.npz>
"""
import hashlib, json, sys, time

import numpy as np

from m1_common import agent_xy_dir, base_env, free_layout, make_env


def targets_xy(base):
    arena = base.task._maze_arena
    center = np.array([arena.maze.width - 2.0, arena.maze.height - 2.0]) / 2.0
    return np.array([base.physics.bind(t.geom).xpos[:2] / arena.xy_scale + center for t in base.task._targets])


def main(log_path, out):
    t0 = time.time()
    ep = json.load(open(log_path)); L = ep["log"]
    env = make_env(9, ep["maze"]); ts = env.reset(); base = base_env(env)
    reset_ok = hashlib.sha256(ts.observation["image"].tobytes()).hexdigest() == ep["reset_obs_sha256"]
    frames, xy, hd, tix, rew = [ts.observation["image"]], [], [], [int(base.task._current_target_ix)], []
    p, h = agent_xy_dir(base); xy.append(p.tolist()); hd.append(float(np.degrees(np.arctan2(h[1], h[0]))))
    pose_mismatch, reward_mismatch = 0, 0
    for i, a in enumerate(L["action"]):
        ts = env.step(int(a)); r = float(ts.reward or 0.0)
        frames.append(ts.observation["image"]); rew.append(r); tix.append(int(base.task._current_target_ix))
        p, h = agent_xy_dir(base); xy.append(p.tolist()); hd.append(float(np.degrees(np.arctan2(h[1], h[0]))))
        reward_mismatch += int(r != L["reward"][i])
        pose_mismatch += int(xy[-1] != L["xy"][i + 1] or hd[-1] != L["heading"][i + 1])
    res = dict(maze=ep["maze"], seed=ep["seed"], cond=ep["cond"], frames=np.stack(frames).astype(np.uint8), xy=np.array(xy), heading=np.array(hd),
               target_ix=np.array(tix), rewards=np.array(rew), actions=np.array(L["action"]), layout=free_layout(base),
               targets_xy=targets_xy(base), target_rgb=np.array([base.task._target_colors[i] for i in range(len(base.task._targets))]),
               reset_ok=reset_ok, pose_mismatch=pose_mismatch, reward_mismatch=reward_mismatch, steps=len(L["action"]),
               last_is_terminal=bool(ts.last()), seconds=time.time() - t0)
    np.savez_compressed(out, **res)
    print(json.dumps({k: (v if not isinstance(v, np.ndarray) else list(v.shape)) for k, v in res.items() if k not in ("frames", "xy", "heading", "target_ix", "rewards", "actions", "layout", "targets_xy", "target_rgb")}
                     | {"targets": int(sum(r > 0 for r in rew)), "logged_targets": int(sum(r > 0 for r in L["reward"]))}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
