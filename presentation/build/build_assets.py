"""Build the presentation's data file and videos from the H4 logs and verified simulator replays.

Sources of truth (read-only):
  * H4 closed-loop episode logs: outputs/memory_maze_dev/h4_closed_loop_pair/episodes/ep_s{seed}_{L|P}_{maze}.json
    (actions, rewards, agent xy/heading per step; written by mm_cl_h4pair.py during the experiment).
  * H4 pre-registered analysis output: .../h4_closed_loop_pair/results.json (aggregate statistics shown on slides).
  * Verified replays: replay/out/h4_s{seed}_{cond}_{maze}.npz (replay_episode.py; the actual 64x64 egocentric frames,
    plus privileged layout/targets for the top-down visualisation). A replay is used only if reset hash, every pose
    and every reward matched the log.
Every displayed number is either recomputed here from the logs (and asserted against the report) or copied from
results.json / the cited report. Outputs: data/deck_data.js, assets/video/*.mp4, assets/video/*.jpg.
Usage (from outputs/presentation_wm): ../../.venv/bin/python build/build_assets.py <ffmpeg>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H4 = ROOT.parent / "memory_maze_dev" / "h4_closed_loop_pair"
H1 = ROOT.parent / "memory_maze_dev" / "h1_closed_loop_pair"
# Schedule of the H4 experiment (mm_cl_h4_schedule.py): task t -> maze 10200 + t//2, two of the five seeds per maze.
SCHED = [(10200 + t // 2, (t // 2) % 5 if t % 2 == 0 else ((t // 2) + 2) % 5) for t in range(40)]
UPSCALE, FPS = 6, 40  # nearest-neighbour x6 keeps the true 64x64 pixels visible; 1000 steps -> 25 s


def load_log(seed, cond, maze):
    return json.load(open(H4 / "episodes" / f"ep_s{seed}_{cond}_{maze}.json"))


def episode_stats(log):
    """Targets, distinct grid cells (floor of grid xy) and path length (sum of per-step displacement), from the log."""
    xy = np.array(log["xy"])
    return dict(targets=int(sum(r > 0 for r in log["reward"])),
                cells=len({(int(x), int(y)) for x, y in xy}),
                path=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))


def pair_table():
    rows = []
    for maze, seed in SCHED:
        L, P = episode_stats(load_log(seed, "L", maze)["log"]), episode_stats(load_log(seed, "P", maze)["log"])
        rows.append(dict(maze=maze, seed=seed, **{k + "L": v for k, v in L.items()}, **{k + "P": v for k, v in P.items()}))
    return rows


def check_against_report(rows, res):
    """Assert the recomputed values equal the pre-registered analysis and the mechanism-diagnostic report."""
    m = res["metrics"]["targets"]
    tL, tP = np.mean([r["targetsL"] for r in rows]), np.mean([r["targetsP"] for r in rows])
    D = [r["targetsP"] - r["targetsL"] for r in rows]
    assert np.isclose(tL, m["mean_L"]) and np.isclose(tP, m["mean_P"]), (tL, tP)
    assert D == m["D_values"], "pair order / D values differ from results.json"
    cL, cP = np.mean([r["cellsL"] for r in rows]), np.mean([r["cellsP"] for r in rows])
    pL, pP = np.mean([r["pathL"] for r in rows]), np.mean([r["pathP"] for r in rows])
    # h4_mechanism_diag/report.md: cells 37.7 / 19.9, path 67.6 / 31.2 (rounded to 0.1)
    assert (round(cL, 1), round(cP, 1), round(pL, 1), round(pP, 1)) == (37.7, 19.9, 67.6, 31.2), (cL, cP, pL, pP)
    return dict(cellsL=cL, cellsP=cP, pathL=pL, pathP=pP)


def episode_payload(seed, cond, maze):
    """Per-step logged trajectory (+ privileged layout/targets from the verified replay)."""
    log = load_log(seed, cond, maze)["log"]
    rp = np.load(ROOT / "replay" / "out" / f"h4_s{seed}_{cond}_{maze}.npz")
    assert bool(rp["reset_ok"]) and int(rp["pose_mismatch"]) == 0 and int(rp["reward_mismatch"]) == 0, f"replay {seed}{cond}{maze} not verified"
    assert np.array_equal(rp["xy"], np.array(log["xy"])), "replay xy differs from log"
    return dict(xy=np.round(np.array(log["xy"]), 3).tolist(), heading=np.round(log["heading"], 1).tolist(),
                events=[i + 1 for i, r in enumerate(log["reward"]) if r > 0],  # frame index after the rewarded step
                target_ix=rp["target_ix"].tolist(), layout=rp["layout"].tolist(), target_pos=np.round(rp["targets_xy"], 3).tolist(),
                target_rgb=np.round(rp["target_rgb"], 3).tolist(),
                **episode_stats(log)), rp


def write_video(frames, path, ffmpeg, extra_frame=None):
    """Encode the actual simulator frames, upscaled with nearest-neighbour only (no interpolation, no edits)."""
    big = frames.repeat(UPSCALE, axis=1).repeat(UPSCALE, axis=2)
    h, w = big.shape[1:3]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=big.tobytes(), check=True)
    # posters taken from the encoded video by exact frame index (frame k = observation after k steps)
    for k, suffix in [(0, ""), (len(frames) - 1, "_last")] + ([(extra_frame, f"_f{extra_frame}")] if extra_frame is not None else []):
        out = path.with_name(path.stem + suffix + ".jpg")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-vf", f"select=eq(n\\,{k})", "-frames:v", "1", "-q:v", "2", str(out)], check=True)


def divergence_step(a, b, tol=0.05):
    """First frame index at which the two logged positions differ by more than tol grid units."""
    d = np.linalg.norm(np.array(a) - np.array(b), axis=1)
    idx = np.nonzero(d > tol)[0]
    return int(idx[0]) if len(idx) else None


def main(ffmpeg):
    res = json.load(open(H4 / "results.json"))
    rows = pair_table()
    agg = check_against_report(rows, res)
    sel = json.load(open(ROOT / "selection.json"))
    (ROOT / "assets" / "video").mkdir(parents=True, exist_ok=True)
    episodes, pairs_out = {}, {}
    for name, s in sel["selected"].items():
        key = f"{s['maze']}_s{s['seed']}"
        for cond in "LP":
            ep, rp = episode_payload(s["seed"], cond, s["maze"])
            episodes[f"{key}_{cond}"] = ep
            if name == "representative_median":
                # slide 5's static view shows the frame just after the first target event (event index + 2)
                write_video(rp["frames"], ROOT / "assets" / "video" / f"ego_{key}_{cond}.mp4", ffmpeg,
                            extra_frame=ep["events"][0] + 2 if cond == "L" else None)
        pairs_out[name] = dict(key=key, maze=s["maze"], seed=s["seed"],
                               diverge=divergence_step(episodes[f"{key}_L"]["xy"], episodes[f"{key}_P"]["xy"]))
    # H1 null: identical target counts per pair (from the H1 paired table)
    import csv
    h1 = list(csv.DictReader(open(H1 / "paired_episodes.csv")))
    h1_D = [int(r["D_targets"]) for r in h1]
    data = dict(
        h4=dict(pairs=rows, targets=res["metrics"]["targets"], n_pairs=res["n_pairs"], coverage=agg, checks=res["checks"],
                coverage_ci=dict(cells=[-17.8, -22.4, -13.2], path=[-36.4, -44.1, -28.2])),  # h4_mechanism_diag/report.md §2
        selection=dict(rule=sel["rule"], pairs=pairs_out),
        episodes=episodes, fps=FPS,
        h1=dict(n=len(h1_D), zero=sum(d == 0 for d in h1_D), pos=sum(d > 0 for d in h1_D), neg=sum(d < 0 for d in h1_D),
                noop_L=0.972, noop_P=0.966),  # noop shares: h1_closed_loop_pair/report.md line 46
        # MiniGrid S9N2 top-down, 5 seeds, success at H=8 [95% t-CI]: docs/synthesis_table.md
        minigrid=[dict(k="A", label="value head A", v=0.129, ci=[-0.048, 0.306]), dict(k="B", label="value head B", v=0.341, ci=[0.220, 0.462]),
                  dict(k="C", label="value head C", v=0.349, ci=[0.244, 0.454]), dict(k="D", label="value head D", v=0.358, ci=[0.254, 0.462]),
                  dict(k="R-all", label="perfect dynamics + head A", v=0.856, ci=[0.764, 0.948])],
    )
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "deck_data.js").write_text("window.DECK_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(json.dumps(dict(coverage=agg, pairs=pairs_out, h1=data["h1"]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
