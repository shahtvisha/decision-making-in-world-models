"""Aggregate Experiment D (outputs/research_prep/observability_horizon/spec.md): gates, primary, secondaries, bootstrap, figure.

Reads runs/<mode>_seed<s>/{results.json, states.npz}; writes summary.json and fig_penalty.svg next to the spec.
Usage: python -m scripts.report_horizon_penalty --root outputs/research_prep/observability_horizon
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from world_model.evaluation.horizon_penalty import ATOL, classify, seed_interval

MODES, SEEDS, HORIZONS = ("egocentric", "topdown"), (0, 1, 2, 3, 4), (1, 2, 4, 8)


def load(root: Path) -> dict:
    runs = {}
    for m in MODES:
        for s in SEEDS:
            d = root / "runs" / f"{m}_seed{s}"
            runs[m, s] = {"results": json.loads((d / "results.json").read_text()), "a": dict(np.load(d / "states.npz"))}
    ref = runs["egocentric", 0]["a"]["state_id"]
    for k, r in runs.items():  # audit D: identical states for every seed and mode
        if not np.array_equal(r["a"]["state_id"], ref):
            raise AssertionError(f"state sample differs for {k}")
    return runs


def per_state_penalty(a: dict, h: int, cond: str = "learned") -> np.ndarray:
    return a[f"H{h}/{cond}/regret"] - a[f"H{h}/perfect/regret"]


def margin(fav: np.ndarray) -> np.ndarray:
    s = np.sort(fav, axis=1)
    return s[:, -1] - s[:, -2]


def bootstrap(runs: dict, layouts: np.ndarray, fn, num: int = 2000, seed: int = 0) -> list[float]:
    """Percentile 95% interval over layout resamples shared across seeds and modes (seeds fixed)."""
    keys = np.unique(layouts)
    idx = {k: np.flatnonzero(layouts == k) for k in keys}
    rng = np.random.default_rng(seed)
    vals = np.empty(num)
    for b in range(num):
        pick = np.concatenate([idx[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        vals[b] = fn(pick)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    runs = load(args.root)
    a0 = runs["egocentric", 0]["a"]
    out = {"states": int(len(a0["state_id"])), "layouts": int(len(np.unique(a0["layout"]))),
           "goal_in_view_share": float(a0["goal_visible"].mean()), "gate3": {}, "P": {}, "delta": {}, "teacher": {},
           "strata": {}, "latent_error": {}, "concentration": {}, "precision": {}, "runtime_seconds": {}}
    delta = {}
    for m in MODES:
        A = {s: runs[m, s]["a"] for s in SEEDS}
        out["runtime_seconds"][m] = [runs[m, s]["results"]["runtime_seconds"] for s in SEEDS]
        # Gate 3: perfect-dynamics optimal share at H = 8 minus uniform-random optimal share
        excess = [float(np.mean(A[s]["H8/perfect/regret"] <= ATOL) - np.mean(A[s]["H8/random_optimal_share"])) for s in SEEDS]
        g = seed_interval(excess)
        out["gate3"][m] = {**g, "random_optimal_share": float(np.mean(A[0]["H8/random_optimal_share"])),
                           "perfect_optimal_share": [float(np.mean(A[s]["H8/perfect/regret"] <= ATOL)) for s in SEEDS],
                           "pass": bool(g["mean"] >= 0.15 and g["ci95"][0] > 0)}
        out["P"][m] = {str(h): seed_interval([per_state_penalty(A[s], h).mean() for s in SEEDS]) for h in HORIZONS}
        out["P"][m]["levels"] = {str(h): {c: seed_interval([A[s][f"H{h}/{c}/regret"].mean() for s in SEEDS])
                                          for c in ("learned", "perfect", "teacher")} | {
                                     "random": float(np.mean(A[0][f"H{h}/random_regret"]))} for h in HORIZONS}
        delta[m] = np.array([per_state_penalty(A[s], 8).mean() - per_state_penalty(A[s], 1).mean() for s in SEEDS])
        out["delta"][m] = {**seed_interval(delta[m]), "reading": classify(tuple(seed_interval(delta[m])["ci95"]))}
        out["teacher"][m] = {str(h): {"P_teacher": seed_interval([per_state_penalty(A[s], h, "teacher").mean() for s in SEEDS]),
                                      "P_minus_P_teacher": seed_interval([(A[s][f"H{h}/learned/regret"] - A[s][f"H{h}/teacher/regret"]).mean()
                                                                          for s in SEEDS])} for h in (4, 8)}
        vis = a0["goal_visible"]
        out["strata"][m] = {name: {"n_states": int(mask.sum()),
                                   **{f"P_H{h}": seed_interval([per_state_penalty(A[s], h)[mask].mean() for s in SEEDS]) for h in (1, 8)},
                                   "delta": seed_interval([per_state_penalty(A[s], 8)[mask].mean() - per_state_penalty(A[s], 1)[mask].mean()
                                                           for s in SEEDS])}
                            for name, mask in (("goal_in_view", vis), ("goal_not_in_view", ~vis))}
        out["latent_error"][m] = {c: [seed_interval([A[s][f"H8/latent_error/{c}"][:, k].mean() for s in SEEDS])["mean"] for k in range(8)]
                                  for c in ("learned", "teacher")}
        conc = []
        for s in SEEDS:
            p = per_state_penalty(A[s], 8)
            pos = np.sort(p)[::-1]
            top = pos[: int(np.ceil(0.05 * len(p)))].sum()
            conc.append({"share_nonzero": float(np.mean(np.abs(p) > ATOL)), "top5pct_share_of_sum": float(top / p.sum()) if p.sum() > 0 else None,
                         "sum": float(p.sum())})
        out["concentration"][m] = conc
        prec, d_ex = [], []
        for s in SEEDS:
            flag = np.zeros(len(a0["state_id"]), dtype=bool)
            for h in (1, 8):
                for c in ("learned", "perfect"):
                    flag |= margin(A[s][f"H{h}/{c}/fav"]) < 1e-4
            prec.append(float(flag.mean()))
            keep = ~flag
            d_ex.append(per_state_penalty(A[s], 8)[keep].mean() - per_state_penalty(A[s], 1)[keep].mean())
        out["precision"][m] = {"share_near_tie_states": prec, "delta_excluding_near_ties": seed_interval(d_ex)}
    dd = delta["egocentric"] - delta["topdown"]
    out["delta_diff_ego_minus_top"] = {**seed_interval(dd), "reading": classify(tuple(seed_interval(dd)["ci95"]))}
    layouts = a0["layout"]

    def boot_delta(m):
        return lambda idx: np.mean([per_state_penalty(runs[m, s]["a"], 8)[idx].mean() - per_state_penalty(runs[m, s]["a"], 1)[idx].mean()
                                    for s in SEEDS])
    out["bootstrap"] = {"egocentric": bootstrap(runs, layouts, boot_delta("egocentric")),
                        "topdown": bootstrap(runs, layouts, boot_delta("topdown")),
                        "ego_minus_top": bootstrap(runs, layouts, lambda i: boot_delta("egocentric")(i) - boot_delta("topdown")(i))}
    cle = json.loads(Path("outputs/closed_loop_eval/summary.json").read_text())["levels"]["all"]
    ego = json.loads(Path("outputs/value_predicted/egocentric_report/summary.json").read_text())["closed_loop"]
    out["closed_loop_A_success"] = {"topdown": {h: cle[h]["A"]["success"]["mean"] for h in ("1", "4", "8")},
                                    "egocentric": {h: ego[h]["A"]["success"]["mean"] for h in ("1", "4", "8")}}
    (args.root / "summary.json").write_text(json.dumps(out, indent=2))
    figure(out, args.root / "fig_penalty.svg")
    print(json.dumps({"gate3": {m: (round(out["gate3"][m]["mean"], 3), [round(x, 3) for x in out["gate3"][m]["ci95"]], out["gate3"][m]["pass"]) for m in MODES},
                      "delta": {m: (round(out["delta"][m]["mean"], 4), [round(x, 4) for x in out["delta"][m]["ci95"]], out["delta"][m]["reading"]) for m in MODES},
                      "delta_diff": (round(dd.mean(), 4), [round(x, 4) for x in out["delta_diff_ego_minus_top"]["ci95"]], out["delta_diff_ego_minus_top"]["reading"])}, indent=1))


def figure(out: dict, path: Path) -> None:
    """(a) P(H) by mode, seed mean with 95% t-interval and seed dots; (b) seed-level Delta by mode and their difference."""
    W, H = 1100, 470
    color = {"egocentric": "#257de0", "topdown": "#f47230"}
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="font-family:system-ui,sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#fff"/>',
         '<text x="24" y="30" font-size="18" font-weight="bold" fill="#191919">Planning penalty relative to a privileged perfect-dynamics reference</text>',
         '<text x="24" y="52" font-size="12" fill="#5f5f5f">P(H) = mean regret(learned dynamics) − regret(perfect dynamics), 1,000 fixed held-out states, value head A; '
         'mean and 95% t-interval over 5 seeds; dots = seeds. Fixed-state.</text>']
    allv = [v for m in MODES for h in HORIZONS for v in out["P"][m][str(h)]["ci95"] + out["P"][m][str(h)]["per_seed"]]
    lo, hi = min(min(allv), 0) - 0.002, max(allv) + 0.002
    x0, y0, w, h = 90, 90, 420, 300
    sx = {hh: x0 + i * w / 3 for i, hh in enumerate(HORIZONS)}
    sy = lambda v: y0 + h - (v - lo) / (hi - lo) * h  # noqa: E731
    o.append(f'<text x="{x0}" y="{y0 - 12}" font-size="14" font-weight="bold" fill="#191919">(a) P(H) by observation mode</text>')
    for t in np.linspace(lo, hi, 6):
        o.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#e4e4e4"/>'
                 f'<text x="{x0 - 8}" y="{sy(t) + 4:.1f}" font-size="11" fill="#5f5f5f" text-anchor="end">{t:+.3f}</text>')
    o.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="#8c8c8c"/>')
    for hh in HORIZONS:
        o.append(f'<text x="{sx[hh]:.1f}" y="{y0 + h + 20}" font-size="12" fill="#5f5f5f" text-anchor="middle">H = {hh}</text>')
    for j, m in enumerate(MODES):
        off = -8 if j == 0 else 8
        pts = " ".join(f"{sx[hh] + off:.1f},{sy(out['P'][m][str(hh)]['mean']):.1f}" for hh in HORIZONS)
        o.append(f'<polyline points="{pts}" fill="none" stroke="{color[m]}" stroke-width="2"/>')
        for hh in HORIZONS:
            st = out["P"][m][str(hh)]
            o.append(f'<line x1="{sx[hh] + off:.1f}" x2="{sx[hh] + off:.1f}" y1="{sy(st["ci95"][0]):.1f}" y2="{sy(st["ci95"][1]):.1f}" stroke="{color[m]}" stroke-width="2"/>')
            for v in st["per_seed"]:
                o.append(f'<circle cx="{sx[hh] + off * 2:.1f}" cy="{sy(v):.1f}" r="2.5" fill="{color[m]}" opacity="0.45"/>')
            o.append(f'<circle cx="{sx[hh] + off:.1f}" cy="{sy(st["mean"]):.1f}" r="5" fill="{color[m]}"/>')
        o.append(f'<text x="{x0 + w + 10}" y="{sy(out["P"][m]["8"]["mean"]) + 4:.1f}" font-size="12" fill="#191919">{m}</text>')
    # (b) Delta
    x1 = 650
    dv = [v for m in MODES for v in out["delta"][m]["per_seed"] + out["delta"][m]["ci95"]] + out["delta_diff_ego_minus_top"]["ci95"] + [-0.006, 0.006]
    lo2, hi2 = min(dv) - 0.002, max(dv) + 0.002
    sy2 = lambda v: y0 + h - (v - lo2) / (hi2 - lo2) * h  # noqa: E731
    o.append(f'<text x="{x1}" y="{y0 - 12}" font-size="14" font-weight="bold" fill="#191919">(b) Δ = P(8) − P(1), per seed</text>')
    o.append(f'<rect x="{x1}" y="{sy2(0.005):.1f}" width="380" height="{sy2(-0.005) - sy2(0.005):.1f}" fill="#f2f2f2"/>')
    o.append(f'<text x="{x1 + 384}" y="{sy2(0.005) - 4:.1f}" font-size="10" fill="#8c8c8c" text-anchor="end">±0.005 margin</text>')
    for t in np.linspace(lo2, hi2, 6):
        o.append(f'<text x="{x1 - 8}" y="{sy2(t) + 4:.1f}" font-size="11" fill="#5f5f5f" text-anchor="end">{t:+.3f}</text>')
    o.append(f'<line x1="{x1}" x2="{x1 + 380}" y1="{sy2(0):.1f}" y2="{sy2(0):.1f}" stroke="#8c8c8c"/>')
    cols = [("egocentric (primary)", out["delta"]["egocentric"], color["egocentric"]),
            ("top-down", out["delta"]["topdown"], color["topdown"]),
            ("ego − top (ΔΔ)", out["delta_diff_ego_minus_top"], "#5f5f5f")]
    for i, (lab, st, c) in enumerate(cols):
        cx = x1 + 60 + i * 130
        o.append(f'<line x1="{cx}" x2="{cx}" y1="{sy2(st["ci95"][0]):.1f}" y2="{sy2(st["ci95"][1]):.1f}" stroke="{c}" stroke-width="3"/>')
        for k, v in enumerate(st["per_seed"]):
            o.append(f'<circle cx="{cx + 14 + 3 * k:.1f}" cy="{sy2(v):.1f}" r="3" fill="{c}" opacity="0.5"/>')
        o.append(f'<circle cx="{cx}" cy="{sy2(st["mean"]):.1f}" r="6" fill="{c}"/>')
        o.append(f'<text x="{cx}" y="{y0 + h + 20}" font-size="12" fill="#191919" text-anchor="middle">{lab}</text>')
        o.append(f'<text x="{cx}" y="{y0 + h + 36}" font-size="11" fill="#5f5f5f" text-anchor="middle">{st["mean"]:+.4f} [{st["ci95"][0]:+.4f}, {st["ci95"][1]:+.4f}]</text>')
    o.append('<text x="24" y="455" font-size="11" fill="#5f5f5f" font-style="italic">The reference sees encoded true future views (privileged; in egocentric mode these can reveal unseen cells). '
             'P is a penalty relative to that reference, not pure prediction error.</text></svg>')
    path.write_text("\n".join(o))


if __name__ == "__main__":
    main()
