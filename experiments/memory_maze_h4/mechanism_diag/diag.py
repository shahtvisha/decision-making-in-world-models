"""H = 4 mechanism diagnostic (EXPLORATORY; read-only). Why might true rendered futures hurt the frozen V0 random-shooting
planner? No training, no simulator, no Slurm.

Part T (exact): trajectory diagnostics from the 80 H = 4 closed-loop episode logs (pose, actions, rewards).
Part A (approximate proxy): component diagnostics on the pilot's fixed-state H = 4 anchors (120 anchors, 40 test
  mazes, behaviour states; read-only copies), which store for each of 48 candidates the TRUE rendered frames, the
  realised first-hit step and the realised R1-continuation value Q_R1 (an independent outcome). The same 5 numpy
  models (hashes = H = 4 preflight) score every candidate with learned latents (L) and with encoded true frames (P).
  Diagnostics: selection optimism (predicted J of the selected candidate minus its realised Q_R1, vs the average
  J - Q over all candidates), score spread, ranking quality (Spearman with Q_R1), hit-head calibration/discrimination,
  and leaf-latent distribution shift (k-NN distance to a reference set of behaviour latents, calibrated by a null of
  held-out behaviour latents).
Uncertainty: maze-cluster bootstrap (anchors grouped by maze; seeds averaged within maze first).
Usage: diag.py  (writes diag_results.json and plots/*.svg)
"""
import glob, json, os, sys

import numpy as np

ROOT = "/Users/tvishashah/research/decision-making-in-world-models"
DIAG = f"{ROOT}/outputs/memory_maze_dev/h4_mechanism_diag"
sys.path.insert(0, f"{ROOT}/outputs/cross_environment_mission/memory_maze/code")
from np_model import NPModel                                                  # noqa: E402

G, B = 0.99, 4000
rng = np.random.default_rng(7)
SCHED = [(10200 + t // 2, (t // 2) % 5 if t % 2 == 0 else ((t // 2) + 2) % 5) for t in range(40)]


def boot_cluster(values_by_cluster):
    """Mean over clusters' means; percentile CI from resampling clusters."""
    keys = list(values_by_cluster); v = np.array([np.mean(values_by_cluster[k]) for k in keys])
    bs = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(B)]
    return float(v.mean()), np.percentile(bs, [2.5, 97.5]).tolist()


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else np.nan


def auc(p, y):
    p, y = np.asarray(p), np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return np.nan
    r = np.argsort(np.argsort(p)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def svg_hist(series, path, title, bins=40, xlabel=""):
    """Minimal overlaid-histogram SVG (no plotting library available)."""
    allv = np.concatenate([np.asarray(v) for v in series.values()])
    lo, hi = np.percentile(allv, [0.5, 99.5]); edges = np.linspace(lo, hi, bins + 1)
    W, H, pad = 640, 360, 50
    hs = {k: np.histogram(np.clip(v, lo, hi), edges)[0] / len(v) for k, v in series.items()}
    ymax = max(h.max() for h in hs.values())
    colors = ["#1f6feb", "#d1242f", "#2da44e", "#8250df"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
           f'<text x="{W/2}" y="20" text-anchor="middle" font-size="14">{title}</text>',
           f'<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#555"/>',
           f'<text x="{W/2}" y="{H-12}" text-anchor="middle">{xlabel}</text>',
           f'<text x="{pad}" y="{H-pad+15}" text-anchor="middle">{lo:.3g}</text><text x="{W-pad}" y="{H-pad+15}" text-anchor="middle">{hi:.3g}</text>']
    for i, (k, h) in enumerate(hs.items()):
        pts = " ".join(f"{pad + (W-2*pad) * (j + .5) / bins:.1f},{H - pad - (H-2*pad-20) * h[j] / ymax:.1f}" for j in range(bins))
        out.append(f'<polyline fill="none" stroke="{colors[i]}" stroke-width="2" points="{pts}"/>')
        out.append(f'<text x="{W-pad-140}" y="{40 + 16*i}" fill="{colors[i]}">{k} (n={len(series[k])})</text>')
    out.append("</svg>")
    open(path, "w").write("\n".join(out))


# ------------------------------------------------------------------ Part T: closed-loop trajectories (exact)
def part_t():
    ep = lambda s, c, m: json.load(open(f"{ROOT}/outputs/memory_maze_dev/h4_closed_loop_pair/episodes/ep_s{s}_{c}_{m}.json"))  # noqa: E731
    feats = {}
    for m, s in SCHED:
        for c in "LP":
            L = ep(s, c, m)["log"]; xy = np.array(L["xy"]); a = np.array(L["action"])
            cells = {(int(x), int(y)) for x, y in xy}
            dxy = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            osc = np.mean([(a[i], a[i + 1]) in ((2, 3), (3, 2)) for i in range(len(a) - 1)])
            persist = np.mean(a[1:] == a[:-1])
            feats[(s, c, m)] = {"targets": int(sum(r > 0 for r in L["reward"])), "distinct_cells": len(cells), "path_length": float(dxy.sum()),
                                "left_right_oscillation": float(osc), "action_persistence": float(persist),
                                "forward_family_share": float(np.isin(a, (1, 4, 5)).mean())}
    out = {}
    for f in ("distinct_cells", "path_length", "left_right_oscillation", "action_persistence", "forward_family_share"):
        by_maze = {}
        for m, s in SCHED:
            by_maze.setdefault(m, []).append(feats[(s, "P", m)][f] - feats[(s, "L", m)][f])
        mean, ci = boot_cluster(by_maze)
        out[f] = {"L": float(np.mean([feats[(s, "L", m)][f] for m, s in SCHED])), "P": float(np.mean([feats[(s, "P", m)][f] for m, s in SCHED])),
                  "D_P_minus_L": mean, "ci95_maze": ci}
    # does exploration explain targets? (descriptive correlation across all 80 episodes)
    X = np.array([[feats[k]["distinct_cells"], feats[k]["targets"]] for k in feats])
    out["corr_distinct_cells_targets_all80"] = float(np.corrcoef(X[:, 0], X[:, 1])[0, 1])
    return out, feats


# ------------------------------------------------------------------ Part A: fixed-state H = 4 anchors (proxy)
def part_a():
    models = {s: NPModel(f"{DIAG}/inputs/models/model_np_seed{s}.npz") for s in range(5)}
    files = sorted(glob.glob(f"{DIAG}/inputs/anchors_v2/anchor_*.npz"))
    rec = []                                    # one record per (seed, anchor)
    hit_rows = []                               # (seed, maze, cond, k, p, y)
    leaves = {s: {"L": [], "P": []} for s in range(5)}
    for f in files:
        d = np.load(f); maze = int(d["seed"])
        for k in range(3):
            if f"a{k}/image" not in d:
                continue
            cand = d[f"a{k}/H4/candidates"]; frames = d[f"a{k}/H4/frames"]; hit = d[f"a{k}/H4/hit_step"]; Q = d[f"a{k}/H4/ref_value"].astype(float)
            for s, m in models.items():
                z0 = m.encode(d[f"a{k}/image"][None])[0]
                cur, zl = np.repeat(z0[None], 48, 0), []
                for j in range(4):
                    cur = m.dyn(cur, cand[:, j]); zl.append(cur)
                zL = np.stack(zl, 1); zP = m.encode(frames.reshape(-1, 64, 64, 3)).reshape(48, 4, -1)
                res = {"seed": s, "maze": maze, "anchor": k}
                for c, z in (("L", zL), ("P", zP)):
                    before = np.concatenate([np.repeat(z0[None, None], 48, 0), z[:, :-1]], 1)
                    p = 1 / (1 + np.exp(-np.stack([m.hit_logit(before[:, j], cand[:, j]) for j in range(4)], 1)))
                    V = m.value(z[:, -1]); J = m.objective(z0, z, cand)
                    sel = int(np.argmax(J))
                    fav = np.array([J[cand[:, 0] == a].max() for a in range(6)]); a_star = int(np.argmax(fav))
                    within_sd = np.mean([J[cand[:, 0] == a].std() for a in range(6)])
                    res |= {f"{c}_optimism_selected": float(J[sel] - Q[sel]), f"{c}_bias_all": float(np.mean(J - Q)),
                            f"{c}_Q_selected": float(Q[sel]), f"{c}_spearman_J_Q": spearman(J, Q), f"{c}_within_first_action_sd": float(within_sd),
                            f"{c}_max_minus_mean_J": float(J.max() - J.mean()), f"{c}_V_mean": float(V.mean()), f"{c}_J": J.tolist()}
                    res[f"{c}_selection_bias"] = res[f"{c}_optimism_selected"] - res[f"{c}_bias_all"]
                    for j in range(4):                                       # hit calibration on alive steps only
                        alive = (hit == 0) | (hit > j)
                        for i in np.flatnonzero(alive):
                            hit_rows.append((s, maze, c, j, float(p[i, j]), int(hit[i] == j + 1)))
                    leaves[s][c].append(z[:, -1])
                res["Q_mean_all"] = float(Q.mean()); res["Q_best"] = float(Q.max())
                res["rank_agreement_L_P"] = spearman(np.array(res["L_J"]), np.array(res["P_J"]))
                rec.append(res)
    return rec, hit_rows, leaves


def summarize_a(rec, hit_rows):
    out = {}
    def by_maze(f):
        dm = {}
        for r in rec:
            dm.setdefault(r["maze"], []).append(f(r))
        return dm
    for q in ("optimism_selected", "bias_all", "selection_bias", "Q_selected", "spearman_J_Q", "within_first_action_sd", "max_minus_mean_J", "V_mean"):
        mL, cL = boot_cluster(by_maze(lambda r: r[f"L_{q}"])); mP, cP = boot_cluster(by_maze(lambda r: r[f"P_{q}"]))
        mD, cD = boot_cluster(by_maze(lambda r: r[f"P_{q}"] - r[f"L_{q}"]))
        out[q] = {"L": [mL, cL], "P": [mP, cP], "P_minus_L": [mD, cD]}
    out["rank_agreement_L_P_spearman"] = boot_cluster(by_maze(lambda r: r["rank_agreement_L_P"]))
    out["Q_mean_all_candidates"] = float(np.mean([r["Q_mean_all"] for r in rec])); out["Q_best_candidate"] = float(np.mean([r["Q_best"] for r in rec]))
    H = np.array([(s, mz, 0 if c == "L" else 1, j, p, y) for s, mz, c, j, p, y in hit_rows])
    hc = {}
    for ci, c in ((0, "L"), (1, "P")):
        sub = H[H[:, 2] == ci]
        p, y = sub[:, 4], sub[:, 5]
        bins = np.digitize(p, [0.05, 0.2, 0.5, 0.8])
        rel = {int(b): [float(p[bins == b].mean()), float(y[bins == b].mean()), int((bins == b).sum())] for b in np.unique(bins)}
        dm = {}
        for mz in np.unique(sub[:, 1]):
            m_ = sub[:, 1] == mz; dm[mz] = (sub[m_, 4] - sub[m_, 5]) ** 2
        brier_mean, brier_ci = boot_cluster(dm)
        hc[c] = {"n_step_predictions": int(len(p)), "n_hits": int(y.sum()), "n_anchor_clusters": int(len(dm)), "mean_p": float(p.mean()), "hit_rate": float(y.mean()),
                 "brier": [brier_mean, brier_ci], "auc": auc(p, y), "reliability_bins_pred_obs_n": rel}
    out["hit_calibration"] = hc
    return out


def ood(leaves):
    """k-NN distance (k = 10) of latents to a reference set of behaviour latents (D3 validation mazes); calibrated
    against a null of held-out behaviour latents (D3 development mazes) encoded by the same model."""
    d3 = f"{ROOT}/outputs/memory_maze_dev/d3_h1"
    ref_imgs = np.concatenate([np.load(f)["images"][::3] for f in sorted(glob.glob(f"{d3}/anch_101*.npz"))])      # 20 val mazes
    null_imgs = np.concatenate([np.load(f)["images"][::9] for f in sorted(glob.glob(f"{d3}/anch_102*.npz"))])     # 40 dev mazes
    out = {}
    for s in range(5):
        m = NPModel(f"{DIAG}/inputs/models/model_np_seed{s}.npz")
        R = np.concatenate([m.encode(ref_imgs[i:i + 512]) for i in range(0, len(ref_imgs), 512)])
        N = np.concatenate([m.encode(null_imgs[i:i + 512]) for i in range(0, len(null_imgs), 512)])
        def knn(X, k=10):
            d = []
            for i in range(0, len(X), 512):
                D2 = ((X[i:i + 512, None, :] - R[None]) ** 2).sum(-1)
                d.append(np.sqrt(np.sort(D2, 1)[:, :k].mean(1)))
            return np.concatenate(d)
        sub = lambda A: A[rng.choice(len(A), size=min(3000, len(A)), replace=False)]                              # noqa: E731
        dn = knn(N); q95, q99 = np.percentile(dn, [95, 99])
        dL = knn(sub(np.concatenate(leaves[s]["L"]))); dP = knn(sub(np.concatenate(leaves[s]["P"])))
        out[s] = {"null_median": float(np.median(dn)), "null_q95": float(q95), "null_q99": float(q99),
                  "L_median": float(np.median(dL)), "P_median": float(np.median(dP)),
                  "L_share_above_null_q95": float((dL > q95).mean()), "P_share_above_null_q95": float((dP > q95).mean()),
                  "L_share_above_null_q99": float((dL > q99).mean()), "P_share_above_null_q99": float((dP > q99).mean()),
                  "n_ref": int(len(R)), "n_null": int(len(dn))}
        if s == 0:
            svg_hist({"null (held-out behaviour)": dn, "learned leaves": dL, "true rendered leaves": dP}, f"{DIAG}/plots/knn_distance_seed0.svg",
                     "k-NN distance to behaviour reference (seed 0)", xlabel="mean distance to 10 nearest reference latents")
    return out


if __name__ == "__main__":
    os.makedirs(f"{DIAG}/plots", exist_ok=True)
    T, feats = part_t()
    rec, hit_rows, leaves = part_a()
    A = summarize_a(rec, hit_rows)
    svg_hist({"learned: J - Q (selected)": [r["L_optimism_selected"] for r in rec], "perfect: J - Q (selected)": [r["P_optimism_selected"] for r in rec]},
             f"{DIAG}/plots/selected_optimism.svg", "Predicted J minus realised Q_R1 of the selected candidate", xlabel="J - Q_R1")
    svg_hist({"learned": [r["L_spearman_J_Q"] for r in rec if not np.isnan(r["L_spearman_J_Q"])], "perfect": [r["P_spearman_J_Q"] for r in rec if not np.isnan(r["P_spearman_J_Q"])]},
             f"{DIAG}/plots/ranking_spearman.svg", "Within-anchor Spearman(J, Q_R1) over 48 candidates", xlabel="Spearman")
    O = ood(leaves)
    json.dump({"part_T_closed_loop": T, "part_A_anchor_components": A, "part_A_ood": O, "n_anchor_seed_records": len(rec)},
              open(f"{DIAG}/diag_results.json", "w"), indent=1, default=float)
    print(json.dumps({"T": T, "A": {k: v for k, v in A.items()}, "OOD": O}, indent=1, default=float))
