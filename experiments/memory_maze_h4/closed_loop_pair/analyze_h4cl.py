"""Analysis of the paired closed-loop H = 4 experiment, as specified in proposal.md section 6 (written before results).
Pairs: the 40 scheduled (maze, seed) pairs (mm_cl_h4_schedule.py). D = metric(P) - metric(L).
Primary: targets per episode; maze-cluster bootstrap (20 mazes, both pairs of a maze kept together; 10,000 draws);
seed-level t (5 seed means of 8 pairs) reported separately; full distribution of D; sign counts.
Secondary (exploratory, Holm): noop share, motionless steps, contact-stuck steps / events (frozen H = 1 pose-based
definitions), time to first target, first divergence step; mediation: in P episodes, disagreement with the
counterfactual learned choice (overall, at contact-stuck steps, elsewhere). Pose is privileged (evaluation only).
Usage: analyze_h4cl.py <episodes_dir> <out.json>
"""
import json, sys

import numpy as np
from scipy import stats

B = 10000
rng = np.random.default_rng(20261201)
SCHEDULE = [(10200 + t // 2, (t // 2) % 5 if t % 2 == 0 else ((t // 2) + 2) % 5) for t in range(40)]


def runs(mask):
    out, n = [], 0
    for i, v in enumerate(mask):
        if v:
            n += 1
        elif n:
            out.append((n, i)); n = 0
    if n:
        out.append((n, len(mask)))
    return out


def metrics(ep):
    L = ep["log"]; xy = np.array(L["xy"]); hd = np.array(L["heading"]); a = np.array(L["action"]); r = np.array(L["reward"])
    dxy = np.linalg.norm(np.diff(xy, axis=0), axis=1); dh = np.abs((np.diff(hd) + 180) % 360 - 180)
    motionless = (dxy < 0.01) & (dh < 1.0); stuck = motionless & (a != 0)
    contact = [(n, end) for n, end in runs(stuck) if n >= 5]
    hits = np.flatnonzero(r > 0)
    out = {"targets": int((r > 0).sum()), "noop_share": float((a == 0).mean()), "motionless_steps": int(motionless.sum()),
           "contact_stuck_steps": int(stuck.sum()), "contact_events": len(contact),
           "contact_recovered": int(sum(end < len(a) and not motionless[end] for n, end in contact)),
           "time_to_first_target": int(hits[0] + 1) if len(hits) else 1000}
    cl, cp = np.array(L["choice_L"]), np.array(L["choice_P"])
    if (cp >= 0).all():                                                  # P episode: counterfactual learned choice logged
        dis = cl != cp
        out |= {"disagree_rate": float(dis.mean()), "disagree_rate_at_stuck": float(dis[stuck].mean()) if stuck.any() else None,
                "disagree_rate_not_stuck": float(dis[~stuck].mean())}
    return out


def main(d, out):
    eps, missing = {}, []
    for m, s in SCHEDULE:
        for c in "LP":
            try:
                eps[(s, c, m)] = json.load(open(f"{d}/ep_s{s}_{c}_{m}.json"))
            except FileNotFoundError:
                missing.append((s, c, m))
    pairs = [(m, s) for m, s in SCHEDULE if (s, "L", m) in eps and (s, "P", m) in eps]
    checks = {"episodes": len(eps), "missing": missing, "pairs_complete": len(pairs),
              "all_1000_steps": all(e["steps"] == 1000 for e in eps.values()),
              "pair_reset_identical": all(eps[(s, "L", m)]["reset_obs_sha256"] == eps[(s, "P", m)]["reset_obs_sha256"] for m, s in pairs),
              "pair_maze_seed_match": all(eps[(s, "L", m)]["maze"] == eps[(s, "P", m)]["maze"] == m and eps[(s, "L", m)]["seed"] == eps[(s, "P", m)]["seed"] == s for m, s in pairs),
              "pair_candidate_stream_identical": all(eps[(s, "L", m)]["log"]["cand_sha"] == eps[(s, "P", m)]["log"]["cand_sha"] for m, s in pairs),
              "executed_equals_own_choice": all(e["log"]["action"] == e["log"][f"choice_{e['cond']}"] for e in eps.values()),
              "P_fingerprints_all_unchanged": all(all(x for x in e["log"]["fp_ok"] if x is not None) for e in eps.values() if e["cond"] == "P"),
              "h_eff_tail_ok": all(e["log"]["h_eff"][995:] == [4, 4, 3, 2, 1] for e in eps.values()),
              "max_parity": max(max(e["numpy_vs_torch_max_abs"].values()) for e in eps.values()),
              "code_sha256": sorted({e["code_sha256"] for e in eps.values()})}
    M = {k: metrics(e) for k, e in eps.items()}
    for m, s in pairs:                                                  # first divergence step of the paired executed actions
        aL, aP = eps[(s, "L", m)]["log"]["action"], eps[(s, "P", m)]["log"]["action"]
        div = next((i for i, (x, y) in enumerate(zip(aL, aP)) if x != y), 1000)
        M[(s, "P", m)]["first_divergence"] = M[(s, "L", m)]["first_divergence"] = div
    names = ["targets", "noop_share", "motionless_steps", "contact_stuck_steps", "contact_events", "time_to_first_target"]
    mazes = sorted({m for m, _ in pairs}); seeds = sorted({s for _, s in pairs})
    res = {"checks": checks, "n_pairs": len(pairs), "metrics": {}, "per_maze": {}, "per_seed": {}}
    for n in names:
        Dm = {m: np.array([M[(s, "P", m)][n] - M[(s, "L", m)][n] for mm, s in pairs if mm == m]) for m in mazes}
        allD = np.concatenate(list(Dm.values()))
        boots = np.array([np.concatenate([Dm[x] for x in rng.choice(mazes, size=len(mazes))]).mean() for _ in range(B)])
        seed_means = [np.mean([M[(s, "P", m)][n] - M[(s, "L", m)][n] for m, ss in pairs if ss == s]) for s in seeds]
        h = stats.t.ppf(0.975, len(seeds) - 1) * np.std(seed_means, ddof=1) / np.sqrt(len(seeds))
        res["metrics"][n] = {"mean_L": float(np.mean([M[(s, "L", m)][n] for m, s in pairs])), "mean_P": float(np.mean([M[(s, "P", m)][n] for m, s in pairs])),
                             "mean_D": float(allD.mean()), "ci95_maze_cluster": np.percentile(boots, [2.5, 97.5]).tolist(),
                             "p_boot_two_sided": float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))),
                             "seed_t_ci": [float(np.mean(seed_means) - h), float(np.mean(seed_means) + h)], "per_seed_mean_D": [float(x) for x in seed_means],
                             "share_D_pos_zero_neg": [float((allD > 0).mean()), float((allD == 0).mean()), float((allD < 0).mean())],
                             "D_values": allD.tolist()}
        res["per_maze"][n] = {str(m): float(Dm[m].mean()) for m in mazes}
    sec = [n for n in names if n != "targets"]
    order = sorted(sec, key=lambda n: res["metrics"][n]["p_boot_two_sided"])
    for i, n in enumerate(order):
        res["metrics"][n]["p_holm"] = float(min(1.0, max(res["metrics"][order[j]]["p_boot_two_sided"] * (len(order) - j) for j in range(i + 1))))
    t = res["metrics"]["targets"]
    res["primary"] = {"metric": "targets per episode", **{k: t[k] for k in ("mean_L", "mean_P", "mean_D", "ci95_maze_cluster", "seed_t_ci", "per_seed_mean_D", "share_D_pos_zero_neg")},
                      "reading": "learned dynamics reduces closed-loop target collection" if t["ci95_maze_cluster"][0] > 0
                      else ("learned dynamics increases target collection" if t["ci95_maze_cluster"][1] < 0 else "no detectable difference (not a claim of harmlessness)")}
    div = [M[(s, "P", m)]["first_divergence"] for m, s in pairs]
    res["first_divergence"] = {"quantiles": np.percentile(div, [0, 10, 25, 50, 75, 90, 100]).tolist(), "never_diverged": int(sum(x == 1000 for x in div))}
    Pm = [M[(s, "P", m)] for m, s in pairs]
    res["mediation_P_episodes"] = {"disagree_rate": float(np.mean([x["disagree_rate"] for x in Pm])),
                                   "disagree_rate_at_stuck": float(np.mean([x["disagree_rate_at_stuck"] for x in Pm if x["disagree_rate_at_stuck"] is not None])) if any(x["disagree_rate_at_stuck"] is not None for x in Pm) else None,
                                   "disagree_rate_not_stuck": float(np.mean([x["disagree_rate_not_stuck"] for x in Pm]))}
    res["episodes"] = {f"s{s}_{c}_{m}": M[(s, c, m)] for (s, c, m) in M}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("checks", "n_pairs", "primary", "first_divergence", "mediation_P_episodes")}, indent=1))
    for n in names:
        x = res["metrics"][n]
        print(f"{n:22s} L {x['mean_L']:8.3f} P {x['mean_P']:8.3f} D {x['mean_D']:+8.3f} CI {[round(v, 3) for v in x['ci95_maze_cluster']]} seeds {[round(v, 2) for v in x['per_seed_mean_D']]} holm {x.get('p_holm', '-')}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
