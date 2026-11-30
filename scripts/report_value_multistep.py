"""Report the multi-step predicted-latent value experiment (docs/value_multistep_spec.md) across training seeds.

Usage (from the repository root, after scripts.run_value_multistep, the D / D_true closed-loop runs and
scripts.eval_value_multistep for every seed):
    python -m scripts.report_value_multistep
Writes <value_multistep.output_root>/{summary.json, tables.md, figures/*.svg}.
Baselines: the existing closed-loop runs of B and A (outputs/closed_loop_eval/<run>/{A,B}); same 200 episodes.
Seeds are the replication unit; episode / state differences are paired within seed.
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scripts.report_dynamics_blocked import OUTCOMES, episodes, fmt
from world_model.envs.minigrid import layout_key, make_minigrid_sim
from world_model.evaluation.closed_loop_eval import cluster_bootstrap
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

HORIZONS = (1, 4, 8)
CL_HEADS = ("A", "B", "D", "D_true")
PAIRS = (("D", "B"), ("D", "D_true"), ("D_true", "B"), ("D", "A"))
VALUE_KEYS = ("rmse", "bias", "calibration_slope", "spread_ratio")


def closed_loop_dir(config, run: str, head: str) -> Path:
    if head in ("A", "B", "C"):
        return Path(require(config, "closed_loop_eval.output_root")) / run / head
    return Path(require(config, "value_multistep.output_root")) / run / f"closed_loop_{head}" / head


def summarize(config: dict) -> dict:
    vm = require(config, "value_multistep")
    root = Path(vm["output_root"])
    runs = sorted(p.parent.name for p in root.glob("topdown_seed*/fixed_states.json"))
    if not runs:
        raise FileNotFoundError(f"no fixed-state results under {root}")
    out = {"runs": runs, "training": {}, "checks": {}, "closed_loop": {}, "closed_loop_diff": {}, "per_seed": {},
           "fixed": {}, "fixed_diff": {}}
    res = {r: json.loads((root / r / "results.json").read_text()) for r in runs}
    for name in ("D", "D_true"):
        out["training"][name] = {"epochs": [res[r]["training"][name]["epochs_run"] for r in runs],
                                 "converged": sum(bool(res[r]["training"][name]["converged"]) for r in runs),
                                 "val_mse": across_seeds([res[r]["training"][name]["val_mse"] for r in runs])}
    out["examples"] = res[runs[0]]["examples"]
    out["checks"] = {r: {"B_check_equals_B": res[r]["checks"]["B_check_equals_B"],
                         "pred_vs_planner_max": max(res[r]["checks"][f"{s}_invariants"]["pred_vs_planner_rollout_max_abs_diff"]
                                                    for s in ("train", "val")),
                         "target_vs_expert_max": max(res[r]["checks"][f"{s}_target_vs_expert_rollout_max_abs_diff"]
                                                     for s in ("train", "val"))} for r in runs}
    # closed loop
    sim, layout_of = make_minigrid_sim(config), {}
    rng = np.random.default_rng(int(require(config, "closed_loop_eval.bootstrap_seed")))
    nb = int(require(config, "closed_loop_eval.bootstrap_resamples"))
    for h in HORIZONS:
        data = {c: {r: episodes(closed_loop_dir(config, r, c) / f"H{h}_episodes.json") for r in runs} for c in CL_HEADS}
        out["closed_loop"][str(h)] = {c: {o: across_seeds([np.mean([e[o] for e in data[c][r]]) for r in runs]) for o in OUTCOMES}
                                      for c in CL_HEADS}
        for x, y in PAIRS:
            diffs = {o: [] for o in OUTCOMES}
            for r in runs:
                a, b = data[y][r], data[x][r]
                if [e["env_seed"] for e in a] != [e["env_seed"] for e in b]:
                    raise AssertionError(f"H{h} {r}: {x} and {y} episodes are not paired")
                for o in OUTCOMES:
                    diffs[o].append(float(np.mean([float(q[o]) - float(p[o]) for p, q in zip(a, b)])))
                if (x, y) in (("D", "B"), ("D", "D_true")):
                    for e in a:
                        if e["env_seed"] not in layout_of:
                            sim.reset(e["env_seed"])
                            layout_of[e["env_seed"]] = layout_key(sim)
                    d = np.array([float(q["success"]) - float(p["success"]) for p, q in zip(a, b)])
                    lay = np.array([zlib.crc32(layout_of[e["env_seed"]].encode()) for e in a])
                    out["per_seed"].setdefault(f"{x}-{y}", {}).setdefault(str(h), {})[r] = {
                        x: float(np.mean([e["success"] for e in b])), y: float(np.mean([e["success"] for e in a])),
                        "diff": float(d.mean()), "layout_bootstrap_ci95": list(cluster_bootstrap(d, lay, nb, rng))}
            out["closed_loop_diff"].setdefault(f"{x}-{y}", {})[str(h)] = {o: across_seeds(v) for o, v in diffs.items()}
    # fixed states, by depth
    fx = {r: json.loads((root / r / "fixed_states.json").read_text()) for r in runs}
    out["fixed_validation"] = {r: fx[r]["validation_vs_rollout_attribution"] for r in runs}
    out["sibling_ties"] = {r: fx[r]["sibling_ties"] for r in runs}
    bins = fx[runs[0]]["distance_bins"]
    out["distance_bins"], out["start_states_per_bin"] = bins, fx[runs[0]]["start_states_per_bin"]
    heads = list(fx[runs[0]]["depths"]["1"])
    for h in vm["depths"]:
        hd = {}
        for name in heads:
            for kind in ("model", "true"):
                cell = [fx[r]["depths"][str(h)][name][kind] for r in runs]
                m = {k: across_seeds([c["value"][k] for c in cell]) for k in VALUE_KEYS}
                m["zero_variance_states"] = [c["value"]["zero_variance_states"] for c in cell]
                m["no_alive_states"] = [c["value"]["no_alive_states"] for c in cell]
                for c_name in cell[0]["ranking"]:
                    m[f"ranking_{c_name}"] = across_seeds([c["ranking"][c_name] for c in cell])
                m["optimal"] = across_seeds([c["optimal"] for c in cell])
                m["regret"] = across_seeds([c["regret"] for c in cell])
                for b in bins:
                    m[f"optimal_{b}"] = across_seeds([c["optimal_by_bin"][b] for c in cell])
                hd[f"{name}/{kind}"] = m
        out["fixed"][str(h)] = hd
        for x, y in PAIRS:
            pair = {}
            for k in ("optimal", "regret", "ranking_d1", "ranking_all", "rmse", "spread_ratio", "calibration_slope"):
                vals = []
                for r in runs:
                    def get(name):
                        c = fx[r]["depths"][str(h)][name]["model"]
                        return c[k] if k in ("optimal", "regret") else (c["ranking"][k[8:]] if k.startswith("ranking") else c["value"][k])
                    a, b = get(x), get(y)
                    vals.append(None if a is None or b is None else a - b)
                pair[k] = across_seeds(vals)
            out["fixed_diff"].setdefault(f"{x}-{y}", {})[str(h)] = pair

    def lower_pos(x):
        return bool(x.get("ci95") and x["ci95"][0] > 0)

    def upper_neg(x):
        return bool(x.get("ci95") and x["ci95"][1] < 0)

    cl, fd = out["closed_loop_diff"], out["fixed_diff"]
    out["criteria"] = {
        "primary_H8_success_D_minus_B": lower_pos(cl["D-B"]["8"]["success"]),
        "secondary_H4_success_D_minus_B": lower_pos(cl["D-B"]["4"]["success"]),
        "decision_fixed_optimality_H8_D_minus_B": lower_pos(fd["D-B"]["8"]["optimal"]),
        "decision_fixed_optimality_H4_D_minus_B": lower_pos(fd["D-B"]["4"]["optimal"]),
        "attribution_H8_success_D_minus_Dtrue": lower_pos(cl["D-D_true"]["8"]["success"]),
        "attribution_fixed_optimality_H8_D_minus_Dtrue": lower_pos(fd["D-D_true"]["8"]["optimal"]),
        "guardrail_H1_success_violated": upper_neg(cl["D-B"]["1"]["success"])}
    return out


def tables(s: dict) -> str:
    n = len(s["runs"])
    L = [f"# Multi-step predicted-latent value heads: tables ({n} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
         f"Pre-registered criteria: {s['criteria']}", "", "## Training and checks", "",
         f"Examples (train, every seed): {s['examples']['train']}", "",
         "| head | epochs | converged | val MSE |", "|---|---|---|---|"]
    for name, t in s["training"].items():
        L.append(f"| {name} | {t['epochs']} | {t['converged']}/{n} | {fmt(t['val_mse'], 5)} |")
    L += ["", f"Checks per seed: {s['checks']}", "", f"Fixed-state validation vs rollout attribution (head A): {s['fixed_validation']}",
          "", "## Closed loop (200 paired episodes per seed)", "", "| H | head | success | return | timeout | wall-bump | turning |",
          "|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        for c in CL_HEADS:
            x = s["closed_loop"][str(h)][c]
            L.append(f"| {h} | {c} | {fmt(x['success'])} | {fmt(x['return'])} | {fmt(x['timeout'])} | {fmt(x['wall_bump'])} | {fmt(x['turning_loop'])} |")
    L += ["", "| H | comparison | success | return | wall-bump | turning |", "|---|---|---|---|---|---|"]
    for pair, d in s["closed_loop_diff"].items():
        for h in HORIZONS:
            x = d[str(h)]
            L.append(f"| {h} | {pair} | {fmt(x['success'])} | {fmt(x['return'])} | {fmt(x['wall_bump'])} | {fmt(x['turning_loop'])} |")
    for pair, d in s["per_seed"].items():
        L += ["", f"### Per seed, success {pair} (layout-cluster bootstrap 95% CI)", "", "| H | seed | diff [layout CI] |", "|---|---|---|"]
        for h in HORIZONS:
            for r, x in d[str(h)].items():
                ci = x["layout_bootstrap_ci95"]
                L.append(f"| {h} | {r} | {x['diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    L += ["", "## Fixed states by rollout depth (1,000 held-out states; model rollouts unless marked true)", "",
          "| H | head / input | RMSE | bias | calib. slope | spread ratio | sibling d1 | sibling all | optimal | regret |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for h, hd in s["fixed"].items():
        for key, m in hd.items():
            L.append(f"| {h} | {key} | {fmt(m['rmse'], 4)} | {fmt(m['bias'], 4)} | {fmt(m['calibration_slope'], 2)} | "
                     f"{fmt(m['spread_ratio'], 2)} | {fmt(m['ranking_d1'])} | {fmt(m['ranking_all'])} | {fmt(m['optimal'])} | {fmt(m['regret'], 4)} |")
    L += ["", "Zero-variance (excluded from the spread ratio) and no-alive state counts per seed:", ""]
    for h, hd in s["fixed"].items():
        L.append(f"- H = {h}: " + "; ".join(f"{k}: zero-var {m['zero_variance_states']}, no-alive {m['no_alive_states']}"
                                           for k, m in hd.items() if k.endswith("/model")))
    L += ["", "| H | comparison | optimal | regret | sibling d1 | sibling all | RMSE | spread ratio | calib. slope |",
          "|---|---|---|---|---|---|---|---|---|"]
    for pair, d in s["fixed_diff"].items():
        for h, x in d.items():
            L.append(f"| {h} | {pair} | {fmt(x['optimal'])} | {fmt(x['regret'], 4)} | {fmt(x['ranking_d1'])} | {fmt(x['ranking_all'])} "
                     f"| {fmt(x['rmse'], 4)} | {fmt(x['spread_ratio'], 2)} | {fmt(x['calibration_slope'], 2)} |")
    L += ["", "## Exploratory (no criteria)", "", "Sibling ranking by pair class (all valid pairs) and by start distance to goal "
          f"(|Δd| = 1 pairs; bins {s['distance_bins']}, start states per bin {s['start_states_per_bin']}):", "",
          "| H | head | blocked | orientation-only | position | " + " | ".join(f"d1, start {b}" for b in s["distance_bins"])
          + " | " + " | ".join(f"optimal, start {b}" for b in s["distance_bins"]) + " |",
          "|---|---|---|---|---|" + "---|" * (2 * len(s["distance_bins"]))]
    for h, hd in s["fixed"].items():
        for key, m in hd.items():
            if key.endswith("/model"):
                L.append(f"| {h} | {key[:-6]} | {fmt(m['ranking_blocked'])} | {fmt(m['ranking_orientation_only'])} | {fmt(m['ranking_position'])} | "
                         + " | ".join(fmt(m[f'ranking_{b}']) for b in s["distance_bins"]) + " | "
                         + " | ".join(fmt(m[f'optimal_{b}']) for b in s["distance_bins"]) + " |")
    return "\n".join(L) + "\n"


def charts(s: dict) -> dict[str, Chart]:
    c1 = Chart("Closed-loop success by planning horizon (200 paired episodes per seed)", "planning horizon H", "success rate",
               y_range=(0.0, 0.6))
    for i, c in enumerate(CL_HEADS):
        c1.series.append(Series({"D_true": "D-true"}.get(c, c), f"var(--series-{i + 1})",
                                [(float(h), s["closed_loop"][str(h)][c]["success"]) for h in HORIZONS],
                                marker=("circle", "square", "triangle", "diamond")[i]))
    depths = [float(h) for h in s["fixed"]]
    heads = [k[:-6] for k in s["fixed"][str(int(depths[0]))] if k.endswith("/model")]
    c2 = Chart("Fixed-state first-action Q*-optimality, model rollouts (held-out)", "rollout depth H", "share optimal",
               y_range=(0.3, 0.9))
    c3 = Chart("Sibling ranking accuracy (|Δd| = 1) at the predicted end state", "rollout depth H", "share ordered correctly",
               y_range=(0.4, 1.0))
    keep = [h for h in heads if h in CL_HEADS]
    for i, h in enumerate(keep):
        label = {"D_true": "D-true"}.get(h, h)
        c2.series.append(Series(label, f"var(--series-{i + 1})", [(x, s["fixed"][str(int(x))][f"{h}/model"]["optimal"]) for x in depths]))
        c3.series.append(Series(label, f"var(--series-{i + 1})", [(x, s["fixed"][str(int(x))][f"{h}/model"]["ranking_d1"]) for x in depths]))
    return {"closed_loop_success": c1, "fixed_optimality_by_depth": c2, "sibling_ranking_by_depth": c3}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    s = summarize(config)
    root = Path(require(config, "value_multistep.output_root"))
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(tables(s))


if __name__ == "__main__":
    main()
