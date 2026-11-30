"""Report K = 8 vs K = 4 rollout-loss training of the dynamics model (docs/dynamics_k8_spec.md) across seeds.

Usage (from the repository root, after scripts.train_dynamics_k8, the K = 8 closed-loop runs and the K = 8 held-out
rollout-attribution runs for every seed):
    python -m scripts.report_dynamics_k8
Writes <dynamics_k8.output_root>/{summary.json, tables.md, figures/*.svg}.

Baseline (K = 4): the existing closed-loop runs (outputs/closed_loop_eval/<run>/A) and rollout-attribution runs
(outputs/rollout_attribution/<run>). Seeds are the replication unit; episode differences are paired within seed.
Head A only (the pre-registered primary head).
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
B_HORIZONS = ("1", "2", "4", "8")


def mechanism_numbers(res: dict) -> dict[str, float]:
    """Per-seed mechanism quantities from one rollout-attribution results.json (held-out Part A / B)."""
    m, tf = res["partA"]["model"]["combined"], res["partA"]["teacher_forced"]["combined"]
    out = {"pose_step1": m["pose_correct"][0], "pose_step8": m["pose_correct"][7],
           "tf_pose_step8": tf["pose_correct"][7], "accumulation_gap_step8": tf["pose_correct"][7] - m["pose_correct"][7],
           "latent_error_step1": m["latent_error"][0], "latent_error_step8": m["latent_error"][7],
           "p_wrong_given_prev_wrong": res["partA"]["model"]["persistence"]["p_wrong_given_prev_wrong"]}
    for k in range(8):
        out[f"pose_k{k + 1}"], out[f"tf_pose_k{k + 1}"] = m["pose_correct"][k], tf["pose_correct"][k]
    for h in B_HORIZONS:
        b = res["partB"][h]["heldout_states"]
        out[f"H{h}_optimal"] = b["model"]["optimal"]
        out[f"H{h}_agrees_perfect"] = b["model"]["agrees_with_fix_all"]
        out[f"H{h}_tf_recovers"] = b["decision_gap"]["teacher_forced_recovers"]
    return out


def summarize(config: dict) -> dict:
    spec = require(config, "dynamics_k8")
    root = Path(spec["output_root"])
    base_cl, base_ra = Path(require(config, "closed_loop_eval.output_root")), Path(require(config, "rollout_attribution.output_root"))
    runs = sorted(p.parent.parent.name for p in root.glob("topdown_seed*/rollout_attribution/results.json"))
    if not runs:
        raise FileNotFoundError(f"no K = 8 mechanism results under {root}")
    out = {"runs": runs, "training": {}, "mechanism": {}, "mechanism_diff": {}, "closed_loop": {}, "closed_loop_diff": {},
           "per_seed": {}}
    # training: budget, convergence, validation losses, reproduction and initialization checks
    tr = {c: [json.loads((root / r / c / "summary.json").read_text()) for r in runs] for c in spec["conditions"]}
    for c, s in tr.items():
        out["training"][c] = {"epochs": [x["dynamics"]["epochs_run"] for x in s], "updates": [x["updates"] for x in s],
                              "converged": sum(bool(x["dynamics"]["converged"]) for x in s),
                              "train_seconds": [round(x["train_seconds"]) for x in s],
                              "val_loss_k4": across_seeds([x["val_loss_by_k"]["4"] for x in s]),
                              "val_loss_k8": across_seeds([x["val_loss_by_k"]["8"] for x in s]),
                              "parameters": s[0]["parameters"], "updates_per_epoch": s[0]["updates_per_epoch"],
                              "train_windows": s[0]["train_windows"]}
    out["training"]["k4_check"]["equals_core_checkpoint"] = [bool(x["equals_core_checkpoint"]) for x in tr["k4_check"]]
    out["training"]["same_initialization"] = [a["init_hash"] == b["init_hash"] for a, b in zip(tr["k4_check"], tr["k8"])]
    if not all(out["training"]["k4_check"]["equals_core_checkpoint"]) or not all(out["training"]["same_initialization"]):
        raise AssertionError("K = 4 reproduction or matched initialization failed")
    # mechanism (held-out Part A / B, same states in both)
    mech = {"k4": {r: mechanism_numbers(json.loads((base_ra / r / "results.json").read_text())) for r in runs},
            "k8": {r: mechanism_numbers(json.loads((root / r / "rollout_attribution" / "results.json").read_text())) for r in runs}}
    for c in ("k4", "k8"):
        out["mechanism"][c] = {k: across_seeds([mech[c][r][k] for r in runs]) for k in mech[c][runs[0]]}
    out["mechanism_diff"] = {k: across_seeds([mech["k8"][r][k] - mech["k4"][r][k] for r in runs]) for k in mech["k4"][runs[0]]}
    # closed loop, paired episodes
    sim, layout_of = make_minigrid_sim(config), {}
    rng = np.random.default_rng(int(require(config, "closed_loop_eval.bootstrap_seed")))
    nb = int(require(config, "closed_loop_eval.bootstrap_resamples"))
    for h in HORIZONS:
        k4 = {r: episodes(base_cl / r / "A" / f"H{h}_episodes.json") for r in runs}
        k8 = {r: episodes(root / r / "closed_loop" / "A" / f"H{h}_episodes.json") for r in runs}
        out["closed_loop"][str(h)] = {c: {o: across_seeds([np.mean([e[o] for e in d[r]]) for r in runs]) for o in OUTCOMES}
                                      for c, d in (("k4", k4), ("k8", k8))}
        res = {}
        for o in OUTCOMES:
            per = []
            for r in runs:
                a, b = k4[r], k8[r]
                if [e["env_seed"] for e in a] != [e["env_seed"] for e in b]:
                    raise AssertionError(f"H{h} {r}: K = 8 episodes not matched to the K = 4 baseline")
                diff = np.array([float(y[o]) - float(x[o]) for x, y in zip(a, b)])
                per.append(float(diff.mean()))
                if o == "success":
                    for e in a:
                        if e["env_seed"] not in layout_of:
                            sim.reset(e["env_seed"])
                            layout_of[e["env_seed"]] = layout_key(sim)
                    lay = np.array([zlib.crc32(layout_of[e["env_seed"]].encode()) for e in a])
                    out["per_seed"].setdefault(str(h), {})[r] = {
                        "k4": float(np.mean([e["success"] for e in a])), "k8": float(np.mean([e["success"] for e in b])),
                        "diff": float(diff.mean()), "layout_bootstrap_ci95": list(cluster_bootstrap(diff, lay, nb, rng))}
            res[o] = across_seeds(per)
        out["closed_loop_diff"][str(h)] = res

    def lower_pos(x):
        return bool(x.get("ci95") and x["ci95"][0] > 0)

    def upper_neg(x):
        return bool(x.get("ci95") and x["ci95"][1] < 0)

    d = out["closed_loop_diff"]
    out["criteria"] = {"primary_H8_success_improves": lower_pos(d["8"]["success"]),
                       "secondary_H4_success_improves": lower_pos(d["4"]["success"]),
                       "mechanism_step8_pose_improves": lower_pos(out["mechanism_diff"]["pose_step8"]),
                       "guardrail_H1_success_harmed": upper_neg(d["1"]["success"]),
                       "guardrail_step1_pose_harmed": upper_neg(out["mechanism_diff"]["pose_step1"])}
    c = out["criteria"]
    if c["primary_H8_success_improves"]:
        out["reading"] = "A" if c["mechanism_step8_pose_improves"] else "primary met without mechanism improvement"
    else:
        out["reading"] = "B" if c["mechanism_step8_pose_improves"] else "C"
    return out


def tables(s: dict) -> str:
    n = len(s["runs"])
    L = [f"# K = 8 vs K = 4 rollout-loss dynamics: tables ({n} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
         f"Pre-registered criteria (head A): {s['criteria']}", "", f"Reading: **{s['reading']}**", "", "## Training", "",
         "| condition | updates/epoch | epochs | updates | converged | seconds | val loss, K = 4 windows | val loss, K = 8 windows |",
         "|---|---|---|---|---|---|---|---|"]
    for c in ("k4_check", "k8"):
        t = s["training"][c]
        L.append(f"| {c} | {t['updates_per_epoch']} | {t['epochs']} | {t['updates']} | {t['converged']}/{n} | {t['train_seconds']} "
                 f"| {fmt(t['val_loss_k4'], 4)} | {fmt(t['val_loss_k8'], 4)} |")
    L += ["", f"k4_check equals current_K4: {s['training']['k4_check']['equals_core_checkpoint']}; "
              f"same initialization: {s['training']['same_initialization']}", "",
          "## Closed loop, head A (200 paired episodes per seed)", "",
          "| H | outcome | K = 4 | K = 8 | K8 − K4 |", "|---|---|---|---|---|"]
    for h in HORIZONS:
        for o in OUTCOMES:
            L.append(f"| {h} | {o} | {fmt(s['closed_loop'][str(h)]['k4'][o])} | {fmt(s['closed_loop'][str(h)]['k8'][o])} "
                     f"| {fmt(s['closed_loop_diff'][str(h)][o])} |")
    L += ["", "### Per seed: success (layout-cluster bootstrap 95% CI of the paired difference)", "",
          "| H | seed | K = 4 | K = 8 | diff [layout CI] |", "|---|---|---|---|---|"]
    for h in HORIZONS:
        for r, x in s["per_seed"][str(h)].items():
            ci = x["layout_bootstrap_ci95"]
            L.append(f"| {h} | {r} | {x['k4']:.3f} | {x['k8']:.3f} | {x['diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    L += ["", "## Mechanism (held-out layouts; the same 1,000 start states, all 6,561 sequences)", "",
          "| quantity | K = 4 | K = 8 | K8 − K4 |", "|---|---|---|---|"]
    for k in s["mechanism_diff"]:
        L.append(f"| {k} | {fmt(s['mechanism']['k4'][k])} | {fmt(s['mechanism']['k8'][k])} | {fmt(s['mechanism_diff'][k])} |")
    return "\n".join(L) + "\n"


def charts(s: dict) -> dict[str, Chart]:
    c1 = Chart("Decoded pose accuracy along the rollout (held-out layouts)", "rollout step k", "share decoded correctly",
               y_range=(0.0, 1.0))
    for i, (c, label) in enumerate((("k4", "K = 4"), ("k8", "K = 8"))):
        c1.series.append(Series(f"{label}, autoregressive", f"var(--series-{i + 1})",
                                [(float(k), s["mechanism"][c][f"pose_k{k}"]) for k in range(1, 9)]))
        c1.series.append(Series(f"{label}, teacher-forced (privileged)", f"var(--series-{i + 1})",
                                [(float(k), s["mechanism"][c][f"tf_pose_k{k}"]) for k in range(1, 9)], dashed=True, marker="square"))
    c2 = Chart("Closed-loop success, head A (200 paired episodes per seed)", "planning horizon H", "success rate", y_range=(0.0, 1.0))
    for i, (c, label) in enumerate((("k4", "K = 4"), ("k8", "K = 8"))):
        c2.series.append(Series(label, f"var(--series-{i + 1})", [(float(h), s["closed_loop"][str(h)][c]["success"]) for h in HORIZONS],
                                marker=("circle", "square")[i]))
    return {"pose_accuracy_by_step": c1, "closed_loop_success": c2}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    s = summarize(config)
    root = Path(require(config, "dynamics_k8.output_root"))
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(tables(s))


if __name__ == "__main__":
    main()
