"""Report the rollout error attribution (docs/rollout_attribution_spec.md) across training seeds.

Usage (from the repository root, after scripts.run_rollout_attribution for every seed):
    python -m scripts.report_rollout_attribution
Writes <rollout_attribution.output_root>/{summary.json, tables.md, figures/*.svg}.
Training-seed uncertainty: mean [95% t-CI over seeds]. Episode/layout-level variation: layout-cluster bootstrap
within seed, and the spread of per-layout values; states and sequences are never replications.
All corrected variants are diagnostic counterfactuals (privileged), not achievable models.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.evaluation.closed_loop_eval import cluster_bootstrap
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.evaluation.rollout_attribution import VARIANTS
from world_model.utils.config import load_config, require

CLASSES = ("blocked_forward", "valid_forward", "turn")
METRICS = ("pose_correct", "position_error", "orientation_error", "latent_error")
DEC = ("agrees_with_fix_all", "optimal", "regret", "pairwise_rank_agreement", "sequence_top1_agrees")
FIXES = ("fix_blocked", "fix_valid_forward", "fix_turn", "teacher_forced")


def fmt(x: dict, d: int = 3) -> str:
    if not x or x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    return f"{x['mean']:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci else "")


def summarize(root: Path, horizons, boot_seed: int, nb: int) -> dict:
    runs = sorted(p.parent.name for p in root.glob("topdown_seed*/results.json"))
    if not runs:
        raise FileNotFoundError(f"no results under {root}")
    res = {r: json.loads((root / r / "results.json").read_text()) for r in runs}
    dec = {r: dict(np.load(root / r / "decisions.npz")) for r in runs}
    closed_h = [h for h in horizons if h in res[runs[0]]["closed_loop_horizons"]]
    out = {"runs": runs, "partA_states": res[runs[0]]["partA_states"], "partA_layouts": res[runs[0]]["partA_layouts"],
           "partA": {}, "partB": {}, "partC": {}, "layout": {}, "closed_loop_horizons": closed_h}
    # Part A
    for v in ("model", "teacher_forced"):
        a = {}
        for grp in (*CLASSES, "combined"):
            node = lambda r: res[r]["partA"][v]["by_class"][grp] if grp != "combined" else res[r]["partA"][v]["combined"]  # noqa: E731
            a[grp] = {m: [across_seeds([node(r)[m][k] for r in runs]) for k in range(8)] for m in METRICS}
            a[grp]["n_per_seed_step8"] = node(runs[0])["n"][7]
        pers = [res[r]["partA"][v]["persistence"] for r in runs]
        a["persistence"] = {k: across_seeds([p[k] for p in pers]) for k in ("p_wrong_given_prev_wrong", "p_wrong_given_prev_right",
                                                                              "share_sequences_with_error", "first_error_step_mean")}
        a["persistence"]["first_error_class_share"] = {c: across_seeds([p["first_error_class_share"][c] for p in pers]) for c in CLASSES}
        out["partA"][v] = a
    out["partA"]["accumulation_model_minus_tf"] = {
        m: [across_seeds([res[r]["partA"]["model"]["combined"][m][k] - res[r]["partA"]["teacher_forced"]["combined"][m][k] for r in runs])
            for k in range(8)] for m in ("pose_correct", "latent_error")}
    out["partA"]["run_length"] = {c: [across_seeds([res[r]["partA"]["model_by_run_length"][c]["pose_correct"][L] for r in runs
                                                    if res[r]["partA"]["model_by_run_length"][c]["n"][L] > 0]) for L in range(8)]
                                  for c in CLASSES}
    layout_acc = {r: res[r]["partA"]["per_layout_pose_accuracy"] for r in runs}
    out["layout"]["partA_step8_pose_accuracy_across_layouts"] = {
        q: across_seeds([float(np.percentile([v["step8"] for v in layout_acc[r].values()], q)) for r in runs]) for q in (10, 50, 90)}
    # Part B
    rng = np.random.default_rng(boot_seed)
    for h in horizons:
        node = {}
        for setname in ("heldout_states", "decision_states"):
            if setname == "decision_states" and h not in closed_h:
                continue
            s = {v: {m: across_seeds([res[r]["partB"][str(h)][setname][v][m] for r in runs]) for m in DEC} for v in VARIANTS}
            s["diff_vs_model"] = {v: {m: across_seeds([res[r]["partB"][str(h)][setname][v][m] - res[r]["partB"][str(h)][setname]["model"][m]
                                                       for r in runs]) for m in ("optimal", "regret")} for v in VARIANTS if v != "model"}
            g = [res[r]["partB"][str(h)][setname]["decision_gap"] for r in runs]
            s["decision_gap"] = {"model_differs_share": across_seeds([x["model_differs_from_fix_all"] / x["states"] for x in g]),
                                 **{f: across_seeds([x[f"{f}_recovers"] for x in g]) for f in FIXES}}
            node[setname] = s
        if h in closed_h:
            node["logged_decision_mismatches"] = sum(res[r]["partB"][str(h)]["logged_decision_mismatches"] for r in runs)
            node["decision_states_n"] = [res[r]["partB"][str(h)]["decision_states_n"] for r in runs]
            # layout-level: within-seed cluster bootstrap of each fix's recovery at decision states
            boot = {}
            for f in FIXES:
                per = {}
                for r in runs:
                    d = dec[r]
                    gap = d[f"H{h}/decision/model/agrees_with_fix_all"] == 0
                    if gap.sum() < 2:
                        continue
                    vals = d[f"H{h}/decision/{f}/agrees_with_fix_all"][gap]
                    per[r] = {"mean": float(vals.mean()), "layout_ci95": list(cluster_bootstrap(vals, d[f"H{h}/decision/layout"][gap], nb, rng)),
                              "layouts": int(len(np.unique(d[f"H{h}/decision/layout"][gap])))}
                boot[f] = per
            node["recovery_layout_bootstrap"] = boot
        out["partB"][str(h)] = node
    # Part C
    for h in closed_h:
        c = [res[r]["partC"][str(h)] for r in runs]
        out["partC"][str(h)] = {"episodes_per_seed": [x["episodes"] for x in c],
                                **{v: across_seeds([x[f"{v}_matches_reference"] / x["episodes"] for x in c if x["episodes"]]) for v in VARIANTS},
                                "by_failure_type": {ft: {"episodes": sum(x["by_failure_type"].get(ft, {}).get("episodes", 0) for x in c),
                                                         **{v: sum(x["by_failure_type"].get(ft, {}).get(v, 0) for x in c) for v in VARIANTS}}
                                                    for ft in ("wall_bump", "turning", "other")}}
    # pre-registered reading (spec): on decision states where available, else held-out states
    reading = {}
    for h in (4, 8):
        node = out["partB"][str(h)].get("decision_states") or out["partB"][str(h)]["heldout_states"]
        rec = {f: node["decision_gap"][f]["mean"] for f in FIXES}
        p = out["partA"]["model"]["persistence"]
        accum = rec["teacher_forced"] >= 0.5 and p["p_wrong_given_prev_wrong"]["mean"] > 2 * p["p_wrong_given_prev_right"]["mean"]
        best_class = max(("fix_blocked", "fix_valid_forward", "fix_turn"), key=lambda f: rec[f])
        first_err = out["partA"]["model"]["persistence"]["first_error_class_share"]
        most_first = max(CLASSES, key=lambda c: first_err[c]["mean"])
        class_dom = rec[best_class] >= 0.5 and best_class == f"fix_{most_first}"
        reading[str(h)] = {"recovery": rec, "accumulation_dominates": bool(accum and all(rec[f] < 0.5 for f in ("fix_blocked", "fix_valid_forward", "fix_turn"))),
                           "class_dominates": best_class if class_dom else None, "largest_single_class_fix": best_class,
                           "most_common_first_error_class": most_first,
                           "verdict": ("accumulation" if accum and all(rec[f] < 0.5 for f in ("fix_blocked", "fix_valid_forward", "fix_turn"))
                                       else best_class if class_dom else "mixed")}
    out["reading"] = reading
    return out


def tables(s: dict) -> str:
    L = [f"# Rollout error attribution: tables ({len(s['runs'])} seeds; mean [95% t-CI over seeds])", "",
         f"Part A: {s['partA_states']} held-out start states per seed ({s['partA_layouts']} layouts), all 6,561 eight-step sequences each; "
         "the same states in every seed.",
         "All corrected variants are privileged diagnostic counterfactuals, not achievable models.", "",
         "## Pre-registered reading", ""]
    for h, r in s["reading"].items():
        L.append(f"- H = {h}: **{r['verdict']}**; gap recovered: " + ", ".join(f"{k} {v:.2f}" for k, v in r["recovery"].items())
                 + f"; largest single-class fix {r['largest_single_class_fix']}; most common first-error class {r['most_common_first_error_class']}")
    for v in ("model", "teacher_forced"):
        L += ["", f"## Part A, {v} rollout: decoded pose accuracy by step k (class of the true transition at step k)", "",
              "| class | " + " | ".join(f"k={k}" for k in range(1, 9)) + " |", "|---|" + "---|" * 8]
        for grp in (*CLASSES, "combined"):
            L.append(f"| {grp} | " + " | ".join(fmt(x) for x in s["partA"][v][grp]["pose_correct"]) + " |")
        L += ["", f"Position error (cells) and orientation error by step, {v}, combined:", "",
              "| metric | " + " | ".join(f"k={k}" for k in range(1, 9)) + " |", "|---|" + "---|" * 8]
        for m in ("position_error", "orientation_error", "latent_error"):
            L.append(f"| {m} | " + " | ".join(fmt(x, 2) for x in s["partA"][v]["combined"][m]) + " |")
        p = s["partA"][v]["persistence"]
        L += ["", f"Persistence ({v}): P(wrong | previous wrong) {fmt(p['p_wrong_given_prev_wrong'])}, P(wrong | previous right) "
              f"{fmt(p['p_wrong_given_prev_right'])}; sequences with an error {fmt(p['share_sequences_with_error'])}, mean first-error step "
              f"{fmt(p['first_error_step_mean'], 2)}; first-error class: " + ", ".join(f"{c} {fmt(x)}" for c, x in p["first_error_class_share"].items())]
    L += ["", "## Part A: accumulation (model − teacher-forced), combined", "", "| metric | " + " | ".join(f"k={k}" for k in range(1, 9)) + " |",
          "|---|" + "---|" * 8]
    for m, row in s["partA"]["accumulation_model_minus_tf"].items():
        L.append(f"| {m} | " + " | ".join(fmt(x) for x in row) + " |")
    L += ["", "## Part A: model pose accuracy by run length of consecutive same-class transitions", "",
          "| class | " + " | ".join(f"run={k}" for k in range(1, 9)) + " |", "|---|" + "---|" * 8]
    for c, row in s["partA"]["run_length"].items():
        L.append(f"| {c} | " + " | ".join(fmt(x) for x in row) + " |")
    lay = s["layout"]["partA_step8_pose_accuracy_across_layouts"]
    L += ["", f"Layout-level variation of step-8 pose accuracy (model): p10 {fmt(lay[10])}, median {fmt(lay[50])}, p90 {fmt(lay[90])}", ""]
    for h, node in s["partB"].items():
        for setname in ("heldout_states", "decision_states"):
            if setname not in node:
                continue
            n = node[setname]
            L += [f"## Part B, H = {h}, {setname}", "",
                  "| variant | agrees with fix_all | first action Q*-optimal | regret | pairwise rank agreement | sequence top-1 agrees | Δ optimal vs model | Δ regret vs model |",
                  "|---|---|---|---|---|---|---|---|"]
            for v in VARIANTS:
                d = n["diff_vs_model"].get(v, {})
                L.append(f"| {v} | {fmt(n[v]['agrees_with_fix_all'])} | {fmt(n[v]['optimal'])} | {fmt(n[v]['regret'], 4)} "
                         f"| {fmt(n[v]['pairwise_rank_agreement'])} | {fmt(n[v]['sequence_top1_agrees'])} | {fmt(d.get('optimal'))} | {fmt(d.get('regret'), 4)} |")
            g = n["decision_gap"]
            L += ["", f"Decision gap (model ≠ fix_all): share {fmt(g['model_differs_share'])}; recovered by " + ", ".join(f"{f} {fmt(g[f])}" for f in FIXES), ""]
        if "recovery_layout_bootstrap" in node:
            L += [f"Within-seed layout-cluster bootstrap of gap recovery at decision states (H = {h}; mean [95%], layouts):", ""]
            for f, per in node["recovery_layout_bootstrap"].items():
                L.append(f"- {f}: " + "; ".join(f"{r}: {v['mean']:.2f} [{v['layout_ci95'][0]:.2f}, {v['layout_ci95'][1]:.2f}] ({v['layouts']})" for r, v in per.items()))
            L += ["", f"Logged decisions reproduced by the model variant: mismatches {node['logged_decision_mismatches']} over decision states {node['decision_states_n']}", ""]
    for h, c in s["partC"].items():
        L += [f"## Part C, H = {h}: baseline fails, perfect-dynamics reference succeeds (first divergent decision)", "",
              f"Episodes per seed: {c['episodes_per_seed']}", "", "| variant | share reproducing the reference's action |", "|---|---|"]
        for v in VARIANTS:
            L.append(f"| {v} | {fmt(c[v])} |")
        L += ["", "| baseline failure type | episodes | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
        for ft, x in c["by_failure_type"].items():
            if x["episodes"]:
                L.append(f"| {ft} | {x['episodes']} | " + " | ".join(f"{x[v] / x['episodes']:.2f}" for v in VARIANTS) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def charts(s: dict) -> dict[str, Chart]:
    out = {}
    c = Chart("Decoded pose accuracy along the rollout (held-out layouts)", "rollout step k", "share of steps decoded correctly", y_range=(0.0, 1.0))
    for i, (v, label) in enumerate((("model", "autoregressive (model)"), ("teacher_forced", "teacher-forced (no accumulation)"))):
        c.series.append(Series(label, f"var(--series-{i + 1})", [(float(k + 1), x) for k, x in enumerate(s["partA"][v]["combined"]["pose_correct"])],
                               marker=("circle", "square")[i]))
    out["pose_accuracy_by_step"] = c
    c = Chart("Model rollout: pose accuracy by step and transition class", "rollout step k", "share decoded correctly", y_range=(0.0, 1.0))
    for i, cls in enumerate(CLASSES):
        c.series.append(Series(cls, f"var(--series-{i + 1})", [(float(k + 1), x) for k, x in enumerate(s["partA"]["model"][cls]["pose_correct"])],
                               marker=("circle", "square", "triangle")[i]))
    out["pose_accuracy_by_class"] = c
    c = Chart("Share of the decision gap (model ≠ perfect dynamics) recovered by each correction", "planning horizon H", "share recovered", y_range=(0.0, 1.0))
    for i, f in enumerate(FIXES):
        pts = []
        for h, node in s["partB"].items():
            n = node.get("decision_states") or node["heldout_states"]
            pts.append((float(h), n["decision_gap"][f]))
        c.series.append(Series(f, f"var(--series-{i + 1})", pts, marker=("circle", "square", "triangle", "diamond")[i]))
    out["decision_gap_recovery"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    ra = require(config, "rollout_attribution")
    root = Path(ra["output_root"])
    s = summarize(root, [int(h) for h in ra["horizons"]], int(require(config, "closed_loop_eval.bootstrap_seed")),
                  int(require(config, "closed_loop_eval.bootstrap_resamples")))
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps(s["reading"], indent=1))


if __name__ == "__main__":
    main()
