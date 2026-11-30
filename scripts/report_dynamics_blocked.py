"""Report the blocked-forward dynamics intervention (docs/dynamics_blocked_spec.md) across training seeds.

Usage (from the repository root, after scripts.train_dynamics_blocked, scripts.eval_dynamics_blocked and the
closed-loop runs for every seed):
    python -m scripts.report_dynamics_blocked
Writes <dynamics_blocked.output_root>/{summary.json, tables.md, figures/*.svg}.
Baseline closed-loop runs are the existing ones of outputs/closed_loop_eval/ (same episodes, same dynamics;
reproduction checked). Seeds are the replication unit; episode differences are paired within seed.
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.envs.minigrid import layout_key, make_minigrid_sim
from world_model.evaluation.closed_loop_eval import cluster_bootstrap
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

VARIANTS = ("v1_oversample", "v2_stepweight")
REFS = ("ref_blocked", "ref_all")
HORIZONS = (1, 4, 8)
OUTCOMES = ("success", "return", "discounted_return", "timeout", "wall_bump", "turning_loop")


def fmt(x: dict, d: int = 3) -> str:
    if not x or x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    return f"{x['mean']:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}] ({x['positive']}/{x['negative']})" if ci else "")


def episodes(path: Path) -> list[dict]:
    eps = json.loads(path.read_text())
    for e in eps:
        e["wall_bump"] = float(e["cycle_period"] == 1)
        e["turning_loop"] = float(e["cycle_period"] == 2)
    return eps


def summarize(config: dict) -> dict:
    db = require(config, "dynamics_blocked")
    root, base_root = Path(db["output_root"]), Path(require(config, "closed_loop_eval.output_root"))
    runs = sorted(p.parent.name for p in root.glob("topdown_seed*/mechanism.json"))
    if not runs:
        raise FileNotFoundError(f"no mechanism results under {root}")
    mech = {r: json.loads((root / r / "mechanism.json").read_text())["conditions"] for r in runs}
    conds = ["baseline", *VARIANTS]
    out = {"runs": runs, "training": {}, "reproduction": {}, "mechanism": {}, "mechanism_diff": {}, "closed_loop": {},
           "closed_loop_diff": {}, "per_seed": {}, "attribution": {}}
    for v in ("baseline_retrain", *VARIANTS):
        s = [json.loads((root / r / v / "summary.json").read_text()) for r in runs]
        out["training"][v] = {"converged": sum(bool(x["dynamics"]["converged"]) for x in s),
                              "epochs": [x["dynamics"]["epochs_run"] for x in s],
                              "val_loss": across_seeds([x["dynamics"]["val_loss"] for x in s]),
                              "blocked_shares": s[0]["blocked"], "parameters": s[0]["parameters"]}
        if v == "baseline_retrain":
            out["training"][v]["equals_core_checkpoint"] = [bool(x["equals_core_checkpoint"]) for x in s]
    for r in runs:
        rep = json.loads((root / r / "closed_loop" / "baseline_check" / "report.json").read_text())
        out["reproduction"][r] = rep["A_H1"]["reproduction"]
    for c in conds:
        m = {}
        for cls in ("blocked_forward", "clear_forward", "turn"):
            for k in ("decoded_correct", "pred_disp_median", "pred_err_median", "p_term_mean"):
                m[f"{cls}/{k}"] = across_seeds([mech[r][c]["stage1"][cls][k] for r in runs])
        for k in range(8):
            m[f"mse_k{k + 1}"] = across_seeds([mech[r][c]["prediction_mse_by_k"][k] for r in runs])
        for h in HORIZONS:
            m[f"first_bump_still_forward_H{h}"] = across_seeds([mech[r][c]["first_bump"][str(h)]["still_forward"] for r in runs])
        out["mechanism"][c] = m
        if c != "baseline":
            out["mechanism_diff"][c] = {k: across_seeds([(mech[r][c]["stage1"][k.split("/")[0]][k.split("/")[1]]
                                                          - mech[r]["baseline"]["stage1"][k.split("/")[0]][k.split("/")[1]])
                                                         for r in runs])
                                        for k in ("blocked_forward/decoded_correct", "clear_forward/decoded_correct",
                                                  "turn/decoded_correct", "blocked_forward/pred_disp_median")}
            for k in (1, 4, 8):
                out["mechanism_diff"][c][f"mse_k{k}"] = across_seeds(
                    [mech[r][c]["prediction_mse_by_k"][k - 1] - mech[r]["baseline"]["prediction_mse_by_k"][k - 1] for r in runs])
    # closed loop: baseline (existing runs), variants, references
    sim, layout_of = make_minigrid_sim(config), {}
    rng = np.random.default_rng(int(require(config, "closed_loop_eval.bootstrap_seed")))
    nb = int(require(config, "closed_loop_eval.bootstrap_resamples"))

    def run_dir(r, cond, head):
        if cond == "baseline":
            return base_root / r / head
        return root / r / "closed_loop" / cond / head

    for head, cond_list in (("A", ["baseline", *VARIANTS, *REFS]), ("C", ["baseline", *VARIANTS])):
        for h in HORIZONS:
            data = {c: {r: episodes(run_dir(r, c, head) / f"H{h}_episodes.json") for r in runs} for c in cond_list}
            for c in cond_list:
                out["closed_loop"].setdefault(head, {}).setdefault(str(h), {})[c] = {
                    o: across_seeds([np.mean([e[o] for e in data[c][r]]) for r in runs]) for o in OUTCOMES}
            for c in cond_list[1:]:
                res = {}
                for o in OUTCOMES:
                    per = []
                    for r in runs:
                        a, b = data["baseline"][r], data[c][r]
                        if [e["env_seed"] for e in a] != [e["env_seed"] for e in b]:
                            raise AssertionError(f"{c} {r}: episodes not matched to the baseline")
                        diff = np.array([float(y[o]) - float(x[o]) for x, y in zip(a, b)])
                        per.append(float(diff.mean()))
                        if o == "success":
                            for e in a:
                                if e["env_seed"] not in layout_of:
                                    sim.reset(e["env_seed"])
                                    layout_of[e["env_seed"]] = layout_key(sim)
                            lay = np.array([zlib.crc32(layout_of[e["env_seed"]].encode()) for e in a])  # stable across processes
                            out["per_seed"].setdefault(head, {}).setdefault(str(h), {}).setdefault(c, {})[r] = {
                                "mean": float(diff.mean()), "layout_bootstrap_ci95": list(cluster_bootstrap(diff, lay, nb, rng))}
                    res[o] = across_seeds(per)
                out["closed_loop_diff"].setdefault(head, {}).setdefault(str(h), {})[c] = res
    for h in HORIZONS:
        d = out["closed_loop_diff"]["A"][str(h)]
        gb, ga = d["ref_blocked"]["success"]["mean"], d["ref_all"]["success"]["mean"]
        out["attribution"][str(h)] = {"ref_blocked_gain": d["ref_blocked"]["success"], "ref_all_gain": d["ref_all"]["success"],
                                      "blocked_share_of_all": gb / ga if ga else None,
                                      **{f"{v}_share_of_ref_blocked": (d[v]["success"]["mean"] / gb if gb else None) for v in VARIANTS}}

    def pos(x):
        return bool(x.get("ci95") and x["ci95"][0] > 0)

    out["criterion"] = {}
    for v in VARIANTS:
        out["criterion"][v] = {
            "mechanism_blocked_decoding_improves": pos(out["mechanism_diff"][v]["blocked_forward/decoded_correct"]),
            "success_H4_improves": pos(out["closed_loop_diff"]["A"]["4"][v]["success"]),
            "success_H8_improves": pos(out["closed_loop_diff"]["A"]["8"][v]["success"])}
        out["criterion"][v]["primary_met"] = all(out["criterion"][v].values())
    return out


def tables(s: dict) -> str:
    L = [f"# Blocked-forward dynamics intervention: tables ({len(s['runs'])} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
         f"Pre-registered criteria (head A): {s['criterion']}", "", "## Training", "",
         "| condition | parameters | converged | epochs | val loss (unweighted) | blocked share of sampled windows | blocked share of loss weight |",
         "|---|---|---|---|---|---|---|"]
    for v, t in s["training"].items():
        b = t["blocked_shares"]
        L.append(f"| {v} | {t['parameters']:,} | {t['converged']}/{len(s['runs'])} | {t['epochs']} | {fmt(t['val_loss'], 4)} "
                 f"| {b['sampled_window_share']:.1%} | {b['loss_weight_share']:.1%} |")
    L += ["", f"Baseline retrain = core-suite checkpoint (bit-identical): {s['training']['baseline_retrain']['equals_core_checkpoint']}",
          "Closed-loop reproduction (baseline-retrain dynamics vs existing run, head A, H = 1): "
          + "; ".join(f"{r}: {v['episodes']} episodes, {v['episode_mismatches']} mismatches, actions identical {v['actions_and_poses_identical']}"
                      for r, v in s["reproduction"].items()), "",
          "## 1. Mechanism: transition semantics on held-out layouts (nearest-pose decoding)", "",
          "| condition | blocked decoded correct | blocked pred. displacement | clear-forward decoded correct | turn decoded correct | MSE k=1 | MSE k=4 | MSE k=8 |",
          "|---|---|---|---|---|---|---|---|"]
    for c, m in s["mechanism"].items():
        L.append(f"| {c} | {fmt(m['blocked_forward/decoded_correct'])} | {fmt(m['blocked_forward/pred_disp_median'], 2)} "
                 f"| {fmt(m['clear_forward/decoded_correct'])} | {fmt(m['turn/decoded_correct'])} | {fmt(m['mse_k1'], 4)} "
                 f"| {fmt(m['mse_k4'], 4)} | {fmt(m['mse_k8'], 4)} |")
    L += ["", "| variant − baseline | blocked decoded correct | clear-forward decoded | turn decoded | blocked displacement | MSE k=1 | MSE k=4 | MSE k=8 |",
          "|---|---|---|---|---|---|---|---|"]
    for c, m in s["mechanism_diff"].items():
        L.append(f"| {c} | {fmt(m['blocked_forward/decoded_correct'])} | {fmt(m['clear_forward/decoded_correct'])} | {fmt(m['turn/decoded_correct'])} "
                 f"| {fmt(m['blocked_forward/pred_disp_median'], 2)} | {fmt(m['mse_k1'], 4)} | {fmt(m['mse_k4'], 4)} | {fmt(m['mse_k8'], 4)} |")
    L += ["", "## 2. First-bump persistence at the baseline's first-bump states (head A; planner still chooses forward)", "",
          "| condition | H = 1 | H = 4 | H = 8 |", "|---|---|---|---|"]
    for c, m in s["mechanism"].items():
        L.append(f"| {c} | " + " | ".join(fmt(m[f'first_bump_still_forward_H{h}']) for h in HORIZONS) + " |")
    for head in ("A", "C"):
        L += ["", f"## 3–4. Closed loop, head {head} (200 matched episodes per seed)", "",
              "| H | condition | success | return | discounted return | timeout | wall-bump cycle | turning loop |", "|---|---|---|---|---|---|---|---|"]
        for h in HORIZONS:
            for c, m in s["closed_loop"][head][str(h)].items():
                L.append(f"| {h} | {c} | {fmt(m['success'])} | {fmt(m['return'])} | {fmt(m['discounted_return'])} | {fmt(m['timeout'])} "
                         f"| {fmt(m['wall_bump'])} | {fmt(m['turning_loop'])} |")
            for c, m in s["closed_loop_diff"][head][str(h)].items():
                L.append(f"| {h} | **{c} − baseline** | {fmt(m['success'])} | {fmt(m['return'])} | {fmt(m['discounted_return'])} "
                         f"| {fmt(m['timeout'])} | {fmt(m['wall_bump'])} | {fmt(m['turning_loop'])} |")
    L += ["", "## Per seed: success difference vs baseline (mean [layout-cluster bootstrap 95%]), head A", "",
          "| H | condition | " + " | ".join(s["runs"]) + " |", "|---|---|" + "---|" * len(s["runs"])]
    for h in HORIZONS:
        for c, row in s["per_seed"]["A"][str(h)].items():
            L.append(f"| {h} | {c} | " + " | ".join(f"{row[r]['mean']:.3f} [{row[r]['layout_bootstrap_ci95'][0]:.3f}, "
                                                    f"{row[r]['layout_bootstrap_ci95'][1]:.3f}]" for r in s["runs"]) + " |")
    L += ["", "## Attribution (head A): blocked-only fix vs all-dynamics fix (privileged references)", "",
          "| H | R-blocked − baseline | R-all − baseline | blocked share of the all-dynamics gain | V1 share of R-blocked | V2 share of R-blocked |",
          "|---|---|---|---|---|---|"]
    f2 = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    for h, a in s["attribution"].items():
        L.append(f"| {h} | {fmt(a['ref_blocked_gain'])} | {fmt(a['ref_all_gain'])} | {f2(a['blocked_share_of_all'])} "
                 f"| {f2(a['v1_oversample_share_of_ref_blocked'])} | {f2(a['v2_stepweight_share_of_ref_blocked'])} |")
    return "\n".join(L) + "\n"


def charts(s: dict) -> dict[str, Chart]:
    out = {}
    for o, ylab in (("success", "success rate"), ("wall_bump", "share of episodes ending in a wall-bump cycle")):
        c = Chart(f"Head A: {ylab} (mean, 95% CI over seeds)", "planning horizon H", ylab)
        for i, cond in enumerate(["baseline", *VARIANTS, *REFS]):
            c.series.append(Series(cond, f"var(--series-{i + 1})", [(float(h), s["closed_loop"]["A"][str(h)][cond][o]) for h in HORIZONS],
                                   marker=("circle", "square", "triangle", "diamond", "circle")[i], dashed=cond in REFS))
        out[f"{o}_head_A"] = c
    c = Chart("Blocked-move semantic accuracy on held-out layouts", "condition (1 baseline, 2 V1 oversample, 3 V2 step weight)",
              "decoded pose correct", y_range=(0.0, 1.0))
    for i, cls in enumerate(("blocked_forward", "clear_forward", "turn")):
        c.series.append(Series(cls, f"var(--series-{i + 1})",
                               [(float(j + 1), s["mechanism"][cond][f"{cls}/decoded_correct"]) for j, cond in enumerate(["baseline", *VARIANTS])],
                               marker=("circle", "square", "triangle")[i]))
    out["decoded_correct_by_condition"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    root = Path(require(config, "dynamics_blocked.output_root"))
    s = summarize(config)
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps({"criterion": s["criterion"], "attribution": {h: a["blocked_share_of_all"] for h, a in s["attribution"].items()}}, indent=1))


if __name__ == "__main__":
    main()
