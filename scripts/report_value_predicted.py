"""Report the predicted-latent value experiment (docs/value_predicted_spec.md) across training seeds.

Usage (from the repository root, after scripts.run_value_predicted and the closed-loop runs for every seed):
    python -m scripts.report_value_predicted
Writes <value_predicted.output_root>/{summary.json, tables.md, figures/*.svg, examples.md}.
Seeds are the replications; B - A and C - A are paired within seed on identical states and actions.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scripts.report_value_ranking import closed_loop
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

HEADS = ("A", "B", "C", "A_prime", "s4")
SETS = ("held_out", "visited_H1", "visited_H4", "visited_H8", "train_parents", "train_unseen_poses")
KINDS = ("pred", "true")
METRICS = {"sibling_d1": ("sibling", "d1"), "greedy_optimal": ("greedy_optimal",), "greedy_regret": ("greedy_regret",),
           "rmse": ("value", "rmse"), "bias": ("value", "bias"), "calibration_slope": ("value", "calibration_slope")}
CLOSED = ("success", "return", "length_successful", "regret", "optimal", "oscillation")
HORIZONS = ("1", "4", "8")


def pick(node, path):
    for k in path:
        node = node[k]
    return node


def fmt(x: dict, d: int = 3) -> str:
    if not x or x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    return f"{x['mean']:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}] ({x['positive']}/{x['negative']})" if ci else "")


def failure_modes(directory: Path, horizon: str) -> dict:
    """Per episode: success, or a timeout that is oscillating (>= 50% of steps at poses visited >= 5 times) or wandering."""
    eps = json.loads((directory / f"H{horizon}_episodes.json").read_text())
    data = np.load(directory / f"H{horizon}.npz")
    modes = {"success": 0, "timeout_oscillating": 0, "timeout_wandering": 0}
    closest = []
    for e in eps:
        if e["success"]:
            modes["success"] += 1
            continue
        mask = data["env_seed"] == e["env_seed"]
        poses = data["pose_index"][mask]
        _, inverse, counts = np.unique(poses, return_inverse=True, return_counts=True)
        modes["timeout_oscillating" if np.mean(counts[inverse] >= 5) >= 0.5 else "timeout_wandering"] += 1
        closest.append(float(data["steps_to_goal"][mask].min()))
    n = len(eps)
    return {**{k: v / n for k, v in modes.items()}, "failed_min_steps_to_goal": float(np.mean(closest)) if closest else None}


def summarize(config: dict) -> dict:
    vp = require(config, "value_predicted")
    root = Path(vp["output_root"])
    runs = sorted(p.parent.name for p in root.glob("topdown_seed*/results.json"))
    if not runs:
        raise FileNotFoundError(f"no results under {root}")
    res = {r: json.loads((root / r / "results.json").read_text()) for r in runs}
    count_keys = res[runs[0]]["sets"][SETS[0]].keys()
    set_counts = {st: {k: [res[r]["sets"][st][k] for r in runs] for k in count_keys} for st in SETS}
    if any(res[r]["examples"] != res[runs[0]]["examples"] for r in runs):
        raise ValueError("training examples differ across seeds; they should be seed-independent")
    out = {"runs": runs, "counts": {"examples": res[runs[0]]["examples"], "sets": set_counts},
           "checks": {r: res[r]["checks"] for r in runs},
           "training": {c: {"trainable_parameters": res[runs[0]]["training"][c]["trainable_parameters"],
                            "settings": res[runs[0]]["training"][c]["settings"],
                            "converged": sum(bool(res[r]["training"][c]["converged"]) for r in runs),
                            "epochs_run": across_seeds([res[r]["training"][c]["epochs_run"] for r in runs]),
                            "val_mse": across_seeds([res[r]["training"][c]["val_mse"] for r in runs])} for c in ("A", "B", "C")},
           "fixed": {}, "diff": {}}
    for h in HEADS:
        out["fixed"][h] = {s: {k: {m: across_seeds([pick(res[r]["heads"][h][s][k], p) for r in runs]) for m, p in METRICS.items()}
                               for k in KINDS} for s in SETS}
        for s in SETS:
            out["fixed"][h][s]["sensitivity"] = across_seeds([res[r]["heads"][h][s]["sensitivity"] for r in runs])
    for cond in ("B", "C", "s4"):
        out["diff"][f"{cond}-A"] = {s: {k: {m: across_seeds([pick(res[r]["heads"][cond][s][k], p) - pick(res[r]["heads"]["A"][s][k], p)
                                                          for r in runs]) for m, p in METRICS.items()} for k in KINDS} for s in SETS}
        for s in SETS:
            out["diff"][f"{cond}-A"][s]["sensitivity"] = across_seeds(
                [res[r]["heads"][cond][s]["sensitivity"] - res[r]["heads"]["A"][s]["sensitivity"] for r in runs])
    out["planner"] = {H: {h: {"optimal": across_seeds([res[r]["planner_first_action_optimal"][H][h] for r in runs]),
                              "regret": across_seeds([res[r]["planner_first_action_regret"][H][h] for r in runs])} for h in HEADS}
                      for H in HORIZONS}
    out["planner_diff"] = {H: {f"{c}-A": across_seeds([res[r]["planner_first_action_optimal"][H][c]
                                                      - res[r]["planner_first_action_optimal"][H]["A"] for r in runs])
                               for c in ("B", "C")} for H in HORIZONS}
    cl_runs = [r for r in runs if all((root / r / "closed_loop" / c / "H8_episodes.json").exists() for c in ("A", "B", "C"))]
    if cl_runs:
        cl = {r: {c: closed_loop(root / r / "closed_loop" / c) for c in ("A", "B", "C")} for r in cl_runs}
        fm = {r: {c: {H: failure_modes(root / r / "closed_loop" / c, H) for H in HORIZONS} for c in ("A", "B", "C")} for r in cl_runs}
        out["closed_loop"] = {
            "runs": cl_runs,
            "heads": {c: {H: {k: across_seeds([cl[r][c][H][k] for r in cl_runs]) for k in CLOSED} for H in HORIZONS}
                      for c in ("A", "B", "C")},
            "diff": {f"{c}-A": {H: {k: across_seeds([(cl[r][c][H][k] or 0) - (cl[r]["A"][H][k] or 0) for r in cl_runs
                                                      if cl[r][c][H][k] is not None and cl[r]["A"][H][k] is not None])
                                    for k in CLOSED} for H in HORIZONS} for c in ("B", "C")},
            "failure_modes": {c: {H: {k: across_seeds([fm[r][c][H][k] for r in cl_runs]) for k in fm[cl_runs[0]][c][H]}
                                  for H in HORIZONS} for c in ("A", "B", "C")}}
    else:
        out["closed_loop"] = None
    d = out["diff"]["B-A"]
    margin = float(vp["non_inferiority_margin"])

    def pos(x):
        return bool(x.get("ci95") and x["ci95"][0] > 0)

    out["criterion"] = {
        "primary_held_out_pred_sibling": pos(d["held_out"]["pred"]["sibling_d1"]),
        "primary_held_out_pred_greedy": pos(d["held_out"]["pred"]["greedy_optimal"]),
        "visited_H1_pred_sibling": pos(d["visited_H1"]["pred"]["sibling_d1"]),
        "visited_H1_pred_greedy": pos(d["visited_H1"]["pred"]["greedy_optimal"]),
        "true_latents_non_inferior": bool(d["held_out"]["true"]["greedy_optimal"].get("ci95")
                                          and d["held_out"]["true"]["greedy_optimal"]["ci95"][0] > -margin)}
    out["criterion"]["primary_met"] = out["criterion"]["primary_held_out_pred_sibling"] and out["criterion"]["primary_held_out_pred_greedy"]
    if out["closed_loop"]:
        out["criterion"]["closed_loop_H1_success_B_gt_A"] = pos(out["closed_loop"]["diff"]["B-A"]["1"]["success"])
    return out


def tables(s: dict) -> str:
    L = [f"# Predicted-latent value training: tables ({len(s['runs'])} seeds; mean [95% t-CI over seeds] (signs +/−))", "",
         f"Pre-registered criteria: {s['criterion']}", "",
         "## Counts (training examples identical across seeds; set counts as min–max over seeds: visited sets differ by seed)", "",
         f"- training examples: {s['counts']['examples']['train']}", f"- validation examples: {s['counts']['examples']['val']}", ""]
    L += ["| set | states | layouts | state-action pairs | terminal successors | tied sibling pairs | states with >1 optimal action |",
          "|---|---|---|---|---|---|---|"]
    rng = lambda v: f"{min(v)}" if min(v) == max(v) else f"{min(v)}–{max(v)}"  # noqa: E731
    for n, c in s["counts"]["sets"].items():
        L.append(f"| {n} | {rng(c['states'])} | {rng(c['layouts'])} | {rng(c['state_action_pairs'])} | {rng(c['terminal_successors'])} "
                 f"| {rng(c['tied_sibling_pairs'])} | {rng(c['multiple_optimal_actions'])} |")
    L += ["", "## Training", "", "| condition | trainable params | converged | epochs | val MSE |", "|---|---|---|---|---|"]
    for c, t in s["training"].items():
        L.append(f"| {c} | {t['trainable_parameters']:,} | {t['converged']}/{len(s['runs'])} | {fmt(t['epochs_run'], 0)} | {fmt(t['val_mse'], 5)} |")
    L += ["", f"Settings (all conditions): {s['training']['A']['settings']}", ""]
    for st in SETS:
        for k in KINDS:
            L += [f"## {st}, {'PREDICTED' if k == 'pred' else 'true'} successor latents", "",
                  "| head | sibling \\|Δd\\| = 1 | greedy optimal | greedy regret | RMSE | bias | calib. slope |",
                  "|---|---|---|---|---|---|---|"]
            for h in HEADS:
                m = s["fixed"][h][st][k]
                L.append(f"| {h} | {fmt(m['sibling_d1'])} | {fmt(m['greedy_optimal'])} | {fmt(m['greedy_regret'], 4)} "
                         f"| {fmt(m['rmse'], 4)} | {fmt(m['bias'], 4)} | {fmt(m['calibration_slope'])} |")
            for c in ("B-A", "C-A"):
                m = s["diff"][c][st][k]
                L.append(f"| **{c}** | {fmt(m['sibling_d1'])} | {fmt(m['greedy_optimal'])} | {fmt(m['greedy_regret'], 4)} "
                         f"| {fmt(m['rmse'], 4)} | {fmt(m['bias'], 4)} | {fmt(m['calibration_slope'])} |")
            L.append("")
        L.append(f"Input sensitivity |V̂(ẑ′) − V̂(z(s′))| on {st}: " + ", ".join(
            f"{h} {fmt(s['fixed'][h][st]['sensitivity'], 4)}" for h in HEADS) + f"; B − A {fmt(s['diff']['B-A'][st]['sensitivity'], 4)}")
        L.append("")
    L += ["## Deployed planner's first action at fixed visited states (learned reward, termination, dynamics)", "",
          "| H | " + " | ".join(HEADS) + " | B − A | C − A |", "|---|" + "---|" * (len(HEADS) + 2)]
    for H in HORIZONS:
        L.append(f"| {H} | " + " | ".join(fmt(s["planner"][H][h]["optimal"]) for h in HEADS)
                 + f" | {fmt(s['planner_diff'][H]['B-A'])} | {fmt(s['planner_diff'][H]['C-A'])} |")
    cl = s["closed_loop"]
    if cl:
        L += ["", f"## Closed loop (receding-horizon planner; seeds {', '.join(cl['runs'])})", "",
              "| H | head | success | return | steps to goal (successes) | per-step regret | executed action optimal | oscillation |",
              "|---|---|---|---|---|---|---|---|"]
        for H in HORIZONS:
            for c in ("A", "B", "C"):
                m = cl["heads"][c][H]
                L.append(f"| {H} | {c} | {fmt(m['success'])} | {fmt(m['return'])} | {fmt(m['length_successful'], 1)} "
                         f"| {fmt(m['regret'], 4)} | {fmt(m['optimal'])} | {fmt(m['oscillation'])} |")
            for c in ("B-A", "C-A"):
                m = cl["diff"][c][H]
                L.append(f"| {H} | **{c}** | {fmt(m['success'])} | {fmt(m['return'])} | {fmt(m['length_successful'], 1)} "
                         f"| {fmt(m['regret'], 4)} | {fmt(m['optimal'])} | {fmt(m['oscillation'])} |")
        L += ["", "## Failure modes (share of the 30 episodes)", "",
              "| H | head | success | timeout, oscillating | timeout, wandering | failed: closest steps-to-goal |", "|---|---|---|---|---|---|"]
        for H in HORIZONS:
            for c in ("A", "B", "C"):
                m = cl["failure_modes"][c][H]
                L.append(f"| {H} | {c} | {fmt(m['success'])} | {fmt(m['timeout_oscillating'])} | {fmt(m['timeout_wandering'])} "
                         f"| {fmt(m['failed_min_steps_to_goal'], 1)} |")
    return "\n".join(L) + "\n"


def examples(root: Path, run: str, limit: int = 4) -> str:
    """Representative held-out states (seed `run`): B right / A wrong and A right / B wrong, on predicted latents."""
    a = np.load(root / run / "arrays.npz")
    vstar, steps = a["held_out/succ_vstar"], a["held_out/succ_steps"]
    live = np.isfinite(steps) & (steps > 0)
    best = np.where(live, vstar, -np.inf).argmax(1)
    pick_a = np.where(live, a["held_out/A/v_pred"], -np.inf).argmax(1)
    pick_b = np.where(live, a["held_out/B/v_pred"], -np.inf).argmax(1)
    tol = 1e-9
    ok = lambda p: np.take_along_axis(vstar, p[:, None], 1)[:, 0] >= vstar[np.arange(len(p)), best] - tol  # noqa: E731
    L = [f"# Representative held-out states ({run}; argmax of V̂ over non-terminal successors, predicted latents)", ""]
    for title, mask in (("B right, A wrong", ok(pick_b) & ~ok(pick_a)), ("A right, B wrong", ok(pick_a) & ~ok(pick_b))):
        idx = np.flatnonzero(mask)
        L += [f"## {title}: {len(idx)} of {len(mask)} states", "",
              "| layout seed | pose index | V*(s') L/R/F | V̂_A(ẑ') L/R/F | V̂_B(ẑ') L/R/F | V̂_A(z(s')) L/R/F |", "|---|---|---|---|---|---|"]
        for i in idx[:: max(1, len(idx) // limit)][:limit]:
            f3 = lambda v: "/".join(f"{x:.3f}" for x in v)  # noqa: E731
            L.append(f"| {a['held_out/layout_seed'][i]} | {a['held_out/pose_index'][i]} | {f3(vstar[i])} | {f3(a['held_out/A/v_pred'][i])} "
                     f"| {f3(a['held_out/B/v_pred'][i])} | {f3(a['held_out/A/v_true'][i])} |")
        L.append("")
    return "\n".join(L)


def charts(s: dict) -> dict[str, Chart]:
    out = {}
    for metric, ylab in (("greedy_optimal", "one-step greedy optimality"), ("sibling_d1", "sibling ranking |Δd| = 1")):
        c = Chart(f"{ylab}: predicted (solid) vs true (dashed) successor latents", "set (1 held-out, 2 visited H=1, 3 train parents)",
                  ylab, y_range=(0.4, 1.0))
        for i, h in enumerate(("A", "B")):
            for k, dashed in (("pred", False), ("true", True)):
                c.series.append(Series(f"{h} on {k}", f"var(--series-{i + 1})",
                                       [(float(j + 1), s["fixed"][h][st][k][metric]) for j, st in enumerate(("held_out", "visited_H1", "train_parents"))],
                                       dashed=dashed, marker=("circle", "square")[i]))
        out[f"{metric}_A_vs_B"] = c
    if s["closed_loop"]:
        c = Chart("Closed-loop success (receding-horizon planner)", "planning horizon H", "success rate", y_range=(0.0, 1.0))
        for i, h in enumerate(("A", "B", "C")):
            c.series.append(Series(h, f"var(--series-{i + 1})", [(float(H), s["closed_loop"]["heads"][h][H]["success"]) for H in HORIZONS],
                                   marker=("circle", "square", "triangle")[i]))
        out["closed_loop_success"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    root = Path(require(config, "value_predicted.output_root"))
    s = summarize(config)
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    (root / "examples.md").write_text(examples(root, s["runs"][0]))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps(s["criterion"], indent=2))


if __name__ == "__main__":
    main()
