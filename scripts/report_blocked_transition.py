"""Report the blocked-transition diagnostic (docs/blocked_transition_spec.md) across training seeds.

Usage (from the repository root, after scripts.run_blocked_transition for every seed):
    python -m scripts.report_blocked_transition
Writes <blocked_transition.output_root>/{summary.json, tables.md, trajectories.md, figures/*.svg}.
Seeds are the replication unit (mean [95% t-CI over seeds]); transitions and decisions are not replications.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.evaluation.blocked_transition import CLASSES
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

HEADS = ("A", "B", "C")
CATS = ("bump_in_cycle", "bump_isolated", "blocked_turned", "clear_forward_chosen")
S1_KEYS = ("true_disp_median", "pred_disp_median", "pred_err_median", "pred_disp_over_clear_scale_median", "decoded_correct",
           "decoded_position_changed", "decoded_orientation_changed", "p_term_mean", "p_term_max")
ACTION = {0: "L", 1: "R", 2: "F"}


def fmt(x: dict, d: int = 3) -> str:
    if not x or x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    return f"{x['mean']:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci else "")


def summarize(root: Path) -> dict:
    runs = sorted(p.parent.name for p in root.glob("topdown_seed*/results.json"))
    if not runs:
        raise FileNotFoundError(f"no results under {root}")
    res = {r: json.loads((root / r / "results.json").read_text()) for r in runs}
    s2 = {r: dict(np.load(root / r / "stage2.npz")) for r in runs}
    horizons = sorted({int(k.split("_H")[1]) for k in res[runs[0]]["stage2"]})
    out = {"runs": runs, "horizons": horizons, "blocked_frames_checked": [res[r]["blocked_frames_checked"] for r in runs],
           "stage1": {}, "stage1_contrast": {}, "probes": {}, "stage2": {}, "stage2_by_category": {}}
    for cls in CLASSES:
        out["stage1"][cls] = {k: across_seeds([res[r]["stage1"][cls][k] for r in runs]) for k in S1_KEYS}
        out["stage1"][cls]["n"] = [res[r]["stage1"][cls]["n"] for r in runs]
        for h in HEADS:
            out["stage1"][cls][f"value_gain_vs_true_{h}"] = across_seeds([res[r]["stage1"][cls][f"value_gain_vs_true_{h}"] for r in runs])
            out["stage1"][cls][f"value_gain_vs_now_{h}"] = across_seeds([res[r]["stage1"][cls][f"value_gain_vs_now_{h}"] for r in runs])
    out["clear_forward_scale"] = across_seeds([res[r]["stage1"]["clear_forward_median_true_displacement"] for r in runs])
    for k in ("decoded_correct", "pred_err_median"):
        out["stage1_contrast"][f"blocked_minus_clear_{k}"] = across_seeds(
            [res[r]["stage1"]["blocked_forward"][k] - res[r]["stage1"]["clear_forward"][k] for r in runs])
    for n in res[runs[0]]["probes"]:
        out["probes"][n] = {k: across_seeds([res[r]["probes"][n][k] for r in runs]) for k in res[runs[0]]["probes"][n] if k != "l2"}
    for key in res[runs[0]]["stage2"]:
        out["stage2"][key] = {k: across_seeds([res[r]["stage2"][key][k] for r in runs])
                              for k in ("first_bump_true_dynamics_still_forward", "first_bump_decoded_stationary")}
        out["stage2"][key]["episodes_with_bump"] = [res[r]["stage2"][key]["episodes_with_bump"] for r in runs]
        out["stage2"][key]["period1_cycle_episodes"] = [res[r]["stage2"][key]["period1_cycle_episodes"] for r in runs]
        out["stage2"][key]["logged_fav_max_abs_diff"] = max(res[r]["stage2"][key]["logged_fav_max_abs_diff"] for r in runs)
        out["stage2"][key]["decision_mismatches"] = sum(res[r]["stage2"][key]["logged_decision_mismatches"] for r in runs)
        out["stage2"][key]["decisions_scored"] = sum(res[r]["stage2"][key]["decisions_scored"] for r in runs)
    for head in HEADS:
        for h in horizons:
            for cat in CATS:
                vals = {}
                for k in ("true_dyn_forward", "model_forward", "decoded_stationary", "pred_disp", "value_gain", "fav_gap_model", "fav_gap_true"):
                    per = []
                    for r in runs:
                        m = (s2[r]["head"] == head) & (s2[r]["H"] == h) & (s2[r]["cat"] == cat)
                        per.append(float(np.mean(s2[r][k][m].astype(float))) if m.any() else None)
                    vals[k] = across_seeds(per)
                vals["n_unique_decisions"] = [int(((s2[r]["head"] == head) & (s2[r]["H"] == h) & (s2[r]["cat"] == cat)).sum()) for r in runs]
                out["stage2_by_category"][f"{head}_H{h}_{cat}"] = vals
    return out


def tables(s: dict) -> str:
    L = [f"# Blocked-transition diagnostic: tables ({len(s['runs'])} seeds; mean [95% t-CI over seeds])", "",
         f"Blocked moves checked in the simulator (frame and pose unchanged): {s['blocked_frames_checked']} per seed, all passed.",
         f"Reference scale: median true latent displacement of a clear forward move = {fmt(s['clear_forward_scale'], 2)}.", "",
         "## Stage 1: transitions on held-out layouts", "",
         "| class | transitions per seed | true displacement | predicted displacement | prediction error | pred. displ. / clear scale "
         "| decoded pose correct | decoded position changed | decoded orientation changed | P(term) mean | P(term) max |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cls in CLASSES:
        m = s["stage1"][cls]
        L.append(f"| {cls} | {min(m['n'])}–{max(m['n'])} | {fmt(m['true_disp_median'], 2)} | {fmt(m['pred_disp_median'], 2)} "
                 f"| {fmt(m['pred_err_median'], 2)} | {fmt(m['pred_disp_over_clear_scale_median'])} | {fmt(m['decoded_correct'])} "
                 f"| {fmt(m['decoded_position_changed'])} | {fmt(m['decoded_orientation_changed'])} | {fmt(m['p_term_mean'], 4)} "
                 f"| {fmt(m['p_term_max'], 3)} |")
    L += ["", "Blocked − clear forward (within seed): " + "; ".join(f"{k} {fmt(v)}" for k, v in s["stage1_contrast"].items()), "",
          "**Spurious value change, V̂(ẑ′) − V̂(z′) (prediction vs true successor):**", "", "| class | A | B | C |", "|---|---|---|---|"]
    for cls in CLASSES:
        L.append(f"| {cls} | " + " | ".join(fmt(s["stage1"][cls][f"value_gain_vs_true_{h}"], 4) for h in HEADS) + " |")
    L += ["", "## Stage 1: linear probes (fit on true latents of training layouts), true vs predicted successor", "",
          "| probe | " + " | ".join(f"{c} true | {c} pred" for c in CLASSES) + " |", "|---|" + "---|" * (2 * len(CLASSES))]
    for n, p in s["probes"].items():
        L.append(f"| {n} | " + " | ".join(f"{fmt(p[f'{c}/true_successor'])} | {fmt(p[f'{c}/predicted_successor'])}" for c in CLASSES) + " |")
    L += ["", "## Stage 2: the planner's wall-bump decisions (closed-loop episodes)", "",
          "| head, H | episodes with a bump (per seed) | period-1 cycle episodes | at the first bump: true dynamics would still choose forward "
          "| at the first bump: prediction decodes as stationary | logged decisions reproduced | logged-score recompute max |Δ| |",
          "|---|---|---|---|---|---|---|"]
    for key, m in s["stage2"].items():
        L.append(f"| {key} | {m['episodes_with_bump']} | {m['period1_cycle_episodes']} | {fmt(m['first_bump_true_dynamics_still_forward'])} "
                 f"| {fmt(m['first_bump_decoded_stationary'])} | {m['decisions_scored'] - m['decision_mismatches']}/{m['decisions_scored']} "
                 f"| {m['logged_fav_max_abs_diff']:.1e} |")
    L += ["", "## Stage 2 by decision category (unique decisions; categories may overlap for a state)", "",
          "| head, H | category | decisions per seed | model picks forward | true dynamics picks forward | prediction decodes stationary "
          "| predicted displacement (forward) | V̂(ẑ_fwd) − V̂(z) | J gap fwd − best turn, model | same, true dynamics |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, m in s["stage2_by_category"].items():
        head_h, cat = key.split("_", 2)[0] + "_" + key.split("_", 2)[1], key.split("_", 2)[2]
        L.append(f"| {head_h} | {cat} | {m['n_unique_decisions']} | {fmt(m['model_forward'])} | {fmt(m['true_dyn_forward'])} "
                 f"| {fmt(m['decoded_stationary'])} | {fmt(m['pred_disp'], 2)} | {fmt(m['value_gain'], 4)} | {fmt(m['fav_gap_model'], 4)} "
                 f"| {fmt(m['fav_gap_true'], 4)} |")
    return "\n".join(L) + "\n"


def trajectories_md(root: Path, run: str) -> str:
    trajs = json.loads((root / run / "trajectories.json").read_text())
    L = [f"# Representative closed-loop trajectories ({run}, head C, H = 1; first 2 episodes of each type, fixed rule)", "",
         "Columns: pose (x, y, dir), steps to goal, action, Q*(L/R/F), planner first-action values (L/R/F), true next pose, "
         "nearest pose to the predicted next latent. Up to 12 steps per episode.", ""]
    for t in trajs:
        L += [f"## {t['kind']}: env seed {t['env_seed']} (episode {t['episode']}, length {t['length']}, "
              f"cycle onset {t['cycle_onset']}, period {t['cycle_period']})", "",
              "| t | pose | d | action | Q* | planner values | true next | decoded prediction |", "|---|---|---|---|---|---|---|---|"]
        for st in t["steps"]:
            L.append(f"| {st['t']} | {tuple(st['pose'])} | {st['steps_to_goal']:.0f} | {ACTION[st['action']]} | "
                     f"{'/'.join(f'{q:.3f}' for q in st['q_star'])} | {'/'.join(f'{q:.3f}' for q in st['fav'])} | {tuple(st['true_next'])} "
                     f"| {tuple(st['decoded_prediction'])}{'' if st['decoded_prediction'] == st['true_next'] else ' ✗'} |")
        L.append("")
    return "\n".join(L)


def charts(s: dict) -> dict[str, Chart]:
    out = {}
    c = Chart("Latent displacement by transition class (held-out layouts)", "class (1 blocked fwd, 2 clear fwd, 3 turn)",
              "median latent displacement")
    for i, (k, label) in enumerate((("true_disp_median", "true ‖z′ − z‖"), ("pred_disp_median", "predicted ‖ẑ′ − z‖"))):
        c.series.append(Series(label, f"var(--series-{i + 1})", [(float(j + 1), s["stage1"][cls][k]) for j, cls in enumerate(CLASSES)],
                               marker=("circle", "square")[i]))
    out["displacement_by_class"] = c
    c = Chart("Semantic accuracy of the predicted successor (nearest-pose decoding)", "class (1 blocked fwd, 2 clear fwd, 3 turn)",
              "share decoded correctly", y_range=(0.0, 1.0))
    c.series.append(Series("decoded pose = true successor", "var(--series-1)",
                           [(float(j + 1), s["stage1"][cls]["decoded_correct"]) for j, cls in enumerate(CLASSES)]))
    out["decoded_correct_by_class"] = c
    c = Chart("At the first wall bump: would true dynamics still choose forward?", "planning horizon H", "share of episodes",
              y_range=(0.0, 1.0))
    for i, head in enumerate(HEADS):
        c.series.append(Series(head, f"var(--series-{i + 1})",
                               [(float(h), s["stage2"][f"{head}_H{h}"]["first_bump_true_dynamics_still_forward"]) for h in s["horizons"]],
                               marker=("circle", "square", "triangle")[i]))
    out["first_bump_true_dynamics_forward"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    root = Path(require(load_config(args.experiment, []), "blocked_transition.output_root"))
    s = summarize(root)
    (root / "summary.json").write_text(json.dumps(s, indent=2))
    (root / "tables.md").write_text(tables(s))
    (root / "trajectories.md").write_text(trajectories_md(root, s["runs"][0]))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps({k: v["first_bump_true_dynamics_still_forward"]["mean"] for k, v in s["stage2"].items()}, indent=1))


if __name__ == "__main__":
    main()
