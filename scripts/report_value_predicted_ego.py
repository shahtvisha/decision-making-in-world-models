"""Report the egocentric A vs B replication (docs/value_predicted_ego_spec.md) across training seeds.

Usage (from the repository root, after scripts.run_value_predicted --conditions A,B, the closed-loop runs and
scripts.eval_value_multistep --heads A,B for every egocentric seed):
    python -m scripts.report_value_predicted_ego
Writes outputs/value_predicted/egocentric_report/{summary.json, tables.md, figures/*.svg}.
Order: the confirmatory primary outcome (H = 1 success, B − A) first, then secondary, then exploratory.
The one-step latent prediction error ||f(z_s, a) - z(s')|| on the held-out successors is computed here, for both
observation modes (frozen models; evaluation only).
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.report_dynamics_blocked import OUTCOMES, episodes, fmt
from world_model.envs.minigrid import layout_key, make_minigrid_sim
from world_model.evaluation.closed_loop_eval import cluster_bootstrap
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.evaluation.planning_experiment import LayoutCache
from world_model.evaluation.value_predicted import successor_table
from world_model.evaluation.value_rootcause import all_eligible, expert_label_states, layout_tables
from world_model.training.run import load_trained
from world_model.utils.config import load_config, require

RUNS = [f"egocentric_seed{s}" for s in range(5)]
HORIZONS = (1, 4, 8)
ROOT = Path("outputs/value_predicted")
OUT = ROOT / "egocentric_report"
EXPERIMENTS = {"egocentric": Path("configs/experiments/value_predicted_egocentric.yaml"),
               "topdown": Path("configs/experiments/value_labels_topdown.yaml")}


def one_step_latent_error(mode: str, seed: int) -> float:
    """Mean ||f(z_s, a) - z(s')|| over the held-out (test-layout) eligible poses and all three actions."""
    config = load_config(EXPERIMENTS[mode], [f"reproducibility.seed={seed}", f"logging.run_name={mode}_seed{seed}"])
    trained = load_trained(config)
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], float(require(config, "task.discount")))
    test = expert_label_states(config, "test", sim, cache)
    tables, key_of = layout_tables(sim, cache, [s for s, _ in test], float(require(config, "value_rootcause.d_scale")))
    states = all_eligible(tables, {key_of[e] for e, _ in test})
    t = successor_table(states, tables, trained["world_model"].dynamics.eval())
    live = torch.as_tensor(~t["succ_terminal"])
    return float((t["z_pred"] - t["z_true"]).norm(dim=-1)[live].mean())


def verdict(x: dict) -> str:
    """The pre-specified interpretation of the primary outcome."""
    if x["mean"] is None:
        return "unavailable"
    if x.get("ci95") and x["ci95"][0] > 0:
        return "replicated"
    return "directionally consistent but inconclusive" if x["mean"] > 0 else "not replicated"


def summarize(config: dict) -> dict:
    out = {"runs": RUNS, "closed_loop": {}, "closed_loop_diff": {}, "per_seed": {}, "fixed_one_step": {}, "fixed_depth": {},
           "exploratory": {}, "training": {}, "gates": {}}
    sim, layout_of = make_minigrid_sim(config), {}
    rng = np.random.default_rng(int(require(config, "closed_loop_eval.bootstrap_seed")))
    nb = int(require(config, "closed_loop_eval.bootstrap_resamples"))
    for h in HORIZONS:
        data = {c: {r: episodes(ROOT / r / f"closed_loop_{c}" / c / f"H{h}_episodes.json") for r in RUNS} for c in ("A", "B")}
        out["closed_loop"][str(h)] = {c: {o: across_seeds([np.mean([e[o] for e in data[c][r]]) for r in RUNS]) for o in OUTCOMES}
                                      for c in ("A", "B")}
        diffs = {o: [] for o in OUTCOMES}
        for r in RUNS:
            a, b = data["A"][r], data["B"][r]
            if [e["env_seed"] for e in a] != [e["env_seed"] for e in b]:
                raise AssertionError(f"H{h} {r}: A and B episodes are not paired")
            for o in OUTCOMES:
                diffs[o].append(float(np.mean([float(y[o]) - float(x[o]) for x, y in zip(a, b)])))
            for e in a:
                if e["env_seed"] not in layout_of:
                    sim.reset(e["env_seed"])
                    layout_of[e["env_seed"]] = layout_key(sim)
            d = np.array([float(y["success"]) - float(x["success"]) for x, y in zip(a, b)])
            lay = np.array([zlib.crc32(layout_of[e["env_seed"]].encode()) for e in a])
            out["per_seed"].setdefault(str(h), {})[r] = {
                "A": float(np.mean([e["success"] for e in a])), "B": float(np.mean([e["success"] for e in b])),
                "diff": float(d.mean()), "layout_bootstrap_ci95": list(cluster_bootstrap(d, lay, nb, rng))}
        out["closed_loop_diff"][str(h)] = {o: across_seeds(v) for o, v in diffs.items()}
    out["primary"] = {"outcome": "closed-loop success at H = 1, B-ego − A-ego", **out["closed_loop_diff"]["1"]["success"],
                      "verdict": verdict(out["closed_loop_diff"]["1"]["success"])}
    res = {r: json.loads((ROOT / r / "results.json").read_text()) for r in RUNS}
    out["training"] = {c: {"epochs": [res[r]["training"][c]["epochs_run"] for r in RUNS],
                           "converged": sum(bool(res[r]["training"][c]["converged"]) for r in RUNS),
                           "val_mse": across_seeds([res[r]["training"][c]["val_mse"] for r in RUNS])} for c in ("A", "B")}
    out["gates"]["training"] = {r: {"examples": res[r]["examples"]["train"]["examples"],
                                    "target_vs_expert_max": max(res[r]["checks"][f"{s}_target_vs_expert_rollout_max_abs_diff"] for s in ("train", "val")),
                                    "unavailable": res[r]["unavailable"]} for r in RUNS}
    out["gates"]["evaluator"] = {r: json.loads((ROOT / "ego_gates" / f"core_seed{r[-1]}" / "report.json").read_text())["core_H1"]["core_reproduction"]
                                 for r in RUNS}
    out["gates"]["frame_audit"] = json.loads((ROOT / "ego_gates" / "frame_audit.json").read_text())
    # fixed states, one step (held-out layouts; the original B spec's fixed-state metrics)
    for kind in ("pred", "true"):
        m = {}
        for c in ("A", "B"):
            cell = [res[r]["heads"][c]["held_out"][kind] for r in RUNS]
            m[c] = {"greedy_optimal": across_seeds([x["greedy_optimal"] for x in cell]),
                    "greedy_regret": across_seeds([x["greedy_regret"] for x in cell]),
                    "sibling_d1": across_seeds([x["sibling"]["d1"] for x in cell]),
                    "sibling_overall": across_seeds([x["sibling"]["overall"] for x in cell]),
                    "rmse": across_seeds([x["value"]["rmse"] for x in cell]), "bias": across_seeds([x["value"]["bias"] for x in cell]),
                    "calibration_slope": across_seeds([x["value"]["calibration_slope"] for x in cell])}
        m["B-A"] = {k: across_seeds([res[r]["heads"]["B"]["held_out"][kind][k] - res[r]["heads"]["A"]["held_out"][kind][k]
                                     for r in RUNS]) for k in ("greedy_optimal", "greedy_regret")}
        m["B-A"]["sibling_d1"] = across_seeds([res[r]["heads"]["B"]["held_out"][kind]["sibling"]["d1"]
                                               - res[r]["heads"]["A"]["held_out"][kind]["sibling"]["d1"] for r in RUNS])
        out["fixed_one_step"][kind] = m
    # fixed states, planner objective at H = 1 / 4 / 8 (1,000 held-out states)
    fx = {r: json.loads((ROOT / r / "fixed_states" / "fixed_states.json").read_text()) for r in RUNS}
    for h in HORIZONS:
        cell = {c: [fx[r]["depths"][str(h)][c]["model"] for r in RUNS] for c in ("A", "B")}
        out["fixed_depth"][str(h)] = {
            **{f"{c}_optimal": across_seeds([x["optimal"] for x in cell[c]]) for c in ("A", "B")},
            **{f"{c}_regret": across_seeds([x["regret"] for x in cell[c]]) for c in ("A", "B")},
            **{f"{c}_sibling_d1": across_seeds([x["ranking"]["d1"] for x in cell[c]]) for c in ("A", "B")},
            "B-A_optimal": across_seeds([b["optimal"] - a["optimal"] for a, b in zip(cell["A"], cell["B"])]),
            "B-A_regret": across_seeds([b["regret"] - a["regret"] for a, b in zip(cell["A"], cell["B"])]),
            # exploratory: aliased vs non-aliased start states
            **{f"{c}_optimal_{g}": across_seeds([x[f"optimal_{g}"] for x in cell[c]]) for c in ("A", "B")
               for g in ("aliased", "not_aliased")},
            "B-A_optimal_aliased": across_seeds([b["optimal_aliased"] - a["optimal_aliased"] for a, b in zip(cell["A"], cell["B"])]),
            "B-A_optimal_not_aliased": across_seeds([b["optimal_not_aliased"] - a["optimal_not_aliased"]
                                                     for a, b in zip(cell["A"], cell["B"])])}
    out["exploratory"]["aliasing"] = {"aliased_start_states_of_1000": fx[RUNS[0]]["aliasing"]["aliased_start_states"],
                                      "vstar_range_among_aliased_poses_mean": fx[RUNS[0]]["aliasing"]["vstar_range_among_aliased_mean"]}
    # prediction diagnostic, both modes, same held-out poses
    out["prediction_one_step_latent_error"] = {mode: across_seeds([one_step_latent_error(mode, s) for s in range(5)])
                                               for mode in ("egocentric", "topdown")}
    # top-down reference (existing runs; same episodes)
    top = {h: [json.loads(Path(f"outputs/closed_loop_eval/topdown_seed{s}/{c}/H{h}_episodes.json").read_text())
               for s in range(5) for c in ("A", "B")] for h in HORIZONS}
    out["topdown_reference"] = {str(h): across_seeds([np.mean([e["success"] for e in top[h][2 * s + 1]]) - np.mean([e["success"] for e in top[h][2 * s]])
                                                      for s in range(5)]) for h in HORIZONS}
    return out


def tables(s: dict) -> str:
    p = s["primary"]
    L = ["# Egocentric A vs B replication: tables (5 seeds; mean [95% t-CI over seeds] (signs +/−))", "",
         "## Confirmatory primary outcome", "",
         f"**Closed-loop success at H = 1, B-ego − A-ego: {fmt(p)} → {p['verdict']}.**", "",
         "| seed | A | B | B − A [layout-cluster bootstrap CI] |", "|---|---|---|---|"]
    for r, x in s["per_seed"]["1"].items():
        ci = x["layout_bootstrap_ci95"]
        L.append(f"| {r} | {x['A']:.3f} | {x['B']:.3f} | {x['diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    L += ["", f"Top-down reference (existing runs, same episodes), B − A success: H = 1 {fmt(s['topdown_reference']['1'])}", "",
          "## Secondary (descriptive)", "", "### Closed loop (200 paired episodes per seed)", "",
          "| H | outcome | A | B | B − A |", "|---|---|---|---|---|"]
    for h in HORIZONS:
        for o in OUTCOMES:
            L.append(f"| {h} | {o} | {fmt(s['closed_loop'][str(h)]['A'][o])} | {fmt(s['closed_loop'][str(h)]['B'][o])} | {fmt(s['closed_loop_diff'][str(h)][o])} |")
    for h in (4, 8):
        L += ["", f"Per seed, H = {h}: " + "; ".join(f"{r[-1]}: {x['diff']:+.3f} [{x['layout_bootstrap_ci95'][0]:+.3f}, {x['layout_bootstrap_ci95'][1]:+.3f}]"
                                                    for r, x in s["per_seed"][str(h)].items())]
    L += ["", "### Fixed states, one step (held-out layouts, all eligible poses)", "",
          "| input | head | greedy optimal | greedy regret | sibling d1 | sibling overall | RMSE | bias | calib. slope |",
          "|---|---|---|---|---|---|---|---|---|"]
    for kind, m in s["fixed_one_step"].items():
        for c in ("A", "B"):
            x = m[c]
            L.append(f"| {kind} | {c} | {fmt(x['greedy_optimal'])} | {fmt(x['greedy_regret'], 4)} | {fmt(x['sibling_d1'])} | {fmt(x['sibling_overall'])} "
                     f"| {fmt(x['rmse'], 4)} | {fmt(x['bias'], 4)} | {fmt(x['calibration_slope'], 2)} |")
        L.append(f"| {kind} | B − A | {fmt(m['B-A']['greedy_optimal'])} | {fmt(m['B-A']['greedy_regret'], 4)} | {fmt(m['B-A']['sibling_d1'])} | | | | |")
    L += ["", "### Fixed states, deployed objective (1,000 held-out states, model rollouts)", "",
          "| H | A optimal | B optimal | B − A optimal | A regret | B regret | B − A regret | A sibling d1 | B sibling d1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        x = s["fixed_depth"][str(h)]
        L.append(f"| {h} | {fmt(x['A_optimal'])} | {fmt(x['B_optimal'])} | {fmt(x['B-A_optimal'])} | {fmt(x['A_regret'], 4)} | {fmt(x['B_regret'], 4)} "
                 f"| {fmt(x['B-A_regret'], 4)} | {fmt(x['A_sibling_d1'])} | {fmt(x['B_sibling_d1'])} |")
    e = s["prediction_one_step_latent_error"]
    L += ["", f"Prediction diagnostic, one-step latent error ||f(z_s, a) − z(s')|| on held-out poses: egocentric {fmt(e['egocentric'])}; "
              f"top-down {fmt(e['topdown'])} (frozen models; identical in A and B). The two modes use different encoders with "
          "different latent scales, so these values are not comparable across modes; each describes its own mode only.", "",
          "## Exploratory (no criteria): observation aliasing", "",
          f"Aliased start states (frame shared with another pose of the layout): {s['exploratory']['aliasing']['aliased_start_states_of_1000']} of 1,000; "
          f"mean V* range among the poses sharing such a frame: {s['exploratory']['aliasing']['vstar_range_among_aliased_poses_mean']:.3f}.", "",
          "| H | A optimal, aliased | B optimal, aliased | B − A, aliased | A optimal, not aliased | B optimal, not aliased | B − A, not aliased |",
          "|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        x = s["fixed_depth"][str(h)]
        L.append(f"| {h} | {fmt(x['A_optimal_aliased'])} | {fmt(x['B_optimal_aliased'])} | {fmt(x['B-A_optimal_aliased'])} "
                 f"| {fmt(x['A_optimal_not_aliased'])} | {fmt(x['B_optimal_not_aliased'])} | {fmt(x['B-A_optimal_not_aliased'])} |")
    L += ["", "## Training and gates", "", f"Training: {s['training']}", "", f"Gates: {s['gates']}"]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(EXPERIMENTS["egocentric"], [])
    s = summarize(config)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    (OUT / "tables.md").write_text(tables(s))
    c = Chart("Egocentric closed-loop success, A vs B (200 paired episodes per seed)", "planning horizon H", "success rate",
              y_range=(0.0, 0.5))
    for i, head in enumerate(("A", "B")):
        c.series.append(Series(f"{head}-ego", f"var(--series-{i + 1})",
                               [(float(h), s["closed_loop"][str(h)][head]["success"]) for h in HORIZONS], marker=("circle", "square")[i]))
    d = Chart("B − A closed-loop success by observation mode", "planning horizon H", "B − A success", zero_line=True)
    d.series.append(Series("egocentric", "var(--series-1)", [(float(h), s["closed_loop_diff"][str(h)]["success"]) for h in HORIZONS]))
    d.series.append(Series("top-down", "var(--series-2)", [(float(h), s["topdown_reference"][str(h)]) for h in HORIZONS],
                           marker="square"))
    for name, chart in (("closed_loop_success", c), ("b_minus_a_by_mode", d)):
        (OUT / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (OUT / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(tables(s))


if __name__ == "__main__":
    main()
