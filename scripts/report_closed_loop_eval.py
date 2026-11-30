"""Report the larger closed-loop evaluation (docs/closed_loop_eval_spec.md).

Usage (from the repository root, after scripts.run_closed_loop_eval for every seed):
    python -m scripts.report_closed_loop_eval
Writes <closed_loop_eval.output_root>/{summary.json, tables.md, matched_episodes.md, figures/*.svg}.
Seeds are the replication unit (t-interval over 5 seed means). Within a seed, intervals come from a cluster
bootstrap over layouts; the hierarchical bootstrap resamples layouts within the fixed seeds.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.envs.minigrid import layout_key, make_minigrid_sim
from world_model.evaluation.closed_loop_eval import cluster_bootstrap, first_divergence, hierarchical_bootstrap
from world_model.evaluation.figures import Chart, Series, across_seeds, chart_table, render_svg
from world_model.utils.config import load_config, require

CONDS = ("A", "B", "C")
PAIRS = (("C", "A"), ("B", "A"), ("C", "B"))
HORIZONS = (1, 4, 8)
OUTCOMES = ("success", "return", "discounted_return", "timeout", "persistent_cycle", "time_in_cycle", "unique_states",
            "repeat_occurrences", "longest_repeated_cycle", "fraction_in_repeated_cycles")
ACTION = {0: "left", 1: "right", 2: "forward"}


def fmt(x: dict, d: int = 3) -> str:
    if not x or x.get("mean") is None:
        return "–"
    ci = x.get("ci95")
    signs = f" ({x['positive']}/{x['negative']})" if "positive" in x and ci else ""
    return f"{x['mean']:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci else "") + signs


def fmt_boot(mean: float, ci) -> str:
    return f"{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def load(root: Path, sim) -> tuple[list[str], dict]:
    runs = sorted(p.name for p in root.glob("topdown_seed*") if (p / "C" / "H8_episodes.json").exists())
    if not runs:
        raise FileNotFoundError(f"no complete runs under {root}")
    data, layout_of = {}, {}
    for r in runs:
        data[r] = {}
        for c in CONDS:
            for h in HORIZONS:
                eps = json.loads((root / r / c / f"H{h}_episodes.json").read_text())
                for e in eps:
                    if e["env_seed"] not in layout_of:
                        sim.reset(e["env_seed"])
                        layout_of[e["env_seed"]] = layout_key(sim)
                data[r][(c, h)] = {"episodes": eps, "steps": dict(np.load(root / r / c / f"H{h}.npz"))}
    keys = {k: i for i, k in enumerate(sorted(set(layout_of.values())))}
    for r in runs:
        for v in data[r].values():
            v["layout"] = np.array([keys[layout_of[e["env_seed"]]] for e in v["episodes"]])
    return runs, data


def episode_values(d: dict, outcome: str) -> np.ndarray:
    return np.array([float(e[outcome]) for e in d["episodes"]])


def steps_of(d: dict, episode: int) -> dict:
    m = d["steps"]["episode"] == episode
    return {k: v[m] for k, v in d["steps"].items()}


def summarize(runs, data, cle) -> dict:
    rng = np.random.default_rng(int(cle["bootstrap_seed"]))
    nb, conf = int(cle["bootstrap_resamples"]), int(cle["confirmation_start"])
    first = data[runs[0]][("A", 1)]
    n_eps = len(first["episodes"])
    if not 0 < conf < n_eps:
        raise ValueError(f"confirmation_start {conf} leaves no confirmation episodes among {n_eps}")
    out = {"runs": runs, "episodes_per_seed": n_eps, "layouts": int(len(np.unique(first["layout"]))),
           "episodes_per_layout": {"min": int(np.bincount(first["layout"])[np.bincount(first["layout"]) > 0].min()),
                                   "max": int(np.bincount(first["layout"]).max())},
           "confirmation_episodes": n_eps - conf, "levels": {}, "pairs": {}, "per_seed": {}, "oscillation": {}, "matched": {}}
    for subset, sel in (("all", slice(None)), ("confirmation", slice(conf, None))):
        for h in HORIZONS:
            for c in CONDS:
                for o in OUTCOMES:
                    vals = [episode_values(data[r][(c, h)], o)[sel].mean() for r in runs]
                    out["levels"].setdefault(subset, {}).setdefault(str(h), {}).setdefault(c, {})[o] = across_seeds(vals)
                succ_len = [np.mean([e["length"] for e in data[r][(c, h)]["episodes"][sel] if e["success"]] or [np.nan]) for r in runs]
                out["levels"][subset][str(h)][c]["steps_to_goal_successes"] = across_seeds(succ_len)
            for x, y in PAIRS:
                name = f"{x}-{y}"
                res = {}
                for o in OUTCOMES:
                    per_seed, boot_in = [], []
                    for r in runs:
                        dx, dy = data[r][(x, h)], data[r][(y, h)]
                        diff = (episode_values(dx, o) - episode_values(dy, o))[sel]
                        lay = dx["layout"][sel]
                        per_seed.append(float(diff.mean()))
                        boot_in.append((diff, lay))
                        if o in ("success", "return", "discounted_return", "persistent_cycle", "time_in_cycle"):
                            lo, hi = cluster_bootstrap(diff, lay, nb, rng)
                            out["per_seed"].setdefault(subset, {}).setdefault(str(h), {}).setdefault(name, {}).setdefault(o, {})[r] = \
                                {"mean": float(diff.mean()), "layout_bootstrap_ci95": [lo, hi]}
                    res[o] = {**across_seeds(per_seed), "hierarchical_bootstrap_ci95": list(hierarchical_bootstrap(boot_in, nb, rng))}
                # steps to goal, paired on episodes both solve
                both = []
                for r in runs:
                    ex, ey = data[r][(x, h)]["episodes"], data[r][(y, h)]["episodes"]
                    pair = [a["length"] - b["length"] for a, b in zip(ex[sel], ey[sel]) if a["success"] and b["success"]]
                    both.append(float(np.mean(pair)) if pair else None)
                res["steps_to_goal_both_solved"] = across_seeds(both)
                out["pairs"].setdefault(subset, {}).setdefault(str(h), {})[name] = res
    # oscillation (all episodes)
    for h in HORIZONS:
        for c in CONDS:
            onsets, periods, cyc_success, nocyc_success, revisit_cycle = [], [], [], [], []
            for r in runs:
                eps = data[r][(c, h)]["episodes"]
                cyc = [e for e in eps if e["persistent_cycle"]]
                onsets += [e["cycle_onset"] for e in cyc]
                periods += [e["cycle_period"] for e in cyc]
                cyc_success.append(np.mean([e["success"] for e in cyc]) if cyc else np.nan)
                non = [e for e in eps if not e["persistent_cycle"]]
                nocyc_success.append(np.mean([e["success"] for e in non]) if non else np.nan)
                rv = [e for e in eps if e["first_revisit"] is not None]
                revisit_cycle.append(np.mean([e["revisit_starts_cycle"] for e in rv]) if rv else np.nan)
            out["oscillation"].setdefault(str(h), {})[c] = {
                "cycle_onset_median": float(np.median(onsets)) if onsets else None,
                "cycle_onset_quartiles": [float(np.percentile(onsets, q)) for q in (25, 75)] if onsets else None,
                "cycle_period_counts": {str(p): int(n) for p, n in zip(*np.unique(periods, return_counts=True))} if periods else {},
                "success_given_cycle": across_seeds(cyc_success), "success_given_no_cycle": across_seeds(nocyc_success),
                "share_revisits_starting_cycle": across_seeds(revisit_cycle)}
    # matched episodes and first divergence
    for h in HORIZONS:
        for x in ("B", "C"):
            cats = {"x_wins": [], "a_wins": [], "both": [], "neither": [], "identical": []}
            div = {"x_wins": [], "a_wins": []}
            for r in runs:
                da, dx = data[r][("A", h)], data[r][(x, h)]
                counts = {k: 0 for k in cats}
                for i, (ea, ex) in enumerate(zip(da["episodes"], dx["episodes"])):
                    sa, sx = steps_of(da, i), steps_of(dx, i)
                    if len(sa["action"]) == len(sx["action"]) and np.array_equal(sa["action"], sx["action"]):
                        counts["identical"] += 1
                    kind = ("both" if ea["success"] and ex["success"] else "neither" if not (ea["success"] or ex["success"])
                            else "x_wins" if ex["success"] else "a_wins")
                    counts[kind] += 1
                    if kind in div:
                        d = first_divergence(sa, sx)
                        if d is None:
                            raise AssertionError("discordant outcomes with identical trajectories")
                        loser = ea if kind == "x_wins" else ex
                        d.update({"seed": r, "episode": i, "env_seed": ea["env_seed"], "outcome": kind,
                                  "loser_cycle_onset": loser["cycle_onset"], "loser_cycle_period": loser["cycle_period"]})
                        div[kind].append(d)
                for k in cats:
                    cats[k].append(counts[k])
            summ = {}
            for kind, items in div.items():
                winner_opt = [d["b_optimal"] if kind == "x_wins" else d["a_optimal"] for d in items]
                loser_opt = [d["a_optimal"] if kind == "x_wins" else d["b_optimal"] for d in items]
                gap = [d["loser_cycle_onset"] - d["step"] for d in items if d["loser_cycle_onset"] is not None]
                summ[kind] = {"n": len(items), "winner_action_optimal": float(np.mean(winner_opt)) if items else None,
                              "loser_action_optimal": float(np.mean(loser_opt)) if items else None,
                              "divergence_step_median": float(np.median([d["step"] for d in items])) if items else None,
                              "steps_to_goal_at_divergence_median": float(np.median([d["steps_to_goal"] for d in items])) if items else None,
                              "loser_cycle_starts_after_divergence_median": float(np.median(gap)) if gap else None,
                              "loser_cycle_starts_within_2_steps": float(np.mean(np.array(gap) <= 2)) if gap else None}
            out["matched"].setdefault(str(h), {})[f"{x}_vs_A"] = {"counts_per_seed": cats, "divergence": summ,
                                                                   "examples": (div["x_wins"][:4] + div["a_wins"][:2])}
    p = out["pairs"]
    ok = lambda x: bool(x.get("ci95") and x["ci95"][0] > 0)  # noqa: E731
    out["criterion"] = {"C_minus_A_success_H1_all": ok(p["all"]["1"]["C-A"]["success"]),
                        "C_minus_A_success_H1_confirmation": ok(p["confirmation"]["1"]["C-A"]["success"])}
    out["criterion"]["confirmed"] = all(out["criterion"].values())
    return out


def tables(s: dict) -> str:
    L = [f"# Larger closed-loop evaluation: tables ({len(s['runs'])} seeds × {s['episodes_per_seed']} episodes; "
         f"{s['layouts']} distinct layouts, {s['episodes_per_layout']['min']}–{s['episodes_per_layout']['max']} episodes per layout; "
         f"confirmation set = {s['confirmation_episodes']} episodes never analysed before)", "",
         f"Seed-level mean [95% t-CI over {len(s['runs'])} seeds] (signs +/−); 'hier.' = hierarchical layout bootstrap, conditional on these seeds.",
         "", f"Pre-registered: {s['criterion']}", ""]
    for subset in ("all", "confirmation"):
        L += [f"## Paired differences, {subset} episodes", "",
              "| H | pair | success | hier. | return | discounted return | timeout | persistent cycle | time in cycle | steps to goal (both solved) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for h in HORIZONS:
            for pair, r in s["pairs"][subset][str(h)].items():
                L.append(f"| {h} | {pair} | {fmt(r['success'])} | {fmt_boot(r['success']['mean'], r['success']['hierarchical_bootstrap_ci95'])} "
                         f"| {fmt(r['return'])} | {fmt(r['discounted_return'])} | {fmt(r['timeout'])} | {fmt(r['persistent_cycle'])} "
                         f"| {fmt(r['time_in_cycle'], 1)} | {fmt(r['steps_to_goal_both_solved'], 2)} |")
        L += ["", f"## Levels, {subset} episodes", "",
              "| H | head | success | return | discounted return | timeout | steps to goal (successes) | persistent cycle | time in cycle | unique states |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for h in HORIZONS:
            for c in CONDS:
                m = s["levels"][subset][str(h)][c]
                L.append(f"| {h} | {c} | {fmt(m['success'])} | {fmt(m['return'])} | {fmt(m['discounted_return'])} | {fmt(m['timeout'])} "
                         f"| {fmt(m['steps_to_goal_successes'], 1)} | {fmt(m['persistent_cycle'])} | {fmt(m['time_in_cycle'], 1)} "
                         f"| {fmt(m['unique_states'], 1)} |")
        L.append("")
    L += ["## Per seed: paired success difference (mean [layout-cluster bootstrap 95%]), all episodes", "",
          "| H | pair | " + " | ".join(s["runs"]) + " |", "|---|---|" + "---|" * len(s["runs"])]
    for h in HORIZONS:
        for pair in ("C-A", "B-A", "C-B"):
            row = s["per_seed"]["all"][str(h)][pair]["success"]
            L.append(f"| {h} | {pair} | " + " | ".join(fmt_boot(row[r]["mean"], row[r]["layout_bootstrap_ci95"]) for r in s["runs"]) + " |")
    L += ["", "## Oscillation", "",
          "| H | head | success with cycle | success without cycle | revisits that start a cycle | cycle onset median [IQR] | cycle periods |",
          "|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        for c in CONDS:
            o = s["oscillation"][str(h)][c]
            iqr = o["cycle_onset_quartiles"]
            L.append(f"| {h} | {c} | {fmt(o['success_given_cycle'])} | {fmt(o['success_given_no_cycle'])} | {fmt(o['share_revisits_starting_cycle'])} "
                     f"| {o['cycle_onset_median']} [{iqr[0] if iqr else '–'}, {iqr[1] if iqr else '–'}] | {o['cycle_period_counts']} |")
    L += ["", "## Matched episodes (same start) and first divergence", "",
          "| H | pair | X wins / A wins / both / neither (sum over seeds) | identical trajectories | when X wins: X action optimal / A action optimal | A's cycle starts ≤ 2 steps after divergence | when A wins: A optimal / X optimal |",
          "|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        for pair, m in s["matched"][str(h)].items():
            c, dw, dl = m["counts_per_seed"], m["divergence"]["x_wins"], m["divergence"]["a_wins"]
            f2 = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
            L.append(f"| {h} | {pair} | {sum(c['x_wins'])} / {sum(c['a_wins'])} / {sum(c['both'])} / {sum(c['neither'])} "
                     f"| {sum(c['identical'])} | {f2(dw['winner_action_optimal'])} / {f2(dw['loser_action_optimal'])} "
                     f"| {f2(dw['loser_cycle_starts_within_2_steps'])} | {f2(dl['winner_action_optimal'])} / {f2(dl['loser_action_optimal'])} |")
    return "\n".join(L) + "\n"


def matched_md(s: dict) -> str:
    L = ["# Representative matched episodes (first divergence; fav = planner first-action values L/R/F)", ""]
    for h in HORIZONS:
        for pair, m in s["matched"][str(h)].items():
            L += [f"## H = {h}, {pair}", "", "| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            f3 = lambda v: "/".join(f"{x:.3f}" for x in v)  # noqa: E731
            for d in m["examples"]:
                L.append(f"| {d['seed']} | {d['env_seed']} | {'X succeeds, A fails' if d['outcome'] == 'x_wins' else 'A succeeds, X fails'} | {d['step']} | {d['steps_to_goal']:.0f} "
                         f"| {ACTION[d['action_a']]} ({f3(d['fav_a'])}) | {ACTION[d['action_b']]} ({f3(d['fav_b'])}) | {f3(d['q_star'])} "
                         f"| {d['a_optimal']} | {d['b_optimal']} | {d['loser_cycle_onset']} / {d['loser_cycle_period']} |")
            L.append("")
    return "\n".join(L)


def charts(s: dict) -> dict[str, Chart]:
    out = {}
    for o, ylab in (("success", "success rate"), ("discounted_return", "discounted return"), ("persistent_cycle", "share of episodes in a persistent cycle")):
        c = Chart(f"{ylab} by horizon (mean, 95% CI over {len(s['runs'])} seeds)", "planning horizon H", ylab)
        for i, cond in enumerate(CONDS):
            c.series.append(Series(cond, f"var(--series-{i + 1})", [(float(h), s["levels"]["all"][str(h)][cond][o]) for h in HORIZONS],
                                   marker=("circle", "square", "triangle")[i]))
        out[f"{o}_by_horizon"] = c
    c = Chart("Per-seed paired success difference, C − A and B − A (H = 1)", "training seed", "success difference", zero_line=True)
    for i, pair in enumerate(("C-A", "B-A")):
        row = s["per_seed"]["all"]["1"][pair]["success"]
        c.series.append(Series(pair, f"var(--series-{i + 1})",
                               [(float(j), {"mean": row[r]["mean"], "sem": None, "n": 1}) for j, r in enumerate(s["runs"])],
                               marker=("circle", "square")[i]))
    out["per_seed_success_difference_H1"] = c
    c = Chart("Time spent in a persistent cycle (steps per episode)", "planning horizon H", "steps in cycle")
    for i, cond in enumerate(CONDS):
        c.series.append(Series(cond, f"var(--series-{i + 1})", [(float(h), s["levels"]["all"][str(h)][cond]["time_in_cycle"]) for h in HORIZONS],
                               marker=("circle", "square", "triangle")[i]))
    out["time_in_cycle_by_horizon"] = c
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiments/value_labels_topdown.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.experiment, [])
    cle = require(config, "closed_loop_eval")
    root = Path(cle["output_root"])
    runs, data = load(root, make_minigrid_sim(config))
    s = summarize(runs, data, cle)
    (root / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    (root / "tables.md").write_text(tables(s))
    (root / "matched_episodes.md").write_text(matched_md(s))
    (root / "figures").mkdir(exist_ok=True)
    for name, chart in charts(s).items():
        (root / "figures" / f"{name}.svg").write_text(render_svg(chart))
        (root / "figures" / f"{name}.md").write_text(chart_table(chart))
    print(json.dumps(s["criterion"], indent=2))


if __name__ == "__main__":
    main()
