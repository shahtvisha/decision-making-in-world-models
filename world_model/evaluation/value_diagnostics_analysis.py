"""Per-seed summaries, cross-seed aggregation, tables and figures for the value diagnostics.

Every number is first computed within one training seed. Cross-seed statistics treat seeds
as the replications (mean, SEM, 95% Student-t interval). Distributions A (expert validation
states), B (planner-visited real states) and C (predicted latents) are never pooled.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from world_model.evaluation.figures import Chart, Series, chart_table, render_svg, t_interval
from world_model.evaluation.value_diagnostics import CHAIN, GAP_BINS, SCORES

STEP_BINS = (1, 2, 3)  # |Delta steps-to-goal| for state ranking; 3 means ">= 3"
MAX_D = 20  # steps-to-goal bins beyond this are pooled into MAX_D


# ---- per-seed metrics -------------------------------------------------------------------
def error_stats(predicted: np.ndarray, true: np.ndarray) -> dict[str, float]:
    e = np.asarray(predicted, float) - np.asarray(true, float)
    if e.size == 0:
        return {"n": 0}
    q = np.quantile(e, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(e.size), "mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)), **{f"q{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), q)}}


def by_steps(predicted, true, steps) -> dict[int, dict[str, float]]:
    """MAE, bias and mean prediction per steps-to-goal (calibration: mean V_hat vs V* of that d)."""
    steps = np.minimum(np.asarray(steps), MAX_D).astype(int)
    out = {}
    for d in np.unique(steps):
        m = steps == d
        e = np.asarray(predicted)[m] - np.asarray(true)[m]
        out[int(d)] = {"n": int(m.sum()), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
                       "mean_pred": float(np.mean(np.asarray(predicted)[m])), "mean_true": float(np.mean(np.asarray(true)[m]))}
    return out


def state_ranking(succ_vhat, succ_vstar, succ_steps, succ_terminal) -> dict[str, Any]:
    """Pairwise successor ranking at each state (pairs of the 3 successors), by |Delta steps-to-goal|.

    Terminal successors are excluded (V* = 0 there by convention; the planner scores reaching the goal
    through termination). Exact V* ties are excluded from accuracy and reported with their mean |Delta V_hat|.
    """
    correct = {b: 0.0 for b in STEP_BINS}
    total = {b: 0.0 for b in STEP_BINS}
    tie_gaps = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ok = ~(succ_terminal[:, i] | succ_terminal[:, j])
        dv, dh = succ_vstar[ok, i] - succ_vstar[ok, j], succ_vhat[ok, i] - succ_vhat[ok, j]
        dd = np.abs(succ_steps[ok, i] - succ_steps[ok, j])
        tied = np.abs(dv) <= 1e-9
        tie_gaps.extend(np.abs(dh[tied]).tolist())
        for b in STEP_BINS:
            m = ~tied & ((dd == b) if b < STEP_BINS[-1] else (dd >= b))
            correct[b] += float(np.sum(np.sign(dh[m]) == np.sign(dv[m])))
            total[b] += float(m.sum())
    return {"accuracy": {b: (correct[b] / total[b] if total[b] else float("nan")) for b in STEP_BINS},
            "pairs": total, "ties": len(tie_gaps), "tie_mean_abs_dvhat": float(np.mean(tie_gaps)) if tie_gaps else None}


def _unique_first(data: dict[str, np.ndarray]) -> np.ndarray:
    keys = list(zip(data["env_seed"].tolist(), data["pose_index"].tolist()))
    seen, first = set(), []
    for i, k in enumerate(keys):
        if k not in seen:
            seen.add(k)
            first.append(i)
    return np.array(first)


def summarize_horizon(data: dict[str, np.ndarray], episodes: list[dict[str, Any]], tau: float,
                      horizon: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # B: planner-visited real states.
    uniq = _unique_first(data)
    out["B_visit"] = error_stats(data["v_hat"], data["v_star"])
    out["B_unique"] = error_stats(data["v_hat"][uniq], data["v_star"][uniq])
    out["B_by_steps"] = by_steps(data["v_hat"], data["v_star"], data["steps_to_goal"])
    visits = np.bincount(np.unique(np.stack([data["env_seed"], data["pose_index"]], 1), axis=0,
                                   return_inverse=True)[1].ravel())
    out["B_coverage"] = {"visits": len(data["v_hat"]), "unique_states": len(uniq),
                         "max_visits": int(visits.max()), "fraction_visits_to_states_seen_5plus": float(
                             visits[visits >= 5].sum() / visits.sum()),
                         "outside_support_visit": float(np.mean(data["support"] > tau)),
                         "outside_support_unique": float(np.mean(data["support"][uniq] > tau)),
                         "steps_q": np.quantile(data["steps_to_goal"], [0.1, 0.5, 0.9]).tolist(),
                         "steps_hist": _hist(data["steps_to_goal"]),
                         "vstar_q": np.quantile(data["v_star"], [0.1, 0.5, 0.9]).tolist()}
    inside = data["support"] <= tau
    out["B_error_by_support"] = {"inside": error_stats(data["v_hat"][inside], data["v_star"][inside]),
                                 "outside": error_stats(data["v_hat"][~inside], data["v_star"][~inside]),
                                 "spearman_abs_error_vs_support": float(stats.spearmanr(
                                     np.abs(data["v_hat"] - data["v_star"]), data["support"]).statistic)}
    out["B_state_ranking"] = state_ranking(data["succ_vhat"], data["succ_vstar"], data["succ_steps"],
                                           data["succ_terminal"])
    # Per visit, states where the head misranks successors are over-weighted: the agent oscillates there.
    out["B_state_ranking_unique"] = state_ranking(data["succ_vhat"][uniq], data["succ_vstar"][uniq],
                                                  data["succ_steps"][uniq], data["succ_terminal"][uniq])
    # C: predicted latents, aligned with the actual states along the same sequence.
    mask, vpred, vreal, vstar = data["cand_mask"], data["cand_vpred"], data["cand_vreal"], data["cand_vstar"]
    out["C_by_k"] = {k + 1: error_stats(vpred[:, k][mask[:, k]], vstar[:, k][mask[:, k]]) for k in range(horizon)}
    mH = mask[:, -1]
    out["C_H"] = error_stats(vpred[mH, -1], vstar[mH, -1])
    out["C_H_by_steps"] = by_steps(vpred[mH, -1], vstar[mH, -1], data["cand_steps"][mH, -1])
    shift, real = vpred[mH, -1] - vreal[mH, -1], vreal[mH, -1] - vstar[mH, -1]
    latent = data["cand_latent_mse"][mH, -1]
    out["C_H_decomposition_subset"] = {
        "shift_mean": float(shift.mean()), "shift_abs": float(np.abs(shift).mean()),
        "real_mean": float(real.mean()), "real_abs": float(np.abs(real).mean()),
        "spearman_abs_shift_vs_latent_mse": float(stats.spearmanr(np.abs(shift), latent).statistic),
        "abs_shift_by_latent_mse_quartile": _binned(latent, np.abs(shift)),
        "latent_mse_q": np.quantile(latent, [0.25, 0.5, 0.75]).tolist()}
    live = data["n_live"] > 0
    w = data["n_live"][live]
    out["C_H_decomposition_all"] = {k: float(np.average(data[k][live], weights=w)) for k in (
        "shift_mean", "shift_abs", "realerr_mean", "realerr_abs", "total_mean", "total_abs")}
    out["C_outside_support_H"] = float(np.mean(data["cand_support_H"][mH] > tau))
    # Section 4: scores with predicted termination held fixed.
    out["J_terms"] = {k: float(np.mean(data[k])) for k in ("J_shift_mean", "J_value_mean", "J_term_mean",
                                                           "J_shift_abs", "J_value_abs", "J_term_abs")}
    out["termination"] = {k: float(np.mean(data[k])) for k in ("alive_brier", "alive_hat_mean", "alive_true_mean",
                                                               "reward_abs_err", "reward_mean_err")}
    out["selection"] = {n: {"first_action_optimal": float(np.mean(data[f"sel_{n}_optimal"])),
                            "sequence_top1": float(np.mean(data[f"sel_{n}_seq_top1"])),
                            "regret": float(np.mean(data[f"sel_{n}_regret"])),
                            "same_candidate_as_model": float(np.mean(data[f"sel_{n}_same"]))} for n in SCORES}
    attribution = data["attribution"]
    suboptimal = attribution != "optimal"
    out["attribution"] = {"suboptimal_steps": int(suboptimal.sum()), "steps": len(attribution),
                          **{label: float(np.mean(attribution[suboptimal] == label)) if suboptimal.any() else None
                             for _, label in CHAIN}}
    out["sequence_ranking"] = {}
    for n in SCORES[:-1]:
        correct, total = data[f"rank_{n}_correct"].sum(0), data[f"rank_{n}_total"].sum(0)
        out["sequence_ranking"][n] = {"accuracy_by_gap_bin": (correct / np.maximum(total, 1)).tolist(),
                                      "pairs_by_gap_bin": total.tolist(),
                                      "overall": float(correct.sum() / max(total.sum(), 1))}
    out["sequence_ranking"]["ties"] = float(data["rank_ties"].sum())
    out["episodes"] = failure_analysis(data, episodes, tau, horizon)
    return out


def failure_analysis(data, episodes, tau, horizon) -> dict[str, Any]:
    """Per episode: support, error growth along the selected sequence, attribution; failures vs successes."""
    sel = data["selected_is"]
    step_of = data["cand_step"][sel]
    err_sel = np.abs(data["cand_vpred"][sel] - data["cand_vstar"][sel])
    mask_sel = data["cand_mask"][sel]
    rows = []
    for ep in episodes:
        steps = np.flatnonzero(data["env_seed"] == ep["env_seed"])
        if steps.size == 0:
            continue
        slopes = []
        for s in steps:
            r = np.flatnonzero(step_of == s)
            if r.size and horizon > 1 and mask_sel[r[0]].sum() >= 2:
                k = np.flatnonzero(mask_sel[r[0]]) + 1
                slopes.append(np.polyfit(k, err_sel[r[0]][mask_sel[r[0]]], 1)[0])
        att = data["attribution"][steps]
        rows.append({"env_seed": ep["env_seed"], "success": ep["success"], "length": ep["length"],
                     "outside_support": float(np.mean(data["support"][steps] > tau)),
                     "error_slope_selected": float(np.mean(slopes)) if slopes else None,
                     "suboptimal": int(np.sum(att != "optimal")),
                     **{label: int(np.sum(att == label)) for _, label in CHAIN},
                     "same_as_vstar_actual": float(np.mean(data["sel_vstar_actual_same"][steps])),
                     "same_as_vstar_belief": float(np.mean(data["sel_vstar_belief_same"][steps]))})
    summary = {}
    for name, group in (("failed", [r for r in rows if not r["success"]]),
                        ("successful", [r for r in rows if r["success"]])):
        summary[name] = {"n": len(group), **{k: _nanmean([r[k] for r in group]) for k in (
            "outside_support", "error_slope_selected", "same_as_vstar_actual", "same_as_vstar_belief")}}
        sub = sum(r["suboptimal"] for r in group)
        summary[name].update({f"share_{label}": (sum(r[label] for r in group) / sub if sub else None)
                              for _, label in CHAIN})
    return {"per_episode": rows, "summary": summary}


def summarize_expert(expert: dict[str, np.ndarray], tau: float) -> dict[str, Any]:
    return {"A": error_stats(expert["v_hat"], expert["v_star"]),
            "A_by_steps": by_steps(expert["v_hat"], expert["v_star"], expert["steps"]),
            "A_state_ranking": state_ranking(expert["succ_vhat"], expert["succ_vstar"], expert["succ_steps"],
                                             expert["succ_terminal"]),
            "A_coverage": {"n": len(expert["v_hat"]), "steps_q": np.quantile(expert["steps"], [0.1, 0.5, 0.9]).tolist(),
                           "steps_hist": _hist(expert["steps"]),
                           "vstar_q": np.quantile(expert["v_star"], [0.1, 0.5, 0.9]).tolist(),
                           "outside_support": float(np.mean(expert["support"] > tau))},
            "encode_max_abs_diff": float(expert["encode_max_abs_diff"])}


def _hist(steps) -> dict[int, float]:
    steps = np.minimum(np.asarray(steps), MAX_D).astype(int)
    counts = np.bincount(steps, minlength=MAX_D + 1)
    return {d: float(counts[d] / counts.sum()) for d in range(MAX_D + 1)}


def _binned(x, y, quantiles=(0.25, 0.5, 0.75)) -> list[float]:
    edges = np.quantile(x, quantiles)
    which = np.digitize(x, edges)
    return [float(np.mean(y[which == b])) if np.any(which == b) else float("nan") for b in range(len(edges) + 1)]


def _nanmean(values) -> float | None:
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def summarize_seed(directory: Path) -> dict[str, Any]:
    collection = json.loads((directory / "collection.json").read_text())
    tau = collection["support_threshold_q95_A"]
    expert = dict(np.load(directory / "expert_validation.npz"))
    out = {"collection": collection, "tau": tau, **summarize_expert(expert, tau), "horizons": {}}
    for h in collection["horizons"]:
        data = dict(np.load(directory / f"H{h}.npz", allow_pickle=False))
        episodes = json.loads((directory / f"H{h}_episodes.json").read_text())
        out["horizons"][h] = summarize_horizon(data, episodes, tau, int(h))
    return out


# ---- cross-seed aggregation ---------------------------------------------------------------
def across(values) -> dict[str, Any]:
    values = [v for v in values if v is not None and np.isfinite(v)]
    n = len(values)
    if n == 0:
        return {"mean": None, "sem": None, "n": 0}
    sem = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else None
    ci = t_interval(float(np.mean(values)), sem, n)
    return {"mean": float(np.mean(values)), "sem": sem, "n": n, "ci95": list(ci) if ci else None,
            "per_seed": [float(v) for v in values]}


def get_path(d: dict, path: tuple) -> Any:
    for key in path:
        if d is None:
            return None
        d = d.get(key) if isinstance(d, dict) else (d[key] if isinstance(d, list) and key < len(d) else None)
    return d


def aggregate(seeds: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Cross-seed mean/SEM/CI for every numeric leaf that exists in all seeds (episode lists excluded)."""
    first = next(iter(seeds.values()))

    def walk(node, path):
        if isinstance(node, dict):
            return {k: walk(v, path + (k,)) for k, v in node.items() if k not in ("per_episode", "collection")}
        if isinstance(node, list) and node and all(isinstance(x, (int, float)) for x in node):
            return [across([get_path(s, path + (i,)) for s in seeds.values()]) for i in range(len(node))]
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            return across([get_path(s, path) for s in seeds.values()])
        return node
    result = walk(first, ())
    # Paired differences within seed, tested across seeds.
    result["paired"] = {}
    for h in first["horizons"]:
        for name, a, b in (("B_minus_A_mae", ("horizons", h, "B_visit", "mae"), ("A", "mae")),
                           ("B_unique_minus_A_mae", ("horizons", h, "B_unique", "mae"), ("A", "mae")),
                           ("C_H_minus_B_mae", ("horizons", h, "C_H", "mae"), ("horizons", h, "B_visit", "mae"))):
            diffs = [get_path(s, a) - get_path(s, b) for s in seeds.values()
                     if get_path(s, a) is not None and get_path(s, b) is not None]
            entry = across(diffs)
            entry["p_value_t"] = float(stats.ttest_1samp(diffs, 0).pvalue) if len(diffs) > 1 else None
            result["paired"][f"H{h}/{name}"] = entry
    return result


# ---- figures and markdown ------------------------------------------------------------------
COLOURS = ("var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)")
SHAPES = ("circle", "square", "triangle", "diamond")


def _series(name, i, points, dashed=False):
    return Series(name, "var(--baseline)" if dashed else COLOURS[i], points, dashed=dashed, marker=SHAPES[i % 4])


def _points(agg, path, xs) -> list[tuple[float, dict]]:
    pts = []
    for x in xs:
        node = get_path(agg, path(x))
        if isinstance(node, dict) and node.get("mean") is not None:
            pts.append((float(x), node))
    return pts


def build_charts(agg: dict[str, Any]) -> list[tuple[str, Chart]]:
    hs = sorted(agg["horizons"], key=int)
    hmax = hs[-1]
    charts = []
    ds = list(range(1, MAX_D + 1))
    c = Chart("Value MAE by steps-to-goal (A, B, C)", "steps to goal d", "mean |V̂ − V*|")
    c.series = [_series("A expert validation", 0, _points(agg, lambda d: ("A_by_steps", d, "mae"), ds)),
                _series(f"B planner-visited (H={hs[0]})", 1,
                        _points(agg, lambda d: ("horizons", hs[0], "B_by_steps", d, "mae"), ds)),
                _series(f"B planner-visited (H={hmax})", 2,
                        _points(agg, lambda d: ("horizons", hmax, "B_by_steps", d, "mae"), ds)),
                _series(f"C predicted latent, k=H={hmax}", 3,
                        _points(agg, lambda d: ("horizons", hmax, "C_H_by_steps", d, "mae"), ds))]
    charts.append(("mae_by_steps", c))
    c = Chart("Calibration: mean V̂ vs. V* (binned by steps to goal)", "steps to goal d", "value")
    c.series = [_series("V* (truth)", 0, _points(agg, lambda d: ("A_by_steps", d, "mean_true"), ds), dashed=True),
                _series("A expert validation", 0, _points(agg, lambda d: ("A_by_steps", d, "mean_pred"), ds)),
                _series(f"B planner-visited (H={hmax})", 1,
                        _points(agg, lambda d: ("horizons", hmax, "B_by_steps", d, "mean_pred"), ds)),
                _series(f"C predicted latent, k=H={hmax}", 3,
                        _points(agg, lambda d: ("horizons", hmax, "C_H_by_steps", d, "mean_pred"), ds))]
    charts.append(("calibration", c))
    for key, label in (("mae", "mean |V̂(ẑ_k) − V*(s_k)|"), ("bias", "mean V̂(ẑ_k) − V*(s_k)")):
        c = Chart(f"C: value error along imagined rollouts ({key})", "rollout step k", label, zero_line=key == "bias")
        c.series = [_series(f"H={h}", i, _points(agg, lambda k, h=h: ("horizons", h, "C_by_k", k, key),
                                                  range(1, int(h) + 1))) for i, h in enumerate(hs) if int(h) > 1]
        charts.append((f"C_by_k_{key}", c))
    for key, label in (("abs", "mean absolute value"), ("mean", "signed mean")):
        c = Chart(f"Decomposition at k=H ({label}; all candidates)", "planning horizon H", label,
                  zero_line=key == "mean")
        c.series = [_series("input shift V̂(ẑ_H) − V̂(z_H)", 0,
                            _points(agg, lambda h: ("horizons", h, "C_H_decomposition_all", f"shift_{key}"), hs)),
                    _series("real-state error V̂(z_H) − V*(s_H)", 1,
                            _points(agg, lambda h: ("horizons", h, "C_H_decomposition_all", f"realerr_{key}"), hs))]
        charts.append((f"decomposition_{key}", c))
    c = Chart("State-value ranking of successor states", "|Δ steps to goal| (3 = ≥3)", "pairwise accuracy",
              y_range=(0.0, 1.0))
    c.series = [_series("A expert validation", 0, _points(agg, lambda b: ("A_state_ranking", "accuracy", b), STEP_BINS)),
                *[_series(f"B planner-visited, unique states (H={h})", i + 1,
                          _points(agg, lambda b, h=h: ("horizons", h, "B_state_ranking_unique", "accuracy", b),
                                  STEP_BINS))
                  for i, h in enumerate(hs)]]
    charts.append(("state_ranking", c))
    bins = list(range(len(GAP_BINS) - 1))
    for h in hs[1:]:
        c = Chart(f"Candidate-sequence ranking vs. G_sim (H={h})",
                  "|ΔG_sim| bin (0: <0.02, 1: 0.02–0.04, 2: 0.04–0.06, 3: ≥0.06)", "pairwise accuracy", y_range=(0, 1))
        c.series = [_series(n, i, _points(agg, lambda b, n=n: ("horizons", h, "sequence_ranking", n,
                                                               "accuracy_by_gap_bin", b), bins))
                    for i, n in enumerate(SCORES[:-1])]
        charts.append((f"sequence_ranking_H{h}", c))
    c = Chart("Top-1: argmax's first action is Q*-optimal", "planning horizon H", "fraction of steps", y_range=(0, 1))
    c.series = [_series(n, i, _points(agg, lambda h, n=n: ("horizons", h, "selection", n, "first_action_optimal"), hs))
                for i, n in enumerate(SCORES[:-1])]
    charts.append(("top1", c))
    c = Chart("Attribution of suboptimal executed actions", "planning horizon H", "share of suboptimal steps",
              y_range=(0, 1))
    c.series = [_series(label, i, _points(agg, lambda h, label=label: ("horizons", h, "attribution", label), hs))
                for i, (_, label) in enumerate(CHAIN)]
    charts.append(("attribution", c))
    c = Chart("Coverage: steps-to-goal distribution", "steps to goal d", "fraction of states")
    c.series = [_series("A expert validation", 0, _points(agg, lambda d: ("A_coverage", "steps_hist", d), ds)),
                _series(f"B planner-visited, per visit (H={hmax})", 2,
                        _points(agg, lambda d: ("horizons", hmax, "B_coverage", "steps_hist", d), ds))]
    charts.append(("coverage_steps", c))
    return charts


def scatter_svg(title: str, groups: list[tuple[str, str, np.ndarray, np.ndarray]], size: int = 360) -> str:
    """Predicted vs. actual value scatter (one seed, deterministic subsample of up to 1500 points per group)."""
    pad = 46
    allv = np.concatenate([np.concatenate([x, y]) for _, _, x, y in groups])
    lo, hi = float(np.quantile(allv, 0.001)), float(np.quantile(allv, 0.999))
    sx = lambda v: pad + (v - lo) / (hi - lo) * (size - pad - 10)  # noqa: E731
    sy = lambda v: size - pad - (v - lo) / (hi - lo) * (size - pad - 10)  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size + 30}" role="img" '
           f'aria-label="{html.escape(title)}">',
           '<style>svg{--surface-1:#fff;--text-secondary:#666;--grid:#e4e4e4;--series-1:#257de0;--series-2:#f47230;'
           '--series-3:#00b894;font:11px system-ui,sans-serif}@media (prefers-color-scheme:dark){svg{--surface-1:#191919;'
           '--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888}}</style>',
           f'<rect width="{size}" height="{size + 30}" fill="var(--surface-1)"/>',
           f'<text x="{pad}" y="14" fill="var(--text-secondary)" font-weight="600">{html.escape(title)}</text>',
           f'<line x1="{sx(lo)}" y1="{sy(lo)}" x2="{sx(hi)}" y2="{sy(hi)}" stroke="var(--grid)" stroke-width="1.5"/>',
           f'<text x="{size / 2}" y="{size - 8}" text-anchor="middle" fill="var(--text-secondary)">V* (truth)</text>',
           f'<text x="12" y="{size / 2}" transform="rotate(-90 12 {size / 2})" text-anchor="middle" '
           f'fill="var(--text-secondary)">V̂</text>']
    for v in np.linspace(lo, hi, 4):
        out.append(f'<text x="{sx(v)}" y="{size - pad + 14}" text-anchor="middle" fill="var(--text-secondary)">{v:.2f}</text>')
        out.append(f'<text x="{pad - 4}" y="{sy(v) + 3}" text-anchor="end" fill="var(--text-secondary)">{v:.2f}</text>')
    rng = np.random.default_rng(0)
    for i, (name, colour, truth, pred) in enumerate(groups):
        idx = rng.choice(len(truth), size=min(1500, len(truth)), replace=False)
        for t, p in zip(truth[idx], pred[idx]):
            if lo <= t <= hi and lo <= p <= hi:
                out.append(f'<circle cx="{sx(t):.1f}" cy="{sy(p):.1f}" r="2" fill="{colour}" fill-opacity="0.35"/>')
        out.append(f'<rect x="{pad + 120 * i}" y="{size + 12}" width="10" height="10" fill="{colour}"/>'
                   f'<text x="{pad + 14 + 120 * i}" y="{size + 21}" fill="var(--text-secondary)">{html.escape(name)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def seed_table(seeds: dict[int, dict], rows: list[tuple[str, tuple]]) -> str:
    """Markdown table: one row per metric, one column per seed, plus mean [95% CI] across seeds."""
    header = "| metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean [95% CI] |\n|---|" + "---|" * (
        len(seeds) + 1)
    lines = [header]
    for label, path in rows:
        values = [get_path(s, path) for s in seeds.values()]
        agg = across(values)
        ci = f"{agg['mean']:.4f} [{agg['ci95'][0]:.4f}, {agg['ci95'][1]:.4f}]" if agg.get("ci95") else (
            f"{agg['mean']:.4f}" if agg["mean"] is not None else "n/a")
        lines.append(f"| {label} | " + " | ".join("n/a" if v is None else f"{v:.4f}" for v in values) + f" | {ci} |")
    return "\n".join(lines)


def figures_html(charts: list[tuple[str, Chart]], svgs: dict[str, str], scatters: list[str]) -> str:
    blocks = "".join(f"<figure>{svgs[stem]}<details><summary>table</summary>{chart_table(chart)}</details></figure>"
                     for stem, chart in charts)
    return ("<!doctype html><html><head><meta charset='utf-8'><title>Value diagnostics</title><style>"
            "body{margin:0;font:13px system-ui,sans-serif;background:#fff;color:#191919;padding:16px 20px}"
            "@media (prefers-color-scheme:dark){body{background:#191919;color:#efefef}}"
            ".grid{display:flex;flex-wrap:wrap;gap:18px} figure{margin:0} table{border-collapse:collapse;font-size:12px}"
            "td,th{padding:2px 8px;border-bottom:1px solid #8884}</style></head><body><h1>Value diagnostics "
            "(top-down, current_K4)</h1><p>Points: mean over 5 training seeds; bars: 95% Student-t intervals over "
            "seeds. Scatters: seed 0 only.</p><div class='grid'>" + blocks + "".join(
                f"<figure>{s}</figure>" for s in scatters) + "</div></body></html>")
