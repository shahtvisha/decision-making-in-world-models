"""Aggregate value diagnostics across seeds: results.json, per-seed tables (tables.md), figures (figures/index.html).

Usage (from the repository root, after scripts.run_value_diagnostics for every seed):
    python -m scripts.report_value_diagnostics [--root outputs/value_diagnostics]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from world_model.evaluation.figures import render_svg
from world_model.evaluation.value_diagnostics import CHAIN, SCORES
from world_model.evaluation.value_diagnostics_analysis import (
    STEP_BINS, aggregate, build_charts, figures_html, scatter_svg, seed_table, summarize_seed)


def tables(seeds: dict[int, dict], horizons: list[str]) -> str:
    out = ["# Value diagnostics: per-seed tables (generated)", "",
           "Columns are training seeds; the last column is mean [95% Student-t CI] over seeds.", ""]

    def section(title, rows):
        out.extend([f"## {title}", "", seed_table(seeds, rows), ""])

    rows = [("A expert validation: MAE", ("A", "mae")), ("A: RMSE^2 (MSE)", ("A", "mse")), ("A: bias", ("A", "bias"))]
    for h in horizons:
        rows += [(f"B visited H={h}: MAE (per visit)", ("horizons", h, "B_visit", "mae")),
                 (f"B visited H={h}: MAE (per unique state)", ("horizons", h, "B_unique", "mae")),
                 (f"B visited H={h}: bias", ("horizons", h, "B_visit", "bias")),
                 (f"C predicted k=H={h}: MAE", ("horizons", h, "C_H", "mae")),
                 (f"C predicted k=H={h}: bias", ("horizons", h, "C_H", "bias"))]
    section("1. Value accuracy (V̂ − V*, terminal states excluded)", rows)
    rows = []
    for h in horizons:
        rows += [(f"H={h}: |input shift| (all candidates)", ("horizons", h, "C_H_decomposition_all", "shift_abs")),
                 (f"H={h}: |real-state error|", ("horizons", h, "C_H_decomposition_all", "realerr_abs")),
                 (f"H={h}: input shift (signed)", ("horizons", h, "C_H_decomposition_all", "shift_mean")),
                 (f"H={h}: real-state error (signed)", ("horizons", h, "C_H_decomposition_all", "realerr_mean")),
                 (f"H={h}: Spearman(|shift|, latent MSE) (subset)",
                  ("horizons", h, "C_H_decomposition_subset", "spearman_abs_shift_vs_latent_mse"))]
    section("1b. Decomposition at k = H: V̂(ẑ_H) − V*(s_H) = shift + real-state error", rows)
    rows = [(f"A |Δd|={b}{'+' if b == STEP_BINS[-1] else ''}", ("A_state_ranking", "accuracy", b)) for b in STEP_BINS]
    for h in horizons:
        for kind, key in (("per visit", "B_state_ranking"), ("unique", "B_state_ranking_unique")):
            rows += [(f"B H={h} ({kind}) |Δd|={b}{'+' if b == STEP_BINS[-1] else ''}",
                      ("horizons", h, key, "accuracy", b)) for b in STEP_BINS]
    section("2a. State-value ranking of successor states (pairwise accuracy; ties excluded)", rows)
    rows = []
    for h in horizons:
        rows += [(f"H={h} {n}: overall", ("horizons", h, "sequence_ranking", n, "overall")) for n in SCORES[:-1]]
        rows += [(f"H={h} model: |ΔG|<0.02", ("horizons", h, "sequence_ranking", "model", "accuracy_by_gap_bin", 0)),
                 (f"H={h} realV: |ΔG|<0.02", ("horizons", h, "sequence_ranking", "realV", "accuracy_by_gap_bin", 0))]
    section("2b. Candidate-sequence ranking vs. G_sim (pairwise accuracy; reversal = 1 − accuracy)", rows)
    rows = []
    for h in horizons:
        rows += [(f"H={h} {n}: first action Q*-optimal", ("horizons", h, "selection", n, "first_action_optimal"))
                 for n in SCORES[:-1]]
        rows += [(f"H={h} {n}: sequence top-1", ("horizons", h, "selection", n, "sequence_top1")) for n in SCORES[:-1]]
        rows += [(f"H={h} {n}: same candidate as model", ("horizons", h, "selection", n, "same_candidate_as_model"))
                 for n in ("vstar_actual", "vstar_belief")]
    section("2c/4. Top-1 and selection counterfactuals (termination held fixed)", rows)
    rows = []
    for h in horizons:
        rows += [(f"H={h}: share {label}", ("horizons", h, "attribution", label)) for _, label in CHAIN]
        rows += [(f"H={h}: suboptimal steps", ("horizons", h, "attribution", "suboptimal_steps"))]
    section("4a. Attribution of suboptimal executed actions (sequential chain)", rows)
    rows = []
    for h in horizons:
        rows += [(f"H={h}: J input-shift term |·|", ("horizons", h, "J_terms", "J_shift_abs")),
                 (f"H={h}: J value term |·|", ("horizons", h, "J_terms", "J_value_abs")),
                 (f"H={h}: J termination/reward term |·|", ("horizons", h, "J_terms", "J_term_abs")),
                 (f"H={h}: survival Brier", ("horizons", h, "termination", "alive_brier")),
                 (f"H={h}: mean predicted alive", ("horizons", h, "termination", "alive_hat_mean")),
                 (f"H={h}: mean true alive", ("horizons", h, "termination", "alive_true_mean")),
                 (f"H={h}: |R̂ − true reward|", ("horizons", h, "termination", "reward_abs_err"))]
    section("4b. Score decomposition J_model − G_sim and termination error", rows)
    rows = [("A outside support (5% by construction)", ("A_coverage", "outside_support"))]
    for h in horizons:
        rows += [(f"B H={h}: outside support, per visit", ("horizons", h, "B_coverage", "outside_support_visit")),
                 (f"B H={h}: outside support, per unique", ("horizons", h, "B_coverage", "outside_support_unique")),
                 (f"C H={h}: ẑ_H outside support", ("horizons", h, "C_outside_support_H")),
                 (f"B H={h}: unique states", ("horizons", h, "B_coverage", "unique_states")),
                 (f"B H={h}: share of visits to states seen ≥5 times",
                  ("horizons", h, "B_coverage", "fraction_visits_to_states_seen_5plus")),
                 (f"B H={h}: MAE inside support", ("horizons", h, "B_error_by_support", "inside", "mae")),
                 (f"B H={h}: MAE outside support", ("horizons", h, "B_error_by_support", "outside", "mae"))]
    section("3. Coverage", rows)
    rows = []
    for h in horizons:
        for g in ("failed", "successful"):
            rows += [(f"H={h} {g}: episodes", ("horizons", h, "episodes", "summary", g, "n")),
                     (f"H={h} {g}: outside support", ("horizons", h, "episodes", "summary", g, "outside_support")),
                     (f"H={h} {g}: error slope along selected", ("horizons", h, "episodes", "summary", g,
                                                                 "error_slope_selected")),
                     (f"H={h} {g}: same candidate as V*actual", ("horizons", h, "episodes", "summary", g,
                                                                 "same_as_vstar_actual"))]
            rows += [(f"H={h} {g}: share {label}", ("horizons", h, "episodes", "summary", g, f"share_{label}"))
                     for _, label in CHAIN]
    section("5. Failed vs. successful episodes", rows)
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/value_diagnostics"))
    args = parser.parse_args(argv)
    seeds = {int(p.name.rsplit("seed", 1)[1]): summarize_seed(p)
             for p in sorted(args.root.glob("topdown_seed*")) if (p / "collection.json").exists()}
    agg = aggregate(seeds)
    horizons = sorted(next(iter(seeds.values()))["horizons"], key=int)
    (args.root / "results.json").write_text(json.dumps({"per_seed": seeds, "aggregate": agg}, indent=1,
                                                       default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (args.root / "tables.md").write_text(tables(seeds, horizons))
    charts = build_charts(agg)
    out = args.root / "figures"
    out.mkdir(exist_ok=True)
    svgs = {}
    for stem, chart in charts:
        svgs[stem] = render_svg(chart)
        (out / f"{stem}.svg").write_text(svgs[stem])
    s0 = args.root / "topdown_seed0"
    expert = np.load(s0 / "expert_validation.npz")
    data = np.load(s0 / f"H{horizons[-1]}.npz")
    m = data["cand_mask"][:, -1]
    scatter = scatter_svg(f"Seed 0: V̂ vs V* (A, B and C at H={horizons[-1]})", [
        ("A expert val", "var(--series-1)", expert["v_star"], expert["v_hat"]),
        ("B visited", "var(--series-2)", data["v_star"], data["v_hat"]),
        ("C predicted k=H", "var(--series-3)", data["cand_vstar"][m, -1], data["cand_vpred"][m, -1])])
    (out / "scatter_seed0.svg").write_text(scatter)
    (out / "index.html").write_text(figures_html(charts, svgs, [scatter]))
    print(args.root / "tables.md")


if __name__ == "__main__":
    main()
