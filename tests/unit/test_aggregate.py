"""Seed-level aggregation: attribution and paired-difference arithmetic on a synthetic results tree."""

import json

import pytest

from scripts.aggregate_core_suite import CELLS, CONDITIONS, collect, summarize


def _stats(success, regret, gap=0.0):
    return {"1": {"success": {"mean": success}, "mean_regret": {"mean": regret},
                  "mean_exploitation_gap": {"mean": gap}, "mean_top_agreement": {"mean": 0.5}}}


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_attribution_and_history_difference(tmp_path):
    # Cell success values per seed: LL, LE, PL, PE.
    cell_values = {0: (0.1, 0.3, 0.5, 0.9), 1: (0.2, 0.4, 0.6, 1.0)}
    for seed, (ll, le, pl, pe) in cell_values.items():
        run = tmp_path / f"egocentric_seed{seed}"
        _write(run / "base_summary.json", {"encoder": {"val_fvu": 0.01}, "value": {"val_loss": 0.0004,
               "converged": True}, "termination": {"converged": True}})
        _write(run / "probes.json", {"value": {"test_r2": 0.5}})
        _write(run / "diagnostics" / "summary.json", {"cells": {CELLS[2]: _stats(pl, 0.0), CELLS[3]: _stats(pe, 0.0)}})
        for condition in CONDITIONS:
            model = run / "models" / condition
            gap = 0.3 if condition.startswith("history") else 0.5
            _write(model / "train_summary.json", {"dynamics": {"converged": True}})
            _write(model / "prediction.json", {"horizons": [1, 2], "all": {"model_mse": [0.1, 0.4], "copy_mse": [1.0, 1.0]}})
            _write(model / "planning" / "summary.json", {"cells": {CELLS[0]: _stats(ll, 0.01, gap),
                                                                   CELLS[1]: _stats(le, 0.01)}})
    results = summarize(collect(tmp_path))["egocentric"]
    attribution = results["attribution"]["current_K1"]["1"]["success"]
    # value effect = ((LE-LL) + (PE-PL)) / 2 = (0.2 + 0.4) / 2 = 0.3 for both seeds
    assert attribution["value_effect"]["mean"] == pytest.approx(0.3)
    assert attribution["dynamics_effect"]["mean"] == pytest.approx(0.5)  # ((0.4) + (0.6)) / 2
    assert attribution["interaction"]["mean"] == pytest.approx(0.2)  # (0.4) - (0.2)
    assert attribution["value_effect"]["n"] == 2
    diff = results["history_minus_current"]["K1"]["1"]["mean_exploitation_gap"]
    assert diff["mean"] == pytest.approx(-0.2) and diff["n"] == 2
    assert results["base"]["value_val_rmse"]["mean"] == pytest.approx(0.02)
