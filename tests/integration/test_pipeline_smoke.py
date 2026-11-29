"""Tiny end-to-end run: collect -> train -> prediction eval -> planning eval.

Checks wiring and invariants only. The models are far too small to mean
anything scientifically.
"""

import json

import pytest

pytest.importorskip("minigrid")

from scripts.collect_data import main as collect  # noqa: E402
from scripts.evaluate_diagnostics import main as evaluate_diagnostics  # noqa: E402
from scripts.evaluate_planning import main as evaluate_planning  # noqa: E402
from scripts.evaluate_prediction import main as evaluate_prediction  # noqa: E402
from scripts.train_world_model import main as train  # noqa: E402


@pytest.mark.slow
def test_pipeline_end_to_end(tmp_path):
    overrides = [
        f"data.root={tmp_path / 'data'}", "data.dataset_id=tiny", f"logging.output_root={tmp_path / 'out'}",
        "logging.run_name=tiny", "data.layout_seed_range=[0, 400]",
        "data.transitions={train: 600, val: 200, test: 200}", "data.max_episode_steps=40",
        "data.expert_random_prefix_max=4",
        "training.encoder.epochs=1", "training.dynamics.epochs=2", "training.heads.epochs=2",
        "training.encoder.max_fraction_unexplained=1.0e9",  # wiring test: a 1-epoch AE is expected to be poor
        "encoder.channels=[8, 16, 16]", "encoder.latent_dim=16", "dynamics.hidden_dims=[32]", "heads.hidden_dims=[16]",
        "evaluation.planning_horizons=[1, 3]", "evaluation.prediction_horizons=[1, 2, 4]",
        "evaluation.num_eval_episodes=2", "evaluation.max_episode_steps=6",
    ]
    collect(overrides)
    train(overrides)
    train(overrides + ["logging.model_name=history_k4", "dynamics.history_length=4"])  # reuses the base
    for model in ("default", "history_k4"):
        evaluate_prediction(overrides + [f"logging.model_name={model}"] + (
            ["dynamics.history_length=4"] if model == "history_k4" else []))
    evaluate_planning(overrides)
    evaluate_diagnostics(overrides)

    run = tmp_path / "out" / "tiny"
    prediction = json.loads((run / "models" / "default" / "prediction.json").read_text())
    history = json.loads((run / "models" / "history_k4" / "prediction.json").read_text())
    assert len(prediction["all"]["model_mse"]) == 3 and prediction["all"]["copy_mse"][0] > 0
    assert history["all"]["num_windows"] == prediction["all"]["num_windows"]  # identical evaluation windows
    assert history["all"]["copy_mse"] == prediction["all"]["copy_mse"]
    summary = json.loads((run / "models" / "default" / "planning" / "summary.json").read_text())
    diagnostics = json.loads((run / "diagnostics" / "summary.json").read_text())
    assert summary["seeds"] == diagnostics["seeds"]  # paired episodes across cells
    assert set(summary["cells"]) == {"learned_dynamics/learned_value", "learned_dynamics/exact_value"}
    assert set(diagnostics["cells"]) == {"perfect_dynamics/learned_value", "perfect_dynamics/exact_value",
                                         "reference/observation_constrained"}
    for cells in (summary["cells"], diagnostics["cells"]):
        for horizons in cells.values():
            for stats in horizons.values():
                assert stats["mean_regret"]["mean"] >= 0.0  # regret against the exact oracle is non-negative
    probes = json.loads((run / "probes.json").read_text())
    assert {"direction", "wall_ahead", "goal_forward", "goal_right", "value"} <= set(probes)
    with pytest.raises(ValueError, match="differs from the trained run"):
        evaluate_planning(overrides + ["task.step_cost=0.05"])
