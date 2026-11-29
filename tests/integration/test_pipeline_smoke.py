"""Tiny end-to-end run: collect -> train -> prediction eval -> planning eval.

Checks wiring and invariants only. The models are far too small to mean
anything scientifically.
"""

import json

import pytest

pytest.importorskip("minigrid")

from scripts.collect_data import main as collect  # noqa: E402
from scripts.evaluate_planning import main as evaluate_planning  # noqa: E402
from scripts.evaluate_prediction import main as evaluate_prediction  # noqa: E402
from scripts.train_world_model import main as train  # noqa: E402


@pytest.mark.slow
def test_pipeline_end_to_end(tmp_path):
    overrides = [
        f"data.root={tmp_path / 'data'}", "data.dataset_id=tiny", f"logging.output_root={tmp_path / 'out'}",
        "logging.run_name=tiny", "data.layout_seed_range=[0, 400]",
        "data.transitions={train: 600, val: 200, test: 200}", "data.max_episode_steps=24",
        "training.encoder.epochs=1", "training.dynamics.epochs=2", "training.heads.epochs=2",
        "training.encoder.max_fraction_unexplained=1.0e9",  # wiring test: a 1-epoch AE is expected to be poor
        "encoder.channels=[8, 16, 16]", "encoder.latent_dim=16", "dynamics.hidden_dims=[32]", "heads.hidden_dims=[16]",
        "evaluation.planning_horizons=[1, 3]", "evaluation.prediction_horizons=[1, 2, 4]",
        "evaluation.num_eval_episodes=2", "evaluation.max_episode_steps=6",
    ]
    collect(overrides)
    train(overrides)
    evaluate_prediction(overrides)
    evaluate_planning(overrides)

    prediction = json.loads((tmp_path / "out" / "tiny" / "prediction.json").read_text())
    assert len(prediction["all"]["model_mse"]) == 3 and prediction["all"]["copy_mse"][0] > 0
    summary = json.loads((tmp_path / "out" / "tiny" / "planning" / "summary.json").read_text())
    assert set(summary["horizons"]) == {"1", "3"}
    for horizon in ("1", "3"):
        stats = summary["horizons"][horizon]
        assert stats["num_episodes"] == 2
        assert stats["mean_regret"]["mean"] >= 0.0  # regret against the exact oracle is non-negative
    control = json.loads((tmp_path / "out" / "tiny" / "planning" / "perfect_dynamics_control.json").read_text())
    assert control["seeds"] == summary["seeds"]  # paired with the main evaluation
    with pytest.raises(ValueError, match="differs from the trained run"):
        evaluate_planning(overrides + ["task.step_cost=0.05"])
