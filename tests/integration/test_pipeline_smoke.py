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
from scripts.inspect_episodes import main as inspect_episodes  # noqa: E402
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

    # Inspection: the re-run must reproduce the logs, for a current-frame and a history model
    # (the history model checks that the traced predictor uses the planning-time context).
    history = ["logging.model_name=history_k4", "dynamics.history_length=4"]
    evaluate_planning(overrides + history)
    for extra in ([], history):
        inspect_episodes(["--horizon", "3", "--per-category", "1"] + overrides + extra)
        model = run / "models" / ("history_k4" if extra else "default")
        manifest = json.loads((model / "inspection" / "H3" / "manifest.json").read_text())
        assert manifest["episodes"] and all(e["all_checks_passed"] for e in manifest["episodes"].values())
        assert (model / "inspection" / "H3" / "index.html").exists()

    # Tampering with a logged value must be detected.
    steps = model / "planning" / "learned_dynamics_learned_value" / "H3_steps.jsonl"
    rows = [json.loads(line) for line in steps.read_text().splitlines()]
    rows[0]["exploitation_gap"] += 0.5
    steps.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(AssertionError, match="failed validation"):
        inspect_episodes(["--horizon", "3", "--env-seeds", str(rows[0]["env_seed"])] + overrides + history)
    manifest = json.loads((model / "inspection" / "H3" / "manifest.json").read_text())
    failed = {c["name"] for c in manifest["episodes"][str(rows[0]["env_seed"])]["checks"] if not c["passed"]}
    assert failed == {"logged_step_metrics", "exploitation_gap_recomputed"}
