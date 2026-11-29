"""Value diagnostics on a tiny trained pipeline: reproduction of the logs, and no privileged value inputs."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("minigrid")

from scripts.collect_data import main as collect  # noqa: E402
from scripts.evaluate_planning import main as evaluate_planning  # noqa: E402
from scripts.train_world_model import main as train  # noqa: E402
from world_model.envs.minigrid import make_minigrid_sim  # noqa: E402
from world_model.evaluation.inspection import TracingMPCAgent  # noqa: E402
from world_model.evaluation.planning_experiment import LayoutCache, evaluation_seeds, task_objective  # noqa: E402
from world_model.evaluation.rollout import run_episode  # noqa: E402
from world_model.evaluation.value_diagnostics import DiagnosticProbe, run_value_diagnostics  # noqa: E402
from world_model.planning.mpc import enumerate_action_sequences  # noqa: E402
from world_model.training.run import load_trained  # noqa: E402
from world_model.utils.config import load_config  # noqa: E402


@pytest.mark.slow
def test_value_diagnostics_reproduce_logs_and_use_only_latents(tmp_path):
    overrides = [
        f"data.root={tmp_path / 'data'}", "data.dataset_id=tiny", f"logging.output_root={tmp_path / 'out'}",
        "logging.run_name=tiny", "data.layout_seed_range=[0, 400]", "environment.observation_mode=topdown",
        "data.transitions={train: 600, val: 200, test: 200}", "data.max_episode_steps=40",
        "data.expert_random_prefix_max=4", "training.encoder.epochs=1", "training.dynamics.epochs=2",
        "training.heads.epochs=2", "training.encoder.max_fraction_unexplained=1.0e9",
        "encoder.channels=[8, 16, 16]", "encoder.latent_dim=16", "dynamics.hidden_dims=[32]", "heads.hidden_dims=[16]",
        "evaluation.planning_horizons=[1, 3]", "evaluation.num_eval_episodes=2", "evaluation.max_episode_steps=6",
        "evaluation.factorial=false",
    ]
    collect(overrides)
    train(overrides)
    evaluate_planning(overrides)
    config = load_config(None, overrides)
    torch.set_num_threads(1)
    report = run_value_diagnostics(config, [1, 3], tmp_path / "vd")
    assert all(h["checks"]["all_passed"] for h in report["horizons"].values())
    data = np.load(tmp_path / "vd" / "H3.npz")
    # The planner's own score is the first link of the chain, and the oracle's argmax is always optimal.
    assert np.all(data["sel_g_sim_optimal"] == 1.0)
    assert set(np.unique(data["attribution"])) <= {"optimal", "input_shift", "value_real_state", "termination_reward"}
    assert json.loads((tmp_path / "vd" / "collection.json").read_text())["num_labelled_train"] > 0

    # No privileged inputs: every value-head input row is an encoding of a rendered observation
    # or a latent predicted by the dynamics model.
    trained = load_trained(config)
    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], float(config["task"]["discount"]))
    candidates = enumerate_action_sequences(config["environment"]["action_ids"], 3, 10_000)
    agent = TracingMPCAgent(trained["world_model"], task_objective(config, trained["termination"], trained["value"]),
                            candidates)
    inputs, predictions = [], []
    hook = trained["value"].register_forward_pre_hook(lambda _m, args: inputs.append(args[0].detach().clone()))
    original = agent._predictor

    def recording_predictor():
        predict = original()

        def wrapped(z, c):
            out = predict(z, c)
            predictions.append(out.detach().reshape(-1, out.shape[-1]).clone())
            return out
        agent.planning_predict = wrapped
        return wrapped
    agent._predictor = recording_predictor
    labelled = torch.zeros(1, trained["encoder"].feature_shape[0])
    probe = DiagnosticProbe(config, cache, labelled, trained["value"], candidates)
    seed = evaluation_seeds(config, sim)[0]
    probe.env_seed = seed
    run_episode(sim, agent, seed, 6, step_metrics=probe)
    hook.remove()
    allowed = torch.cat([cache.latents, *predictions])
    for batch in inputs:
        assert batch.shape[-1] == trained["encoder"].feature_shape[0]
        # Exact Euclidean mode: the matrix-multiplication shortcut leaves ~1e-3 rounding between identical rows.
        distance = torch.cdist(batch.reshape(-1, batch.shape[-1]).double(), allowed.double(),
                               compute_mode="donot_use_mm_for_euclid_dist").min(dim=1).values
        assert float(distance.max()) <= 1e-4
