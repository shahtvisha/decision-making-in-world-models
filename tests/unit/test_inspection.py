import numpy as np
import pytest

from world_model.evaluation.figures import Chart, Series, chart_table, render_svg, t_interval
from world_model.evaluation.inspection import TRACKED, failure_markers, select_episodes
from world_model.evaluation.viewer import ROLLOUT_KEYS, scatter_indices, viewer_payload


def _episodes():
    return [{"env_seed": s, "success": float(s % 3 == 0), "mean_exploitation_gap": float(s) / 10} for s in range(12)]


def test_selection_is_deterministic_and_rule_based():
    a, b = select_episodes(_episodes(), 2, seed=0), select_episodes(_episodes(), 2, seed=0)
    assert a == b
    cats = a["categories"]
    assert cats["high_gap"]["env_seeds"] == [11, 10] and cats["low_gap"]["env_seeds"] == [0, 1]
    assert all(s % 3 == 0 for s in cats["random_success"]["env_seeds"])
    assert all(s % 3 != 0 for s in cats["random_failure"]["env_seeds"])
    assert cats["random_success"]["population"] == 4 and cats["random_failure"]["population"] == 8
    # every selected episode records all categories it came from
    for name, cat in cats.items():
        for s in cat["env_seeds"]:
            assert name in a["episodes"][s]


def test_selection_with_fewer_episodes_than_requested():
    episodes = [{"env_seed": 1, "success": 1.0, "mean_exploitation_gap": 0.0}]
    sel = select_episodes(episodes, 3, seed=0)
    assert sel["categories"]["random_failure"] == {"env_seeds": [], "population": 0}
    assert sel["categories"]["random_success"]["env_seeds"] == [1]


def _synthetic_trace(num_steps=4, horizon=2, rng=np.random.default_rng(0)):
    candidates = np.array([[a, b] for a in range(3) for b in range(3)])
    steps = []
    for t in range(num_steps):
        j_model, g_sim = rng.normal(size=9), rng.normal(size=9)
        tracked = {name: {k: rng.normal(size=horizon) for k in ROLLOUT_KEYS} for name in TRACKED}
        for name in TRACKED:
            tracked[name]["true_poses"] = np.array([0, 1])
            tracked[name]["nearest_pose"] = np.array([1, 0])
            tracked[name]["actions"] = np.array([0, 2])
            tracked[name]["valid"] = np.array([True, True])
        steps.append({
            "pose": np.array([1, 1, 0]), "pose_index": 0, "action": 0, "candidates": candidates,
            "metrics": {"top_agreement": float(t != 1), "top_agreement_perfect_dynamics": float(t == 1),
                        "action_gap": 0.01, "regret": 0.0, "exploitation_gap": 0.0},
            "j_model": j_model, "j_sim_latent": rng.normal(size=9), "g_sim": g_sim,
            "indices": {"selected": int(np.argmax(j_model)), "oracle_best": int(np.argmax(g_sim)), "sim_latent_best": 0},
            "tracked": tracked, "v_model": rng.normal(size=3), "v_sim_latent": rng.normal(size=3),
            "q_star": rng.normal(size=3), "v_star": 0.5,
        })
    steps[2]["tracked"]["selected"]["feature_mse"] = np.array([5.0, 5.0])
    for s in steps:
        s["tracked"]["selected"]["feature_mse"] = np.abs(s["tracked"]["selected"]["feature_mse"])
    frames = {0: np.zeros((4, 4, 3), np.uint8), 1: np.full((4, 4, 3), 7, np.uint8)}
    return {"env_seed": 3, "success": False, "length": num_steps, "return": -0.04, "truncated": True,
            "steps": steps, "frames": frames, "poses": np.array([[1, 1, 0], [2, 1, 0]]), "goal": (3, 3),
            "layout": {f"{x},{y}": "empty" for x in range(5) for y in range(5)}, "discount": 0.99, "horizon": horizon}


def test_failure_markers():
    trace = _synthetic_trace()
    markers = failure_markers(trace, error_threshold=4.0)
    assert markers["first_significant_prediction_error"] == 2
    assert markers["first_oracle_disagreement"] == 1
    assert markers["attribution"] == ["optimal", "dynamics", "optimal", "optimal"]
    assert markers["first_dynamics_caused_suboptimal"] == 1
    over = [s["j_model"][s["indices"]["selected"]] - s["g_sim"][s["indices"]["selected"]] for s in trace["steps"]]
    assert np.allclose(markers["oracle_overestimate"], over)
    expected = next((t for t, o in enumerate(over) if o > 0.01), None)
    assert markers["first_overestimated_selection"] == expected


def test_viewer_payload_matches_trace():
    trace = _synthetic_trace()
    meta = {"categories": ["random_any"], "markers": failure_markers(trace, 4.0), "checks": [], "all_checks_passed": True}
    manifest = {"observation_mode": "egocentric", "model": "m", "error_threshold": {"value": 4.0}}
    payload = viewer_payload(trace, meta, manifest)
    for s, p in zip(trace["steps"], payload["steps"]):
        assert p["action"] == s["action"] and p["indices"] == s["indices"]
        sel = s["indices"]["selected"]
        assert np.isclose(p["sequence_values"]["selected"]["j_model"], s["j_model"][sel], rtol=1e-5)
        assert np.isclose(p["sequence_values"]["selected"]["g_sim"], s["g_sim"][sel], rtol=1e-5)
        assert np.allclose(p["v_model"], s["v_model"], rtol=1e-5)  # first-action values kept separately
        assert set(s["indices"].values()) <= set(p["scatter"]["index"])
    assert payload["frames"][0]["shape"] == [4, 4, 3]


def test_scatter_subsample_keeps_highlighted():
    shown = scatter_indices(6561, [6560, 3], max_points=100)
    assert {6560, 3} <= set(shown.tolist()) and len(shown) <= 102
    assert np.array_equal(scatter_indices(50, [1]), np.arange(50))


def test_t_interval():
    lo, hi = t_interval(1.0, 0.1, 5)
    assert np.isclose(hi - 1.0, 2.7764451 * 0.1, atol=1e-6) and np.isclose(1.0 - lo, hi - 1.0)
    assert t_interval(1.0, None, 5) is None and t_interval(1.0, 0.1, 1) is None


def test_render_svg_and_table():
    chart = Chart("t", "H", "y", [Series("a", "var(--series-1)", [(1.0, {"mean": 0.5, "sem": 0.1, "n": 5}),
                                                                   (2.0, {"mean": None, "sem": None, "n": 0})])])
    svg = render_svg(chart)
    assert svg.startswith("<svg") and "nan" not in svg.lower()
    assert "n/a" in chart_table(chart)


@pytest.mark.parametrize("threshold,expected", [(100.0, None), (0.0, 0)])
def test_markers_threshold_edges(threshold, expected):
    assert failure_markers(_synthetic_trace(), threshold)["first_significant_prediction_error"] == expected
