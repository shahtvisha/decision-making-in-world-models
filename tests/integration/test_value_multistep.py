"""Multi-step predicted-latent value examples and depth diagnostics (docs/value_multistep_spec.md)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, TaskReward
from world_model.evaluation.rollout_attribution import heldout_sample
from world_model.evaluation.value_multistep import (
    MAX_DEPTH, Accumulator, build_multistep_examples, check_examples, sibling_pairs)
from world_model.evaluation.value_predicted import build_examples
from world_model.evaluation.value_rootcause import all_eligible
from world_model.models.dynamics import MLPDynamics, rollout

GAMMA, DIM = 0.99, 6


@pytest.fixture(scope="module")
def setup():
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "topdown", 8, TaskReward(1.0, 0.01), randomize_start=True)
    sim.reset(5)
    graph = PoseGraph(sim, GAMMA)
    latents = torch.randn(len(graph.poses), DIM, generator=torch.Generator().manual_seed(0))
    eligible = np.isfinite(graph.steps_to_goal) & ~graph.is_terminal_pose
    tables = {"L": SimpleNamespace(graph=graph, inputs={"AE": latents}, eligible=eligible)}
    torch.manual_seed(0)
    dyn = MLPDynamics(DIM, 3, [16], predict_residual=True).eval()
    parents = [("L", int(p)) for p in np.flatnonzero(eligible)]
    base = build_examples(parents, tables, dyn)
    ex = build_multistep_examples(parents, tables, dyn, base, np.random.default_rng(0))
    return tables, dyn, parents, base, ex


def test_depth1_subset_matches_B_and_A_bit_for_bit(setup):
    _, _, _, base, ex = setup
    d1 = np.flatnonzero(ex.depth == 1)
    assert 0 < len(d1) < len(ex.depth)                         # a subset, not the whole dataset
    b = torch.as_tensor(ex.base_index[d1])
    assert torch.equal(ex.z_pred[d1], base.z_pred[b])         # B's input
    assert torch.equal(ex.z_true[d1], base.z_true[b])         # A's input
    assert np.array_equal(ex.target[d1], base.target[b.numpy()])


def test_D_and_Dtrue_differ_only_in_input(setup):
    tables, _, parents, base, ex = setup
    g, lat = tables["L"].graph, tables["L"].inputs["AE"]
    assert np.array_equal(ex.parent, base.parent[ex.base_index]) and np.array_equal(ex.actions[:, 0], base.action[ex.base_index])
    assert np.all(np.diff(ex.base_index) > 0)                 # B's order
    assert torch.equal(ex.z_true, lat[torch.as_tensor(ex.end_pose)])
    assert np.array_equal(ex.target, g.value[ex.end_pose])
    assert ex.z_true.shape == ex.z_pred.shape == (len(ex.target), DIM)   # heads see only latents
    assert not torch.equal(ex.z_true, ex.z_pred)


def test_targets_and_rollouts_match_posegraph_and_planner(setup):
    tables, dyn, parents, base, ex = setup
    checks = check_examples(ex, base, parents, tables, dyn, rollout, sample=500)
    assert checks["target_vs_posegraph_max_abs_diff"] == 0.0 and checks["pred_vs_planner_rollout_max_abs_diff"] < 1e-5
    g = tables["L"].graph
    for i in range(0, len(ex.target), 37):                    # no continuation enters the goal
        _, _, valid, alive = g.rollout(parents[ex.parent[i]][1], ex.actions[i:i + 1, :ex.depth[i]])
        assert alive[0] and valid.all()
    assert set(np.unique(ex.depth)) == set(range(1, MAX_DEPTH + 1))
    assert np.all(ex.actions[np.arange(MAX_DEPTH)[None] >= ex.depth[:, None]] == -1)


def test_check_examples_detects_corruption(setup):
    tables, dyn, parents, base, ex = setup
    bad = SimpleNamespace(**{**ex.__dict__, "target": ex.target.copy()})
    i = int(np.flatnonzero(ex.depth > 1)[0])
    bad.target[i] += 0.1
    with pytest.raises(AssertionError):
        check_examples(bad, base, parents, tables, dyn, rollout, sample=10)
    bad = SimpleNamespace(**{**ex.__dict__, "z_pred": ex.z_pred.clone()})
    bad.z_pred[int(np.flatnonzero(ex.depth == 1)[0])] += 1e-3
    with pytest.raises(AssertionError):
        check_examples(bad, base, parents, tables, dyn, rollout, sample=10)


def test_examples_are_deterministic_given_seed(setup):
    tables, dyn, parents, base, ex = setup
    again = build_multistep_examples(parents, tables, dyn, base, np.random.default_rng(0))
    assert np.array_equal(again.actions, ex.actions) and torch.equal(again.z_pred, ex.z_pred)


def test_accumulator_matches_numpy_and_counts_degenerate_states():
    rng = np.random.default_rng(0)
    acc, xs, ys = Accumulator(), [], []
    for _ in range(5):
        x = rng.normal(size=7)
        y = 0.5 * x + rng.normal(scale=0.1, size=7)
        acc.add(y, x)
        xs.append(x), ys.append(y)
    acc.add(np.array([0.3, 0.4]), np.array([0.2, 0.2]))     # zero V* variance: excluded from the spread, counted
    acc.add(np.array([]), np.array([]))                      # no alive sequence
    xs.append(np.array([0.2, 0.2])), ys.append(np.array([0.3, 0.4]))
    x, y = np.concatenate(xs), np.concatenate(ys)
    r = acc.result()
    assert r["n"] == len(x) and r["rmse"] == pytest.approx(np.sqrt(np.mean((y - x) ** 2)))
    assert r["bias"] == pytest.approx(np.mean(y - x)) and r["calibration_slope"] == pytest.approx(np.polyfit(x, y, 1)[0])
    assert r["zero_variance_states"] == 1 and r["no_alive_states"] == 1 and r["spread_states"] == 5


def test_sibling_pairs_classes():
    v = np.array([0.5, 0.6, 0.6, 0.1, 0.2, 0.3])
    steps = np.array([3, 2, 2, 7, 6, 5])
    alive = np.array([True, True, True, True, False, True])
    cell = np.array([[1, 1], [1, 1], [1, 2], [3, 3], [3, 3], [3, 4]])
    blocked = np.array([False, False, True, False, False, False])
    p = sibling_pairs(v, steps, alive, cell, blocked)
    pairs = list(zip(p["i"].tolist(), p["j"].tolist()))
    assert sorted(pairs) == [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
    k = {pr: n for n, pr in enumerate(pairs)}
    assert p["ties"][k[(1, 2)]] and not p["valid"][k[(1, 2)]]           # equal V*
    assert not p["valid"][k[(3, 4)]]                                     # a dead sibling
    assert p["orientation_only"][k[(0, 1)]] and p["blocked"][k[(0, 2)]] and p["position"][k[(3, 5)]]
    assert p["d1"][k[(0, 1)]] and not p["d1"][k[(3, 5)]]


def test_heldout_sample_is_the_attribution_sample(setup):
    tables = setup[0]
    pool = all_eligible(tables, {"L"})
    rng = np.random.default_rng(3)
    old = [pool[i] for i in sorted(rng.choice(len(pool), size=10, replace=False))]   # the former inline code
    assert heldout_sample(tables, ["L"], 10, 3) == old
