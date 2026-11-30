"""Predicted-successor value examples (docs/value_predicted_spec.md): construction, targets, terminals, reproducibility."""

import numpy as np
import pytest
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, TaskReward
from world_model.evaluation.value_predicted import (
    build_examples, decision_metrics, head_metrics, head_values, mixed_inputs, predicted_successors, set_counts,
    successor_table)
from world_model.evaluation.value_rootcause import all_eligible, layout_tables
from world_model.models.dynamics import MLPDynamics, rollout_with_context

GAMMA = 0.99


class FakeCache:
    def get(self, sim):
        graph = PoseGraph(sim, GAMMA)
        gen = torch.Generator().manual_seed(len(graph.poses))
        return graph, torch.randn(len(graph.poses), 8, generator=gen)


@pytest.fixture(scope="module")
def setup():
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "topdown", 8, TaskReward(1.0, 0.01), randomize_start=True)
    tables, key_of = layout_tables(sim, FakeCache(), range(3, 12), d_scale=20.0)
    torch.manual_seed(0)
    dynamics = MLPDynamics(8, 3, [16], predict_residual=True).eval()
    parents = all_eligible(tables, set(list(tables)[:2]))
    return sim, tables, dynamics, parents


def test_one_step_prediction_is_the_planners_first_rollout_step(setup):
    _, tables, dynamics, parents = setup
    key, p = parents[0]
    z = tables[key].inputs["AE"][[p]]
    pred = predicted_successors(dynamics, z)[0]
    with torch.no_grad():
        for a in range(3):
            planner = rollout_with_context(dynamics, z.view(1, 1, -1), torch.zeros(1, 0, dtype=torch.int64),
                                           torch.tensor([[a]]))[0, 0]
            assert torch.equal(pred[a], planner)


def test_targets_rewards_blocked_and_terminal_handling(setup):
    _, tables, dynamics, parents = setup
    ex = build_examples(parents, tables, dynamics)
    terminal_pairs = sum(int(tables[k].graph.terminal[p].sum()) for k, p in parents)
    assert ex.counts["terminal_excluded"] == terminal_pairs
    assert ex.counts["examples"] == 3 * len(parents) - terminal_pairs
    for n in range(len(ex.target)):
        key, p = parents[ex.parent[n]]
        g, a = tables[key].graph, ex.action[n]
        s_next = g.next_pose[p, a]
        assert not g.terminal[p, a]                                   # terminal transitions excluded
        assert ex.successor[n] == (key, s_next)
        assert ex.target[n] == g.value[s_next]                        # V*(s'), not Q
        assert ex.reward[n] == g.reward[p, a] == -0.01                # kept separately
        assert ex.blocked[n] == (s_next == p) and (not ex.blocked[n] or a == 2)   # only forward can block
        assert torch.equal(ex.z_true[n], tables[key].inputs["AE"][s_next])
    assert ex.counts["blocked_forward"] > 0 and ex.counts["duplicate_examples"] > 0
    assert ex.counts["unique_successors"] == len(set(ex.successor))


def test_reproducible_and_mixed_condition_is_a_fixed_half_split(setup):
    _, tables, dynamics, parents = setup
    a, b = build_examples(parents, tables, dynamics), build_examples(parents, tables, dynamics)
    assert torch.equal(a.z_pred, b.z_pred) and torch.equal(a.z_true, b.z_true) and np.array_equal(a.target, b.target)
    z1, m1 = mixed_inputs(a, seed=0)
    z2, m2 = mixed_inputs(a, seed=0)
    assert torch.equal(z1, z2) and np.array_equal(m1, m2) and 0.4 < m1.mean() < 0.6
    assert torch.equal(z1[m1], a.z_pred[m1]) and torch.equal(z1[~m1], a.z_true[~m1])


def test_metrics_exact_value_is_optimal_and_terminal_values_are_ignored(setup):
    _, tables, dynamics, parents = setup
    table = successor_table(parents, tables, dynamics)
    v_star = table["succ_vstar"]
    m = decision_metrics(v_star, table, GAMMA)
    assert m["greedy_optimal"] == 1.0 and m["greedy_regret"] == pytest.approx(0.0, abs=1e-12)
    corrupt = np.where(table["succ_terminal"], 50.0, v_star)   # garbage on goal successors must not matter
    assert decision_metrics(corrupt, table, GAMMA)["greedy_optimal"] == 1.0
    counts = set_counts(parents, table)
    assert counts["states"] == len(parents) and counts["terminal_successors"] > 0


def test_head_values_shapes_and_sensitivity(setup):
    _, tables, dynamics, parents = setup
    table = successor_table(parents[:20], tables, dynamics)
    head = torch.nn.Linear(8, 1)
    values = head_values(lambda z: head(z).squeeze(-1), table)
    assert values["true"].shape == values["pred"].shape == (20, 3)
    m = head_metrics(values, table, GAMMA)
    assert set(m) == {"true", "pred", "sensitivity"} and m["sensitivity"] > 0


def test_training_is_reproducible_and_conditions_share_initialization(setup, tmp_path):
    """Same seed -> identical heads; A and B start from the same weights and see the same batch order."""
    from scripts.train_start_labels import ValueExamples
    from world_model.evaluation.value_rootcause import train_head
    from world_model.models.heads import ValueHead
    from world_model.utils.logging import MetricsWriter
    from world_model.utils.reproducibility import seed_everything
    _, tables, dynamics, parents = setup
    ex = build_examples(parents[:60], tables, dynamics)
    target = torch.as_tensor(ex.target, dtype=torch.float32)
    settings = {"batch_size": 32, "epochs": 2, "learning_rate": 1e-3, "patience": None}

    def run(z, tag):
        seed_everything(3)
        head = ValueHead(8, [16, 16])
        init = {k: v.clone() for k, v in head.state_dict().items()}
        train_head(head, ValueExamples(z, target), ValueExamples(z, target), settings, 3,
                   MetricsWriter(tmp_path / f"{tag}.jsonl"), tag)
        return init, head.state_dict()

    init_a, a1 = run(ex.z_true, "a1")
    _, a2 = run(ex.z_true, "a2")
    init_b, _ = run(ex.z_pred, "b")
    assert all(torch.equal(a1[k], a2[k]) for k in a1)              # bit-identical retraining
    assert all(torch.equal(init_a[k], init_b[k]) for k in init_a)  # A and B share the initialization
