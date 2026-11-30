"""Value root-cause diagnostic: symbolic state, label sets, and the greedy one-step metric (real MiniGrid layouts)."""

import numpy as np
import pytest
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, TaskReward
from world_model.evaluation.value_rootcause import (
    LabelledInputs, all_eligible, label_set, layout_tables, metrics, state_arrays, symbolic_state)

GAMMA = 0.99


class FakeCache:
    """LayoutCache stand-in: a fixed random 'encoder' latent per pose (keeps the test independent of training)."""

    def get(self, sim):
        graph = PoseGraph(sim, GAMMA)
        gen = torch.Generator().manual_seed(len(graph.poses))
        return graph, torch.randn(len(graph.poses), 8, generator=gen)


@pytest.fixture(scope="module")
def setup():
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "topdown", 8, TaskReward(1.0, 0.01), randomize_start=True)
    tables, key_of = layout_tables(sim, FakeCache(), range(3, 40), d_scale=20.0)
    # three env seeds with distinct layouts (layouts repeat across seeds in S9N2)
    seeds, seen = [], set()
    for s in sorted(key_of):
        if key_of[s] not in seen:
            seeds.append(s)
            seen.add(key_of[s])
    a, b, c = seeds[:3]
    keep = {key_of[a], key_of[b], key_of[c]}
    tables = {k: t for k, t in tables.items() if k in keep}
    key_of = {3: key_of[a], 5: key_of[b], 7: key_of[c]}  # renamed so the tests can refer to them
    return sim, tables, key_of, (a, b, c)


def test_symbolic_state_is_one_hot_and_distinguishes_every_pose(setup):
    sim, tables, key_of, (seed3, _, _) = setup
    sim.reset(seed3)
    graph = PoseGraph(sim, GAMMA)
    sym = symbolic_state(sim, graph)
    n = 81
    assert sym.shape == (len(graph.poses), 3 * n + 4)
    assert np.all(sym[:, 2 * n:3 * n].sum(1) == 1) and np.all(sym[:, 3 * n:].sum(1) == 1)
    assert sym[0, n:2 * n].sum() == 1  # exactly one goal cell
    assert len({row.tobytes() for row in sym}) == len(graph.poses)  # the state is fully determined


def test_label_sets_share_layouts_and_counts(setup):
    _, tables, key_of, _ = setup
    key = key_of[3]
    eligible = np.flatnonzero(tables[key].eligible)
    expert = [(3, int(p)) for p in eligible[:5]] + [(5, int(np.flatnonzero(tables[key_of[5]].eligible)[0]))]
    exp = label_set("EXP", expert, tables, key_of, np.random.default_rng(0))
    uni = label_set("UNI", expert, tables, key_of, np.random.default_rng(0))
    dense = label_set("DENSE", expert, tables, key_of, np.random.default_rng(0))
    count = lambda items, k: sum(1 for kk, _ in items if kk == k)  # noqa: E731
    for k in {key_of[3], key_of[5]}:
        assert count(uni, k) == count(exp, k)                     # same quantity per layout
        assert count(dense, k) == int(tables[k].eligible.sum())   # every eligible pose
    assert key_of[7] not in {k for k, _ in uni + dense}           # only EXP layouts are used
    assert all(tables[k].eligible[p] for k, p in uni + dense)
    assert label_set("UNI", expert, tables, key_of, np.random.default_rng(0)) == uni  # seeded draw


def test_ineligible_expert_state_raises(setup):
    _, tables, key_of, _ = setup
    terminal = int(np.flatnonzero(tables[key_of[3]].graph.is_terminal_pose)[0])
    with pytest.raises(AssertionError):
        label_set("EXP", [(3, terminal)], tables, key_of, np.random.default_rng(0))


def test_greedy_metric_exact_value_is_optimal_and_noise_is_not(setup):
    _, tables, key_of, _ = setup
    states = all_eligible(tables, set(key_of.values()))
    exact = {k: t.graph.value for k, t in tables.items()}
    m = metrics(state_arrays(states, tables, exact, GAMMA))
    assert m["greedy_optimal"] == 1.0 and m["greedy_regret"] == pytest.approx(0.0, abs=1e-12)
    assert m["sibling"]["d1"] == 1.0 and m["value"]["rmse"] == 0.0
    rng = np.random.default_rng(0)
    noisy = {k: v + rng.normal(0, 0.05, len(v)) for k, v in exact.items()}
    mn = metrics(state_arrays(states, tables, noisy, GAMMA))
    assert mn["greedy_optimal"] < 1.0 and mn["greedy_regret"] > 0.0


def test_greedy_uses_reward_only_on_goal_transitions(setup):
    """A value that is wrong only at goal poses must not change any decision (terminal successors are masked)."""
    _, tables, key_of, _ = setup
    states = all_eligible(tables, set(key_of.values()))
    bad_goal = {k: np.where(t.graph.is_terminal_pose, 100.0, t.graph.value) for k, t in tables.items()}
    assert metrics(state_arrays(states, tables, bad_goal, GAMMA))["greedy_optimal"] == 1.0


def test_labelled_inputs_targets_are_v_star(setup):
    _, tables, key_of, _ = setup
    items = all_eligible(tables, {key_of[3]})
    for name, dim in (("AE", 8), ("SYM", 247), ("D", 1)):
        ds = LabelledInputs(items, tables, name)
        assert ds.z.shape == (len(items), dim)
    k = key_of[3]
    assert np.allclose(ds.g.numpy(), tables[k].graph.value[[p for _, p in items]], atol=1e-6)
    assert np.allclose(ds.z[:, 0].numpy() * 20.0, tables[k].graph.steps_to_goal[[p for _, p in items]])


def test_place_agent_and_expert_return_equal_v_star(setup):
    """Start-state labels (docs/value_startlabels_spec.md): placing the agent and following the expert gives V*."""
    from scripts.collect_start_labels import expert_return
    sim, _, _, (seed, _, _) = setup
    sim.reset(seed)
    graph = PoseGraph(sim, GAMMA)
    eligible = np.flatnonzero(np.isfinite(graph.steps_to_goal) & ~graph.is_terminal_pose)
    for p in eligible[:: max(1, len(eligible) // 15)]:
        sim.reset(seed)
        sim.place_agent(graph.poses[p])
        assert sim.pose() == graph.poses[p]
        g, steps = expert_return(sim, graph, GAMMA, 64)
        assert abs(g - graph.value[p]) <= 1e-9 and steps == graph.steps_to_goal[p]
    walls = [(x, y) for (x, y), kind in sim.layout_cells().items() if kind in ("wall", "goal")]
    with pytest.raises(ValueError):
        sim.place_agent((*walls[0], 0))


def test_encoder_grid_is_the_input_of_the_bottleneck():
    """AEGRID (docs/value_representation_spec.md) must be exactly what the encoder's linear layer reads."""
    from world_model.evaluation.value_rootcause import encoder_grid, standardize_input, LayoutTable
    from world_model.models.encoder import ConvEncoder
    torch.manual_seed(0)
    enc = ConvEncoder((72, 72), [32, 64, 64], 64).eval()
    frames = torch.randint(0, 256, (5, 72, 72, 3), dtype=torch.uint8).numpy()
    grid = encoder_grid(enc, frames, batch_size=2)
    assert grid.shape == (5, 64 * 9 * 9)
    with torch.no_grad():
        assert torch.allclose(enc.fc(grid), enc.raw_features(torch.from_numpy(frames)), atol=1e-5)
    tables = {"a": LayoutTable(None, {"G": grid.clone()}, np.ones(5, bool))}
    standardize_input(tables, "G", {"a"})
    x = tables["a"].inputs["G"]
    assert torch.allclose(x.mean(0), torch.zeros(x.shape[1]), atol=1e-5)
