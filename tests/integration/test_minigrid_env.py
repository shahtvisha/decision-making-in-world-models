"""MiniGrid adapter: determinism, occlusion, snapshot/restore, and exact-oracle agreement."""

import numpy as np
import pytest

pytest.importorskip("minigrid")

from world_model.envs.interface import AgentEnv  # noqa: E402
from world_model.envs.minigrid import FORWARD, MiniGridSim, PoseGraph, TaskReward, expert_policy  # noqa: E402
from world_model.evaluation.oracle import (  # noqa: E402
    fixed_continuation_q,
    open_loop_sequence_values,
)
from world_model.planning.mpc import enumerate_action_sequences  # noqa: E402

ENV = "MiniGrid-SimpleCrossingS9N2-v0"
REWARD = TaskReward(goal_reward=1.0, step_cost=0.01)
GAMMA = 0.99


def make_sim(mode="egocentric", randomize_start=True):
    return MiniGridSim(ENV, mode, tile_size=8, reward=REWARD, randomize_start=randomize_start)


def test_observation_shapes_and_seed_determinism():
    ego, top = make_sim("egocentric"), make_sim("topdown")
    ego.reset(3)
    top.reset(3)
    assert ego.observe().shape == (56, 56, 3) and ego.observe().dtype == np.uint8
    assert top.observe().shape == (72, 72, 3)
    other = make_sim()
    other.reset(3)
    np.testing.assert_array_equal(ego.observe(), other.observe())
    assert ego.pose() == other.pose()


def test_different_seeds_give_different_layouts():
    sim = make_sim()
    layouts = set()
    for seed in range(20):
        sim.reset(seed)
        layouts.add(tuple(sorted(sim.layout_cells().items())))
    assert len(layouts) > 10  # crossing gaps are randomized by the seed


def test_egocentric_render_blanks_occluded_cells_and_hides_their_contents():
    """Occluded cells are black in our render. MiniGrid empties them too
    (process_vis), so no hidden object can leak into either image."""
    sim = make_sim()
    occluded_seen = 0
    for seed in range(30):
        sim.reset(seed)
        grid, visible = sim._env.gen_obs_grid()
        ours = sim.observe()
        ts = sim.tile_size
        for i in range(grid.width):
            for j in range(grid.height):
                if not visible[i, j]:
                    occluded_seen += 1
                    assert grid.get(i, j) is None  # MiniGrid removed the hidden content
                    assert not ours[j * ts : (j + 1) * ts, i * ts : (i + 1) * ts].any()
    assert occluded_seen > 0


def test_snapshot_restore_reproduces_future_exactly():
    sim = make_sim()
    sim.reset(5)
    rng = np.random.default_rng(0)
    for _ in range(5):
        sim.step(int(rng.integers(3)))
    snap = sim.snapshot()
    actions = rng.integers(3, size=10)

    def run():
        out = []
        for a in actions:
            reward, terminated, truncated = sim.step(int(a))
            out.append((sim.pose(), reward, terminated, sim.observe().copy()))
            if terminated or truncated:
                break
        return out

    first = run()
    sim.restore(snap)
    second = run()
    assert [x[:3] for x in first] == [x[:3] for x in second]
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a[3], b[3])


def test_pose_graph_matches_simulator_stepping():
    sim = make_sim()
    rng = np.random.default_rng(1)
    for seed in range(5):
        sim.reset(seed)
        graph = PoseGraph(sim, GAMMA)
        start = sim.snapshot()
        sequences = rng.integers(3, size=(30, 12))
        poses, rewards, valid, alive = graph.rollout(graph.index[sim.pose()], sequences)
        for n, sequence in enumerate(sequences):
            sim.restore(start)
            for k, a in enumerate(sequence):
                if not valid[n, k]:
                    break
                reward, terminated, _ = sim.step(int(a))
                assert graph.poses[poses[n, k]] == sim.pose()
                assert reward == pytest.approx(rewards[n, k])
                if terminated:
                    assert not alive[n]
                    break


def test_observation_table_matches_live_observations():
    sim = make_sim()
    sim.reset(2)
    graph = PoseGraph(sim, GAMMA)
    table = graph.observation_table(sim)
    for _ in range(8):
        np.testing.assert_array_equal(table[graph.index[sim.pose()]], sim.observe())
        sim.step(FORWARD if sim._env.grid.get(*sim._env.front_pos) is None else 1)


def test_expert_reaches_goal_with_return_equal_to_value():
    sim = make_sim()
    for seed in range(5):
        sim.reset(seed)
        graph = PoseGraph(sim, GAMMA)
        start_value = graph.value[graph.index[sim.pose()]]
        policy = expert_policy(sim, graph)
        expected_steps = graph.steps_to_goal[graph.index[sim.pose()]]
        d = expected_steps
        assert start_value == pytest.approx(-REWARD.step_cost * (1 - GAMMA ** (d - 1)) / (1 - GAMMA) + GAMMA ** (d - 1))
        steps = 0
        total, discount, done = 0.0, 1.0, False
        while not done:
            reward, terminated, truncated = sim.step(policy())
            steps += 1
            total += discount * reward
            discount *= GAMMA
            done = terminated or truncated
        assert sim.is_success() and steps == expected_steps
        assert total == pytest.approx(start_value)


def test_snapshot_oracles_agree_with_exact_tabular_oracle():
    """Generic snapshot/restore estimators == PoseGraph: G_sim per sequence, and
    Q^pi_H with the expert continuation and V* terminal value == Q* for every H."""
    sim = make_sim()
    sim.reset(7)
    graph = PoseGraph(sim, GAMMA)
    state = sim.snapshot()
    start = graph.index[sim.pose()]

    def terminal_value(s):
        return graph.value[graph.index[s.pose()]]

    sequences = enumerate_action_sequences([0, 1, 2], horizon=4, max_candidates=100).numpy()
    g_snapshot = open_loop_sequence_values(sim, state, sequences, 1, 0, GAMMA, terminal_value=terminal_value)
    np.testing.assert_allclose(g_snapshot.mean, graph.sequence_values(start, sequences))
    for horizon in (1, 3, 6):
        q = fixed_continuation_q(sim, state, [0, 1, 2], horizon, expert_policy(sim, graph), 1, 0, GAMMA,
                                 terminal_value=terminal_value)
        np.testing.assert_allclose(q.mean, graph.q[start])
    assert sim.pose() == graph.poses[start]  # simulator restored


def test_agent_env_hides_pose_but_reports_reward():
    sim = make_sim()
    env = AgentEnv(sim)
    obs = env.reset(4)
    step = env.step(FORWARD)
    assert obs.shape == (56, 56, 3)
    assert set(vars(step)) == {"observation", "reward", "terminated", "truncated"}


def test_task_objective_with_exact_components_equals_planning_aligned_oracle():
    """TaskObjective(perfect dynamics, exact termination, V_hat = V*) == G_sim for every sequence."""
    import torch
    from torch import nn

    from world_model.planning.objectives import TaskObjective

    sim = make_sim()
    sim.reset(11)
    graph = PoseGraph(sim, GAMMA)
    num_poses = len(graph.poses)
    terminal = torch.as_tensor(graph.terminal)
    value = torch.as_tensor(graph.value)

    class ExactTermination(nn.Module):
        def forward(self, z, actions):
            return torch.where(terminal[z.argmax(dim=1), actions], 50.0, -50.0).to(z.dtype)

    class ExactValue(nn.Module):
        def forward(self, z):
            return value[z.argmax(dim=1)].to(z.dtype)

    objective = TaskObjective(ExactTermination(), ExactValue(), REWARD.goal_reward, REWARD.step_cost, GAMMA)
    start = graph.index[sim.pose()]
    eye = torch.eye(num_poses, dtype=torch.float64)
    for horizon in (1, 4, 8):
        sequences = enumerate_action_sequences([0, 1, 2], horizon, max_candidates=10_000)
        poses, _, _, _ = graph.rollout(start, sequences.numpy())
        scores = objective(eye[start], eye[torch.as_tensor(poses)], sequences)
        np.testing.assert_allclose(scores.numpy(), graph.sequence_values(start, sequences.numpy()), atol=1e-12)


@pytest.mark.parametrize("env_id", ["MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-SimpleCrossingS9N2-v0",
                                    "MiniGrid-SimpleCrossingS9N3-v0", "MiniGrid-SimpleCrossingS11N5-v0"])
def test_random_starts_are_always_solvable(env_id):
    """Regression: some rooms are sealed off; random starts must never land there."""
    sim = MiniGridSim(env_id, "egocentric", 8, REWARD, randomize_start=True)
    for seed in range(200):
        sim.reset(seed)
        graph = PoseGraph(sim, GAMMA)
        assert np.isfinite(graph.steps_to_goal[graph.index[sim.pose()]]), seed
