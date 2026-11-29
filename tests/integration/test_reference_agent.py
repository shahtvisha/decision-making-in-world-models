"""Observation-constrained reference agent: correct mapping and goal reaching from views only."""

import numpy as np
import pytest

pytest.importorskip("minigrid")

from world_model.envs.minigrid import GOAL, WALL, MiniGridSim, PoseGraph, TaskReward  # noqa: E402
from world_model.evaluation.reference_agent import OptimisticMappingAgent, transform_to_world  # noqa: E402
from world_model.evaluation.rollout import run_episode  # noqa: E402


def make_sim():
    return MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "egocentric", 8, TaskReward(1.0, 0.01), randomize_start=True)


def test_map_built_from_views_matches_the_true_layout():
    sim = make_sim()
    rng = np.random.default_rng(0)
    for seed in range(10):
        sim.reset(seed)
        start = sim.pose()
        agent = OptimisticMappingAgent()
        for _ in range(15):
            view = sim.symbolic_view()
            agent.observe(view)
            action = int(rng.integers(3))
            agent.update(action)
            _, terminated, _ = sim.step(action)
            if terminated:
                break
        truth = sim.layout_cells()
        world = transform_to_world(agent, start)
        assert world, "nothing mapped"
        for cell, code in world.items():
            kind = truth.get(cell, "wall")  # outside the grid MiniGrid pads with walls
            assert (code == WALL) == (kind == "wall") and (code == GOAL) == (kind == "goal"), (seed, cell, code, kind)


def test_odometry_tracks_the_true_pose_relative_to_start():
    sim = make_sim()
    sim.reset(3)
    agent = OptimisticMappingAgent()
    rng = np.random.default_rng(1)
    start = sim.pose()
    for _ in range(25):
        agent.observe(sim.symbolic_view())
        action = int(rng.integers(3))
        agent.update(action)
        _, terminated, _ = sim.step(action)
        if terminated:
            break
        # The heading offset between the frames is constant.
        assert (sim.pose()[2] - agent.d) % 4 == (start[2] - 3) % 4


def test_reference_agent_solves_held_out_style_episodes():
    sim = make_sim()
    successes, excess = 0, []
    for seed in range(30):
        sim.reset(seed)
        graph = PoseGraph(sim, 0.99)
        shortest = graph.steps_to_goal[graph.index[sim.pose()]]
        record = run_episode(sim, OptimisticMappingAgent(), seed, max_steps=200,
                             observation_fn=lambda s: s.symbolic_view())
        successes += record.success
        if record.success:
            excess.append(record.length - shortest)
    assert successes == 30  # a solvable maze is always eventually solved by frontier exploration
    assert min(excess) >= 0
