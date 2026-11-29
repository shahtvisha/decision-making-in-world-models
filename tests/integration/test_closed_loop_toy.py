"""Closed-loop harness and data collection on the toy gridworld."""

import numpy as np
import torch

from tests.toy_env import GridSim, OneHotPositionEncoder, TrueGridDynamics, shortest_path_policy
from world_model.data.collection import collect_trajectory, uniform_random_policy
from world_model.envs.interface import AgentEnv
from world_model.evaluation.oracle import fixed_continuation_q
from world_model.evaluation.ranking import top_action_agreement
from world_model.evaluation.regret import regret
from world_model.evaluation.rollout import run_episode
from world_model.models.world_model import WorldModel
from world_model.planning.mpc import MPCAgent, enumerate_action_sequences, first_action_values
from world_model.planning.objectives import negative_terminal_squared_distance

ACTIONS = [0, 1, 2, 3]


def _perfect_world_model(sim: GridSim) -> WorldModel:
    return WorldModel(OneHotPositionEncoder(sim.size), TrueGridDynamics(sim), freeze_encoder=True)


def _distance_objective(sim: GridSim):
    """Test-only objective: -(sum over all H predicted cells of true path distance).

    Summing over steps (rather than scoring only the final cell) makes delay
    costly. A terminal-only version is indifferent between reaching the goal
    now and bumping a wall first, and procrastinates forever."""
    distance = torch.tensor([sim.distance[(r, c)] for r in range(sim.size) for c in range(sim.size)],
                            dtype=torch.float32)

    def objective(_z_start, predicted, _actions, _goal):
        return -distance[predicted.argmax(dim=2)].sum(dim=1)

    return objective


def _q_regret(horizon, discount):
    def step_metrics(sim, agent, action):
        q = fixed_continuation_q(sim, sim.snapshot(), ACTIONS, horizon, shortest_path_policy, 1, 0, discount)
        metrics = {"regret": regret(q.mean, ACTIONS.index(action))}
        if getattr(agent, "last_plan", None) is not None:
            plan_ = agent.last_plan
            model_values = first_action_values(plan_.candidates, plan_.scores, ACTIONS).numpy()
            metrics["top_action_agreement"] = float(top_action_agreement(model_values, q.mean))
        return metrics
    return step_metrics


class _RecordingAgent:
    def __init__(self):
        self.inputs = []

    def reset(self, goal_observation):
        self.inputs.append(goal_observation)

    def act(self, observation):
        self.inputs.append(observation)
        return 1


def test_agent_receives_only_image_copies():
    sim = GridSim(size=3, start=(0, 0))
    agent = _RecordingAgent()
    record = run_episode(sim, agent, env_seed=0, max_steps=3, goal_image=True)
    assert all(isinstance(x, np.ndarray) and x.shape == (3, 3, 3) and x.dtype == np.uint8 for x in agent.inputs)
    assert record.length == 3 and record.truncated and not record.success
    assert np.isnan(record.cumulative_regret)


def test_mpc_with_perfect_model_and_informative_objective_succeeds_with_zero_regret():
    sim = GridSim(size=3, start=(0, 0))
    candidates = enumerate_action_sequences(ACTIONS, horizon=2, max_candidates=100)
    agent = MPCAgent(_perfect_world_model(sim), _distance_objective(sim), candidates)
    record = run_episode(sim, agent, env_seed=0, max_steps=10, step_metrics=_q_regret(horizon=4, discount=0.9),
                         metadata={"horizon": 2})
    assert record.success and record.terminated and record.length == 4  # shortest path
    assert record.episode_return == 1.0
    assert [m["regret"] for m in record.step_metrics] == [0.0, 0.0, 0.0, 0.0]
    assert all(m["top_action_agreement"] == 1.0 for m in record.step_metrics)
    assert agent.last_plan is not None and agent.last_plan.scores.shape == (16,)


def test_terminal_latent_objective_can_fail_even_with_perfect_dynamics():
    """Documents a real failure mode, not a bug: with a terminal-only latent
    objective, sequences that leave and return by step H score the same as
    direct ones, and first-index tie-breaking makes the agent oscillate.
    Dynamics are exact here, so the failure is entirely due to the objective.

    It also shows that undiscounted sparse-reward regret is blind to this:
    every wasted action still leaves the goal reachable within H, so Q is
    unchanged and the regret is 0 although the agent never succeeds. Only a
    delay-sensitive oracle (discount < 1, or a step penalty) registers it."""
    sim = GridSim(size=3, start=(0, 0))
    candidates = enumerate_action_sequences(ACTIONS, horizon=4, max_candidates=1000)

    def run(discount):
        agent = MPCAgent(_perfect_world_model(sim), negative_terminal_squared_distance, candidates)
        return run_episode(sim, agent, env_seed=0, max_steps=20, step_metrics=_q_regret(4, discount), goal_image=True)

    undiscounted, discounted = run(1.0), run(0.9)
    assert not undiscounted.success and not discounted.success
    assert undiscounted.cumulative_regret == 0.0
    assert discounted.cumulative_regret > 0.0


def test_collection_is_reproducible_and_consistent():
    def collect(seed):
        sim = GridSim(size=4)
        rng = np.random.default_rng(seed)
        return collect_trajectory(AgentEnv(sim), lambda: uniform_random_policy([0, 1, 2, 3], rng),
                                  env_seed=seed, episode_id=0, max_steps=15, behavior="random")

    first, again = collect(3), collect(3)
    np.testing.assert_array_equal(first.observations, again.observations)
    np.testing.assert_array_equal(first.actions, again.actions)
    assert first.observations.shape[0] == first.num_steps + 1
    assert first.terminated or first.truncated
