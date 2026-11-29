"""Oracle estimators against hand-computed values on the toy gridworld.

3x3 open grid, goal (2,2), agent at (0,0): shortest-path distance 4.
Actions: 0 up, 1 down, 2 left, 3 right. Up/left bump the border and stay.
"""

import numpy as np
import pytest
import torch

from tests.toy_env import (
    GridSim,
    OneHotPositionEncoder,
    TrueGridDynamics,
    negative_distance_terminal_value,
    shortest_path_policy,
)
from world_model.evaluation.oracle import (
    fixed_continuation_q,
    open_loop_sequence_values,
    simulate_observations,
)
from world_model.evaluation.ranking import is_degenerate
from world_model.evaluation.regret import regret
from world_model.models.dynamics import rollout
from world_model.planning.mpc import enumerate_action_sequences, first_action_values
from world_model.planning.objectives import negative_terminal_squared_distance

ACTIONS = [0, 1, 2, 3]


@pytest.fixture
def sim():
    grid = GridSim(size=3, start=(0, 0))
    grid.reset(seed=0)
    return grid


def test_fixed_continuation_q_hand_values(sim):
    state = sim.snapshot()
    q = fixed_continuation_q(sim, state, ACTIONS, horizon=4, continuation_policy=shortest_path_policy,
                             num_rollouts=3, seed=0, discount=1.0)
    # Moving toward the goal reaches it on step 4; bumping wastes a step.
    np.testing.assert_allclose(q.mean, [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(q.sem, 0.0)  # deterministic -> no Monte Carlo error
    assert regret(q.mean, chosen_index=0) == 1.0


def test_sparse_reward_short_horizon_is_degenerate_and_terminal_value_fixes_it(sim):
    state = sim.snapshot()
    q = fixed_continuation_q(sim, state, ACTIONS, horizon=3, continuation_policy=shortest_path_policy,
                             num_rollouts=1, seed=0, discount=1.0)
    assert is_degenerate(q.mean)  # goal unreachable in 3 steps: every action has value 0
    q_tv = fixed_continuation_q(sim, state, ACTIONS, horizon=1, continuation_policy=shortest_path_policy,
                                num_rollouts=1, seed=0, discount=1.0,
                                terminal_value=negative_distance_terminal_value)
    np.testing.assert_allclose(q_tv.mean, [-4.0, -3.0, -4.0, -3.0])


def test_open_loop_sequence_values_with_discount(sim):
    values = open_loop_sequence_values(sim, sim.snapshot(), np.array([[1, 1, 3, 3], [0, 0, 0, 0]]),
                                       num_rollouts=1, seed=0, discount=0.9)
    np.testing.assert_allclose(values.mean, [0.9**3, 0.0])  # reward on the 4th step (k = 3)


def test_planning_aligned_oracle_equals_fixed_continuation_when_pi_is_optimal(sim):
    """Deterministic env + optimal pi: max over sequences with c_0 = a of G_sim == Q_H^pi(s, a)."""
    state = sim.snapshot()
    horizon = 4
    candidates = enumerate_action_sequences(ACTIONS, horizon, max_candidates=1000)
    g = open_loop_sequence_values(sim, state, candidates.numpy(), num_rollouts=1, seed=0, discount=1.0)
    v_g = first_action_values(candidates, torch.as_tensor(g.mean), ACTIONS).numpy()
    q = fixed_continuation_q(sim, state, ACTIONS, horizon, shortest_path_policy, 1, 0, 1.0)
    np.testing.assert_allclose(v_g, q.mean)


def test_oracle_restores_simulator_state(sim):
    sim.step(1)
    before = sim.snapshot()
    fixed_continuation_q(sim, before, ACTIONS, 4, shortest_path_policy, 2, 0, 1.0)
    after = sim.snapshot()
    assert before[:3] == after[:3] and before[3] == after[3]


def test_stochastic_rollouts_are_seeded_and_use_common_random_numbers():
    sim = GridSim(size=3, start=(0, 0), slip_prob=0.5)
    sim.reset(seed=0)
    state = sim.snapshot()

    def estimate(seed):
        return open_loop_sequence_values(sim, state, np.array([[1, 1, 3, 3], [1, 1, 3, 3]]),
                                         num_rollouts=40, seed=seed, discount=1.0).returns

    first, again, other = estimate(0), estimate(0), estimate(1)
    np.testing.assert_array_equal(first, again)            # reproducible
    np.testing.assert_array_equal(first[0], first[1])      # identical candidates, shared seeds
    assert not np.array_equal(first, other)                # seed matters
    assert 0.0 < first.mean() < 1.0                        # slips cause genuine variance


def test_sim_latent_scores_equal_model_scores_under_perfect_dynamics(sim):
    """J_sim_latent == J_model when the learned dynamics are exact (no termination within H)."""
    state = sim.snapshot()
    candidates = enumerate_action_sequences(ACTIONS, horizon=2, max_candidates=100)
    observations, valid = simulate_observations(sim, state, candidates.numpy(), seed=0)
    assert valid.all()  # goal is 4 steps away, so no sequence of length 2 terminates
    encoder = OneHotPositionEncoder(3)
    goal = encoder(torch.as_tensor(sim.goal_observation())[None])[0]
    n, h = observations.shape[:2]
    true_latents = encoder(torch.as_tensor(observations.reshape(n * h, *observations.shape[2:]))).reshape(n, h, -1)
    z0 = encoder(torch.as_tensor(sim.observe())[None]).expand(n, -1)
    predicted = rollout(TrueGridDynamics(sim), z0, candidates)
    torch.testing.assert_close(predicted, true_latents)
    torch.testing.assert_close(negative_terminal_squared_distance(None, predicted, None, goal),
                               negative_terminal_squared_distance(None, true_latents, None, goal))


def test_simulate_observations_pads_after_termination():
    sim = GridSim(size=2, start=(0, 0))  # goal (1,1) is 2 steps away
    sim.reset(seed=0)
    observations, valid = simulate_observations(sim, sim.snapshot(), np.array([[1, 3, 0]]), seed=0)
    assert valid.tolist() == [[True, True, False]]
    np.testing.assert_array_equal(observations[0, 2], observations[0, 1])
