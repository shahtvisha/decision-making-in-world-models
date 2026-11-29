import numpy as np
import torch

from world_model.evaluation.value_diagnostics import objective_parts, pair_indices, ranking_counts
from world_model.evaluation.value_diagnostics_analysis import across, error_stats, state_ranking
from world_model.models.heads import TerminationHead, ValueHead
from world_model.planning.objectives import TaskObjective


def test_objective_parts_reproduce_task_objective():
    torch.manual_seed(0)
    term, value = TerminationHead(8, 3, [16]), ValueHead(8, [16])
    objective = TaskObjective(term, value, goal_reward=1.0, step_cost=0.01, discount=0.99)
    z0, predicted = torch.randn(8), torch.randn(5, 4, 8)
    actions = torch.randint(0, 3, (5, 4))
    reward_part, alive_end, _ = objective_parts(objective, z0, predicted, actions)
    with torch.no_grad():
        expected = objective(z0, predicted, actions)
        rebuilt = reward_part + 0.99 ** 4 * alive_end * value(predicted[:, -1])
    assert torch.allclose(rebuilt, expected, atol=1e-6)


def test_telescoping_decomposition_is_exact():
    rng = np.random.default_rng(0)
    r, w = rng.normal(size=50), rng.uniform(size=50)
    v_pred, v_real, v_star, g = (rng.normal(size=50) for _ in range(4))
    j_model, j_real, j_star = r + w * v_pred, r + w * v_real, r + w * v_star
    total = j_model - g
    assert np.allclose(total, (j_model - j_real) + (j_real - j_star) + (j_star - g))
    assert np.allclose(v_pred - v_star, (v_pred - v_real) + (v_real - v_star))


def test_ranking_counts_bins_and_ties():
    truth = np.array([0.0, 0.01, 0.05, 0.05])
    scores = np.array([0.0, 0.02, 0.01, 0.03])
    pairs = np.array([[0, 1], [0, 2], [1, 2], [2, 3]])
    out = ranking_counts(scores, truth, pairs)
    # pair (2,3) is an exact tie in truth; (0,1) gap 0.01 bin 0 correct; (0,2) gap 0.05 bin 2 correct;
    # (1,2) gap 0.04 bin 2 reversed.
    assert out["ties"] == 1
    assert out["total"].tolist() == [1, 0, 2, 0] and out["correct"].tolist() == [1, 0, 1, 0]


def test_score_ties_on_untied_pairs_are_errors():
    out = ranking_counts(np.array([1.0, 1.0]), np.array([0.0, 0.03]), np.array([[0, 1]]))
    assert out["correct"].sum() == 0 and out["total"].sum() == 1


def test_pair_indices_all_or_sampled():
    assert len(pair_indices(5, np.random.default_rng(0))) == 10
    pairs = pair_indices(200, np.random.default_rng(0))
    assert len(pairs) == 2000 and np.all(pairs[:, 0] < pairs[:, 1])


def test_state_ranking_excludes_terminal_and_ties():
    succ_vhat = np.array([[0.5, 0.4, 0.9], [0.1, 0.2, 0.3]])
    succ_vstar = np.array([[0.6, 0.6, 0.8], [0.3, 0.2, 0.1]])
    succ_steps = np.array([[3, 3, 2], [1, 2, 3]])
    succ_terminal = np.array([[False, False, False], [False, False, True]])
    out = state_ranking(succ_vhat, succ_vstar, succ_steps, succ_terminal)
    # state 0: (0,1) tie; (0,2) d=1 correct; (1,2) d=1 correct. state 1: only (0,1) usable, d=1, reversed.
    assert out["ties"] == 1 and out["pairs"][1] == 3 and np.isclose(out["accuracy"][1], 2 / 3)


def test_error_stats_and_across():
    s = error_stats(np.array([1.0, 2.0]), np.array([0.0, 2.0]))
    assert s["mae"] == 0.5 and s["bias"] == 0.5 and s["mse"] == 0.5
    a = across([1.0, 2.0, 3.0])
    assert a["mean"] == 2.0 and a["ci95"][0] < 2.0 < a["ci95"][1] and a["n"] == 3
