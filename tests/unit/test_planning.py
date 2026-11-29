import pytest
import torch

from world_model.planning.mpc import enumerate_action_sequences, first_action_values, plan
from world_model.planning.objectives import build_objective, negative_terminal_squared_distance


def test_enumeration_is_complete_unique_and_lexicographic():
    candidates = enumerate_action_sequences([0, 1, 2], horizon=3, max_candidates=100)
    assert candidates.shape == (27, 3) and candidates.dtype == torch.int64
    assert len({tuple(row.tolist()) for row in candidates}) == 27
    assert candidates[0].tolist() == [0, 0, 0] and candidates[1].tolist() == [0, 0, 1]
    assert candidates[-1].tolist() == [2, 2, 2]


def test_enumeration_guards():
    with pytest.raises(ValueError, match="exceeds max_candidates"):
        enumerate_action_sequences([0, 1, 2], horizon=5, max_candidates=100)
    with pytest.raises(ValueError):
        enumerate_action_sequences([0, 0], horizon=2, max_candidates=100)
    with pytest.raises(ValueError):
        enumerate_action_sequences([0, 1], horizon=0, max_candidates=100)


def test_terminal_objective_uses_only_last_step():
    goal = torch.tensor([1.0, 0.0])
    predicted = torch.tensor([
        [[9.0, 9.0], [1.0, 0.0]],   # far at step 1, at goal at step 2 -> score 0
        [[1.0, 0.0], [0.0, 2.0]],   # at goal at step 1, then ||(-1, 2)||^2 = 5
    ])
    scores = negative_terminal_squared_distance(None, predicted, None, goal)
    torch.testing.assert_close(scores, torch.tensor([0.0, -5.0]))


def test_terminal_objective_supports_token_features_and_checks_shapes():
    predicted = torch.ones(2, 3, 4, 5)  # (N, H, tokens, dim)
    goal = torch.zeros(4, 5)
    scores = negative_terminal_squared_distance(None, predicted, None, goal)
    torch.testing.assert_close(scores, torch.tensor([-20.0, -20.0]))
    with pytest.raises(ValueError):
        negative_terminal_squared_distance(None, predicted, None, torch.zeros(5))
    with pytest.raises(ValueError, match="goal image"):
        negative_terminal_squared_distance(None, predicted, None, None)


def test_build_objective_rejects_unknown_names():
    assert build_objective({"planning": {"objective": "neg_terminal_sq_l2"}}) is negative_terminal_squared_distance
    with pytest.raises(ValueError):
        build_objective({"planning": {"objective": "cosine"}})


def _additive_predict(z0, actions):
    """Latent = running sum of actions: z_k = z0 + sum_{j<=k} a_j (shape (N, H, 1))."""
    return z0.unsqueeze(1) + actions.cumsum(dim=1).unsqueeze(-1).to(z0.dtype)


def test_plan_selects_argmax_and_returns_its_first_action():
    candidates = enumerate_action_sequences([0, 1, 2], horizon=2, max_candidates=100)
    result = plan(torch.tensor([0.0]), torch.tensor([3.0]), _additive_predict, candidates,
                  negative_terminal_squared_distance)
    # Sums equal to 3: (1, 2) and (2, 1); first in lexicographic order is (1, 2).
    assert candidates[result.best_index].tolist() == [1, 2]
    assert result.first_action == 1
    assert result.scores.shape == (9,)


def test_first_action_values_agree_with_plan_choice():
    torch.manual_seed(0)
    action_ids = [0, 1, 2]
    candidates = enumerate_action_sequences(action_ids, horizon=3, max_candidates=100)
    for _ in range(20):
        scores = torch.randint(0, 4, (27,)).float()  # many ties on purpose
        values = first_action_values(candidates, scores, action_ids)
        best = int(torch.argmax(scores))
        assert action_ids[int(torch.argmax(values))] == int(candidates[best, 0])
        for i, a in enumerate(action_ids):
            assert values[i] == scores[candidates[:, 0] == a].max()


def test_plan_rejects_non_finite_scores():
    candidates = enumerate_action_sequences([0, 1], horizon=1, max_candidates=10)
    with pytest.raises(ValueError, match="non-finite"):
        plan(torch.tensor([0.0]), torch.tensor([0.0]), _additive_predict, candidates,
             lambda z, p, a, g: torch.tensor([0.0, float("nan")]))
