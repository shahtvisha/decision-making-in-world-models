"""Prediction, ranking, and regret metrics on hand-computed examples."""

import math

import numpy as np
import pytest
import torch

from world_model.evaluation.oracle import ValueEstimate
from world_model.evaluation.prediction import per_horizon_cosine_distance, per_horizon_mse
from world_model.evaluation.ranking import (
    average_ranks,
    is_degenerate,
    kendall_tau_b,
    spearman_rho,
    top_action_agreement,
)
from world_model.evaluation.regret import regret, regret_from_estimate, summarize


def test_per_horizon_mse_and_cosine():
    target = torch.zeros(2, 2, 2)
    target[..., 0] = 1.0  # every target is (1, 0)
    predicted = torch.zeros(2, 2, 2)
    predicted[:, 0] = torch.tensor([1.0, 0.0])   # horizon 1: exact
    predicted[:, 1] = torch.tensor([0.0, 1.0])   # horizon 2: orthogonal
    torch.testing.assert_close(per_horizon_mse(predicted, target), torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(per_horizon_cosine_distance(predicted, target), torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError):
        per_horizon_mse(predicted, torch.zeros(2, 3, 2))


def test_average_ranks_with_ties():
    np.testing.assert_allclose(average_ranks(np.array([10.0, 20.0, 10.0, 30.0])), [1.5, 3.0, 1.5, 4.0])


def test_rank_correlations_hand_cases():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert kendall_tau_b(x, x) == pytest.approx(1.0)
    assert kendall_tau_b(x, -x) == pytest.approx(-1.0)
    assert spearman_rho(x, x[::-1]) == pytest.approx(-1.0)
    # x = [1,2,3], y = [1,1,2]: pairs (dx,dy) signs: (+,0), (+,+), (+,+)
    # n_c - n_d = 2, n0 = 3, ties in y = 1 -> tau_b = 2 / sqrt(3 * 2)
    assert kendall_tau_b(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0])) == pytest.approx(2 / math.sqrt(6))


def test_rank_correlations_are_nan_when_undefined():
    constant = np.zeros(4)
    x = np.arange(4.0)
    assert math.isnan(kendall_tau_b(x, constant))
    assert math.isnan(spearman_rho(x, constant))


def test_rank_correlations_match_scipy_on_tied_data():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.integers(0, 4, 7).astype(float)
        y = rng.integers(0, 4, 7).astype(float)
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        assert kendall_tau_b(x, y) == pytest.approx(stats.kendalltau(x, y, variant="b").statistic)
        assert spearman_rho(x, y) == pytest.approx(stats.spearmanr(x, y).statistic)


def test_top_action_agreement_uses_oracle_argmax_set():
    oracle = np.array([0.0, 1.0, 1.0])
    assert top_action_agreement(np.array([0.0, 0.0, 5.0]), oracle)       # tied-best choice
    assert not top_action_agreement(np.array([5.0, 0.0, 0.0]), oracle)
    assert top_action_agreement(np.array([5.0, 0.0, 0.0]), np.array([0.95, 1.0, 1.0]), atol=0.1)
    assert is_degenerate(np.array([2.0, 2.0, 2.0])) and not is_degenerate(oracle)


def test_regret_point_values():
    values = np.array([0.0, 1.0, 1.0, 0.5])
    assert regret(values, 1) == 0.0 and regret(values, 2) == 0.0
    assert regret(values, 3) == pytest.approx(0.5)
    with pytest.raises(IndexError):
        regret(values, 4)


def test_regret_from_estimate_uses_paired_differences():
    returns = np.array([[1.0, 3.0, 2.0],    # mean 2  -> oracle-best
                        [0.0, 2.0, 2.0]])   # mean 4/3
    estimate = regret_from_estimate(ValueEstimate(returns), chosen_index=1)
    differences = np.array([1.0, 1.0, 0.0])
    assert estimate.oracle_index == 0
    assert estimate.mean == pytest.approx(regret(returns.mean(axis=1), 1))
    assert estimate.sem == pytest.approx(differences.std(ddof=1) / math.sqrt(3))


def test_summarize_rejects_nan_and_reports_sem():
    summary = summarize([1.0, 2.0, 3.0])
    assert (summary.mean, summary.n) == (2.0, 3)
    assert summary.sem == pytest.approx(1.0 / math.sqrt(3))
    assert math.isnan(summarize([1.0]).sem)
    with pytest.raises(ValueError):
        summarize([1.0, float("nan")])
