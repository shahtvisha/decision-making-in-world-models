"""Tests for the Experiment D metric definitions (world_model/evaluation/horizon_penalty.py)."""

import numpy as np
import pytest
from scipy import stats

from world_model.evaluation.horizon_penalty import (classify, penalty, random_regret, random_success_probability,
                                                    regret_of, seed_interval)


def test_regret_is_vstar_minus_qstar():
    q = np.array([0.94, 0.98, 0.92])
    assert regret_of(q, 0.98, 1) == 0.0
    assert regret_of(q, 0.98, 0) == pytest.approx(0.04)
    with pytest.raises(ValueError):
        regret_of(q, 0.90, 1)  # V* below a Q*: inconsistent oracle


def test_random_regret_is_exact_expectation():
    q = np.array([0.94, 0.98, 0.92])
    assert random_regret(q, 0.98) == pytest.approx(np.mean([0.04, 0.0, 0.06]))


def test_penalty_is_state_paired_mean_difference():
    learned, perfect = np.array([0.04, 0.0, 0.02]), np.array([0.0, 0.0, 0.02])
    assert penalty(learned, perfect) == pytest.approx(0.04 / 3)
    with pytest.raises(ValueError):
        penalty(learned, perfect[:2])


def test_seed_interval_matches_t_formula():
    x = np.array([0.01, 0.02, -0.005, 0.03, 0.015])
    r = seed_interval(x)
    half = stats.t.ppf(0.975, 4) * x.std(ddof=1) / np.sqrt(5)
    assert r["ci95"] == pytest.approx([x.mean() - half, x.mean() + half])
    assert (r["positive"], r["negative"]) == (4, 1)


@pytest.mark.parametrize("ci, reading", [
    ((0.006, 0.02), "meaningful positive penalty"),
    ((-0.004, 0.005), "practically negligible at this resolution"),
    ((-0.02, -0.006), "meaningful effect in the opposite direction"),
    ((-0.001, 0.02), "inconclusive"),
    ((0.005, 0.02), "inconclusive"),  # lower bound must be strictly above the margin
])
def test_classify_margin(ci, reading):
    assert classify(ci) == reading


def test_random_success_on_a_chain():
    # pose 0 --a0--> goal (reach), a1 stays; from pose 0 success within 1 step is 1/2, within 2 steps 3/4.
    next_pose = np.array([[0, 0]])
    terminal = np.array([[True, False]])
    goal = np.array([[True, False]])
    assert random_success_probability(next_pose, terminal, goal, 1)[0] == pytest.approx(0.5)
    assert random_success_probability(next_pose, terminal, goal, 2)[0] == pytest.approx(0.75)
