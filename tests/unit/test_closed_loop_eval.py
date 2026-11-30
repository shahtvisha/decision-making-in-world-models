"""Oscillation definitions, divergence and bootstrap of the closed-loop evaluation (docs/closed_loop_eval_spec.md)."""

import numpy as np

from world_model.evaluation.closed_loop_eval import (
    cluster_bootstrap, first_divergence, hierarchical_bootstrap, oscillation_stats, persistent_cycle, repeated_cycles)


def test_no_revisit_is_not_a_cycle():
    s = np.arange(10)
    st = oscillation_stats(s, np.zeros(10, int))
    assert not st["persistent_cycle"] and st["first_revisit"] is None and st["unique_states"] == 10
    assert st["longest_repeated_cycle"] == 0 and st["fraction_in_repeated_cycles"] == 0.0


def test_periodic_tail_onset_and_period():
    # 3 transient steps, then a period-2 cycle 7,8 until the end
    s = np.array([1, 2, 3, 7, 8, 7, 8, 7, 8, 7])
    assert persistent_cycle(s) == (3, 2)
    st = oscillation_stats(s, np.array([2, 2, 2, 0, 1, 0, 1, 0, 1, 0]))
    assert st["cycle_onset"] == 3 and st["cycle_period"] == 2 and st["time_in_cycle"] == 7
    assert st["first_revisit"] == 5 and st["revisit_starts_cycle"] is True
    assert st["repeated_pairs"] == 2 and st["repeat_occurrences"] == 5


def test_single_revisit_without_repetition_is_not_persistent():
    # state 5 revisited once, then the trajectory leaves: not an oscillation
    s = np.array([4, 5, 6, 5, 9, 10, 11, 12])
    assert persistent_cycle(s) is None
    st = oscillation_stats(s, np.zeros(len(s), int))
    assert st["first_revisit"] == 3 and not st["persistent_cycle"] and st["revisit_starts_cycle"] is False


def test_short_tail_needs_two_periods_and_min_length():
    assert persistent_cycle(np.array([1, 2, 3, 4, 3])) is None             # one period only
    assert persistent_cycle(np.array([1, 2, 3, 3])) is None                # self-loop tail of 2 < min_tail
    assert persistent_cycle(np.array([1, 2, 3, 3, 3, 3])) == (2, 1)        # blocked-forward self-loop


def test_repeated_cycles_longest_and_coverage():
    s = np.array([1, 2, 3, 1, 2, 3, 9, 9])
    longest, frac = repeated_cycles(s)
    assert longest == 3 and frac == 1.0


def test_first_divergence_reports_decision():
    base = {"pose_index": np.array([0, 1, 2]), "steps_to_goal": np.array([3.0, 2.0, 1.0]), "v_star": np.array([0.9, 0.95, 0.99]),
            **{f"q{k}": np.array([0.9, 0.95, 0.99]) - (0 if k == 2 else 0.02) for k in range(3)},
            **{f"fav{k}": np.zeros(3) for k in range(3)}}
    a = {**base, "action": np.array([2, 0, 2])}
    b = {**base, "action": np.array([2, 2, 2])}
    d = first_divergence(a, b)
    assert d["step"] == 1 and d["action_a"] == 0 and d["action_b"] == 2 and d["b_optimal"] and not d["a_optimal"]
    assert first_divergence(a, a) is None


def test_bootstraps_cover_the_mean():
    rng = np.random.default_rng(0)
    v = rng.random(200)
    c = rng.integers(0, 40, 200)
    lo, hi = cluster_bootstrap(v, c, 500, np.random.default_rng(1))
    assert lo < v.mean() < hi
    lo, hi = hierarchical_bootstrap([(v, c), (v + 0.1, c)], 300, np.random.default_rng(2))
    assert lo < (v.mean() + v.mean() + 0.1) / 2 < hi
