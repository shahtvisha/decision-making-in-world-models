"""Scheduling and label counting of the added value-label collection (docs/value_labels_spec.md)."""

import numpy as np

from scripts.collect_value_labels import num_labels, round_robin
from world_model.data.trajectory import Trajectory
from world_model.training.train_heads import StateValues


def traj(num_steps: int, label_start: int, terminated: bool) -> Trajectory:
    rewards = np.full(num_steps, -0.01)
    if terminated:
        rewards[-1] = 1.0
    return Trajectory(observations=np.zeros((num_steps + 1, 2), np.float32), actions=np.zeros(num_steps, np.int64),
                      rewards=rewards, episode_id=0, env_seed=0, terminated=terminated, truncated=not terminated,
                      behavior="expert", value_label_start=label_start)


def test_round_robin_alternates_layouts_and_uses_each_seed_once():
    order = list(round_robin({"b": [5, 6], "a": [1, 2, 3], "c": [9]}))
    assert order == [1, 5, 9, 2, 6, 3]
    assert len(order) == len(set(order))


def test_num_labels_matches_the_value_training_dataset():
    ts = [traj(10, 3, True), traj(5, 5, True), traj(8, 0, False), traj(6, 0, True)]
    assert [num_labels(t) for t in ts] == [7, 0, 0, 6]
    assert sum(num_labels(t) for t in ts) == len(StateValues(ts, 0.99))
