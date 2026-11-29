import numpy as np
import pytest

from world_model.data.dataset import WindowDataset, split_by_group
from world_model.data.trajectory import Trajectory, load_trajectories, save_trajectories


def _trajectory(steps: int, episode_id: int, env_seed: int) -> Trajectory:
    observations = np.arange((steps + 1) * 2, dtype=np.uint8).reshape(steps + 1, 2) + 10 * episode_id
    actions = np.arange(steps, dtype=np.int64) % 3
    return Trajectory(observations, actions, -0.01 * np.ones(steps), episode_id, env_seed, True, False, "random")


def test_trajectory_validates_lengths():
    with pytest.raises(ValueError):
        Trajectory(np.zeros((3, 2)), np.zeros(3, dtype=np.int64), np.zeros(3), 0, 0, False, False)
    with pytest.raises(ValueError):
        Trajectory(np.zeros((3, 2)), np.zeros(2), np.zeros(2), 0, 0, False, False)  # float actions
    with pytest.raises(ValueError):
        Trajectory(np.zeros((3, 2)), np.zeros(2, dtype=np.int64), np.zeros(3), 0, 0, False, False)


def test_save_load_roundtrip(tmp_path):
    trajectories = [_trajectory(3, 0, 7), _trajectory(0, 1, 8), _trajectory(2, 2, 7)]
    path = tmp_path / "train.npz"
    save_trajectories(path, trajectories, metadata={"policy": "random"})
    loaded, metadata = load_trajectories(path)
    assert metadata == {"policy": "random"}
    for original, restored in zip(trajectories, loaded, strict=True):
        np.testing.assert_array_equal(original.observations, restored.observations)
        np.testing.assert_array_equal(original.actions, restored.actions)
        np.testing.assert_array_equal(original.rewards, restored.rewards)
        assert (original.episode_id, original.env_seed, original.terminated, original.truncated, original.behavior) == (
            restored.episode_id, restored.env_seed, restored.terminated, restored.truncated, restored.behavior)


def test_window_dataset_never_crosses_episodes():
    trajectories = [_trajectory(3, 0, 0), _trajectory(1, 1, 1)]
    dataset = WindowDataset(trajectories, window=2)
    assert len(dataset) == 2  # only episode 0 has >= 2 steps: starts 0 and 1
    item = dataset[1]
    np.testing.assert_array_equal(item["observations"].numpy(), trajectories[0].observations[1:4])
    np.testing.assert_array_equal(item["actions"].numpy(), trajectories[0].actions[1:3])
    with pytest.raises(ValueError):
        WindowDataset(trajectories, window=4)


def test_split_by_group_is_disjoint_complete_and_deterministic():
    group_ids = [s for s in range(10) for _ in range(3)]  # 10 layouts, 3 episodes each
    fractions = {"train": 0.6, "val": 0.2, "test": 0.2}
    splits = split_by_group(group_ids, fractions, seed=0)
    all_indices = np.concatenate(list(splits.values()))
    assert sorted(all_indices.tolist()) == list(range(30))
    groups = {name: {group_ids[i] for i in idx} for name, idx in splits.items()}
    assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"])
    assert [len(groups[n]) for n in fractions] == [6, 2, 2]
    again = split_by_group(group_ids, fractions, seed=0)
    assert all(np.array_equal(splits[n], again[n]) for n in fractions)


def test_split_by_group_rejects_bad_fractions():
    with pytest.raises(ValueError):
        split_by_group([0, 1, 2], {"train": 0.5, "test": 0.4}, seed=0)
    with pytest.raises(ValueError, match="no groups"):
        split_by_group([0, 1], {"train": 0.9, "val": 0.05, "test": 0.05}, seed=0)
