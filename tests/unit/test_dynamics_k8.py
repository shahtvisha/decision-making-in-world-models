"""Matched-update training for the K = 8 vs K = 4 comparison (docs/dynamics_k8_spec.md)."""

import numpy as np
import pytest
import torch

from scripts.train_dynamics_k8 import state_hash
from world_model.data.dataset import ContextWindowDataset
from world_model.data.trajectory import Trajectory
from world_model.models.dynamics import MLPDynamics
from world_model.training.loop import FixedLengthLoader, make_loader
from world_model.training.train_dynamics import train_dynamics
from world_model.utils.logging import MetricsWriter


def trajectories(n: int = 4, steps: int = 14) -> list[Trajectory]:
    out = []
    for s in range(n):
        rng = np.random.default_rng(s)
        out.append(Trajectory(observations=rng.normal(size=(steps + 1, 4)).astype(np.float32),
                              actions=rng.integers(0, 3, steps).astype(np.int64), rewards=np.zeros(steps),
                              episode_id=s, env_seed=s, terminated=False, truncated=True, behavior="random"))
    return out


def ids(batch) -> list:
    return batch["targets"][:, 0, 0].tolist()  # a per-window fingerprint


def test_fixed_length_equals_plain_loader_when_lengths_match():
    ds = ContextWindowDataset(trajectories(), 1, 4)
    plain, wrapped = make_loader(ds, 8, True, 3), FixedLengthLoader(make_loader(ds, 8, True, 3), len(make_loader(ds, 8, True, 3)))
    for _ in range(3):  # successive epochs draw successive permutations in both
        assert [ids(b) for b in plain] == [ids(b) for b in wrapped]


def test_fixed_length_cycles_through_reshuffled_passes():
    ds = ContextWindowDataset(trajectories(), 1, 8)
    base = make_loader(ds, 8, True, 0)
    per_pass = len(base)
    loader = FixedLengthLoader(make_loader(ds, 8, True, 0), per_pass + 2)
    assert len(loader) == per_pass + 2
    seen = [x for _ in range(2) for b in loader for x in ids(b)]
    reference = [x for _ in range(3) for b in base for x in ids(b)]
    assert seen == reference[:len(seen)]          # the same stream as successive plain epochs, cut at fixed lengths
    first_pass = [x for b in list(make_loader(ds, 8, True, 0))[:per_pass] for x in ids(b)]
    assert sorted(first_pass) == sorted(x for i in range(len(ds)) for x in [ds[i]["targets"][0, 0].item()])
    with pytest.raises(ValueError):
        FixedLengthLoader(base, 0)


def train(k: int, batches_per_epoch, tmp_path, name):
    torch.manual_seed(0)
    dyn = MLPDynamics(4, 3, [8], predict_residual=True)
    data = trajectories()
    best = train_dynamics(dyn, data[:3], data[3:], k, 4, 8, 1e-3, 0.0, 0, MetricsWriter(tmp_path / f"{name}.jsonl"),
                          batches_per_epoch=batches_per_epoch)
    return dyn, best


def test_matched_updates_reduces_to_default_and_changes_only_epoch_length(tmp_path):
    passes = len(make_loader(ContextWindowDataset(trajectories()[:3], 1, 4), 8, True, 0))
    plain, _ = train(4, None, tmp_path, "plain")
    matched, _ = train(4, passes, tmp_path, "matched")
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), matched.state_dict().values()))
    k8, best = train(8, passes, tmp_path, "k8")
    assert best["epochs_run"] == 4 and not torch.equal(next(iter(k8.state_dict().values())),
                                                        next(iter(plain.state_dict().values())))


def test_matched_updates_rejected_with_blocked_weighting(tmp_path):
    dyn = MLPDynamics(4, 3, [8], predict_residual=True)
    with pytest.raises(NotImplementedError):
        train_dynamics(dyn, trajectories()[:3], trajectories()[3:], 4, 1, 8, 1e-3, 0.0, 0, MetricsWriter(tmp_path / "x.jsonl"),
                       blocked_window_weight=4.0, forward_action=2, batches_per_epoch=5)


def test_state_hash_identifies_initialization():
    torch.manual_seed(0)
    a = MLPDynamics(4, 3, [8], predict_residual=True)
    torch.manual_seed(0)
    b = MLPDynamics(4, 3, [8], predict_residual=True)
    c = MLPDynamics(4, 3, [8], predict_residual=True)
    assert state_hash(a) == state_hash(b) != state_hash(c)
