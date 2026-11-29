import numpy as np
import pytest
import torch

from world_model.data.trajectory import Trajectory
from world_model.models.dynamics import MLPDynamics
from world_model.models.encoder import ConvDecoder, ConvEncoder
from world_model.models.heads import TerminationHead, ValueHead
from world_model.training.train_dynamics import train_dynamics
from world_model.training.train_heads import StateValues, TransitionTermination, discounted_returns, train_heads
from world_model.utils.logging import MetricsWriter


def test_conv_autoencoder_shapes_and_standardization():
    encoder = ConvEncoder((56, 56), [8, 16, 16], latent_dim=12)
    decoder = ConvDecoder(encoder, [8, 16, 16])
    images = torch.randint(0, 255, (5, 56, 56, 3), dtype=torch.uint8)
    raw = encoder.raw_features(images)
    assert raw.shape == (5, 12) and decoder(raw).shape == (5, 3, 56, 56)
    encoder.set_standardization(raw.mean(0).detach(), raw.std(0).detach())
    z = encoder(images)
    torch.testing.assert_close(z.mean(0), torch.zeros(12), atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        ConvEncoder((50, 56), [8, 16, 16], 12)


def test_discounted_returns_hand_values():
    rewards = np.array([-0.01, -0.01, 1.0])
    np.testing.assert_allclose(discounted_returns(rewards, 0.9), [-0.01 - 0.009 + 0.81, -0.01 + 0.9, 1.0])


def _traj(steps, behavior, terminated, dim=4, seed=0, label_start=None):
    rng = np.random.default_rng(seed)
    rewards = -0.01 * np.ones(steps)
    if terminated:
        rewards[-1] = 1.0
    if label_start is None:
        label_start = 0 if behavior == "expert" else -1
    return Trajectory(rng.normal(size=(steps + 1, dim)).astype(np.float32), rng.integers(0, 3, steps),
                      rewards, seed, seed, terminated, not terminated, behavior, label_start)


def test_head_datasets_use_only_valid_labels():
    trajs = [_traj(5, "expert", True), _traj(6, "random", False, seed=1), _traj(4, "expert", False, seed=2)]
    term = TransitionTermination(trajs)
    assert len(term) == 15 and float(term.y.sum()) == 1.0 and term.y[4] == 1.0
    values = StateValues(trajs, discount=0.9)
    assert len(values) == 5  # only the terminated expert episode
    np.testing.assert_allclose(values.g.numpy(), discounted_returns(trajs[0].rewards, 0.9), rtol=1e-6)
    prefixed = StateValues([_traj(6, "expert", True, seed=3, label_start=2)], discount=0.9)
    assert len(prefixed) == 4  # random prefix of 2 steps is not labelled
    np.testing.assert_allclose(prefixed.g.numpy(), discounted_returns(-0.01 * np.r_[np.ones(5), -100.0], 0.9)[2:],
                               rtol=1e-6)
    with pytest.raises(ValueError, match="expert"):
        StateValues([trajs[1]], 0.9)


def test_dynamics_training_learns_a_simple_linear_system(tmp_path):
    """z_{t+1} = z_t + e_a: a residual MLP should fit this nearly exactly."""
    rng = np.random.default_rng(0)
    shifts = np.eye(3, 4, dtype=np.float32)

    def make(n, seed):
        out = []
        for i in range(n):
            actions = rng.integers(0, 3, 10)
            z = [rng.normal(size=4).astype(np.float32)]
            for a in actions:
                z.append(z[-1] + shifts[a])
            out.append(Trajectory(np.stack(z), actions, np.zeros(10), i, seed + i, False, True, "random"))
        return out

    torch.manual_seed(0)
    model = MLPDynamics(4, 3, [32], predict_residual=True)
    writer = MetricsWriter(tmp_path / "m.jsonl")
    best = train_dynamics(model, make(40, 0), make(10, 1000), rollout_steps=2, epochs=60, batch_size=64,
                          learning_rate=3e-3, weight_decay=0.0, seed=0, writer=writer)
    # Predicting "no change" has per-dim MSE 1/4 here (one unit shift in one of 4 dims).
    # Require < 1% of that baseline: the model has learned the action effects.
    copy_baseline = 0.25
    assert best["val_loss"] < 0.01 * copy_baseline


def test_heads_training_runs_and_restores_best(tmp_path):
    trajs = [_traj(6, "expert", True, seed=s) for s in range(20)]
    trajs += [_traj(8, "random", False, seed=s) for s in range(20, 30)]
    writer = MetricsWriter(tmp_path / "m.jsonl")
    torch.manual_seed(0)
    result = train_heads(TerminationHead(4, 3, [16]), ValueHead(4, [16]), trajs, trajs, 0.99, 3, 32, 1e-3, 0, writer)
    assert np.isfinite(result["termination"]["val_loss"]) and np.isfinite(result["value"]["val_loss"])


def test_autoencoder_learns_sparse_images_instead_of_collapsing(tmp_path):
    """Regression test for the all-black collapse: mostly-black frames with one bright square."""
    from world_model.training.train_encoder import train_autoencoder

    rng = np.random.default_rng(0)

    def frames(n, seed):
        out = []
        for i in range(n):
            image = np.zeros((2, 16, 16, 3), dtype=np.uint8)
            r, c = rng.integers(0, 12, 2)
            image[:, r : r + 4, c : c + 4, 1] = 255
            out.append(Trajectory(image, np.zeros(1, dtype=np.int64), np.zeros(1), i, seed + i, False, True))
        return out

    torch.manual_seed(0)
    encoder = ConvEncoder((16, 16), [8, 16], latent_dim=8)
    best = train_autoencoder(encoder, [8, 16], frames(200, 0), frames(50, 1000), epochs=15, batch_size=32,
                             learning_rate=3e-3, seed=0, writer=MetricsWriter(tmp_path / "m.jsonl"))
    assert best["val_fvu"] < 0.5


def test_autoencoder_failure_is_loud(tmp_path):
    from world_model.training.train_encoder import train_autoencoder

    rng = np.random.default_rng(1)
    noise = [Trajectory(rng.integers(0, 255, (2, 16, 16, 3), dtype=np.uint8), np.zeros(1, dtype=np.int64),
                        np.zeros(1), i, i, False, True) for i in range(20)]
    with pytest.raises(RuntimeError, match="unusable"):
        train_autoencoder(ConvEncoder((16, 16), [8, 16], 4), [8, 16], noise[:10], noise[10:], epochs=1,
                          batch_size=8, learning_rate=1e-3, seed=0, writer=MetricsWriter(tmp_path / "m.jsonl"),
                          max_fraction_unexplained=0.5)
