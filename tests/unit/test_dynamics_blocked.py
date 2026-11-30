"""Blocked-forward weighting of dynamics training (docs/dynamics_blocked_spec.md)."""

import numpy as np
import torch

from world_model.data.trajectory import Trajectory
from world_model.models.dynamics import MLPDynamics
from world_model.training.train_dynamics import (
    BlockedFlagWindows, blocked_forward_steps, rollout_loss, train_dynamics, weighted_rollout_loss)
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import seed_everything

FORWARD = 2


def trajectory(seed: int = 0, steps: int = 12) -> Trajectory:
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, 3, steps)
    obs = [rng.normal(size=4).astype(np.float32)]
    for t, a in enumerate(actions):
        blocked = a == FORWARD and t % 3 == 0          # some forward moves are blocked: observation unchanged
        obs.append(obs[-1].copy() if blocked else rng.normal(size=4).astype(np.float32))
    return Trajectory(observations=np.stack(obs), actions=actions.astype(np.int64), rewards=np.zeros(steps),
                      episode_id=seed, env_seed=seed, terminated=False, truncated=True, behavior="random")


def test_blocked_steps_are_forward_with_unchanged_observation():
    t = trajectory()
    b = blocked_forward_steps(t, FORWARD)
    same = np.all(t.observations[1:] == t.observations[:-1], axis=1)
    assert np.array_equal(b, (t.actions == FORWARD) & same) and b.any()
    assert not b[t.actions != FORWARD].any()


def test_window_flags_align_with_unchanged_targets():
    t = trajectory()
    ds = BlockedFlagWindows([t], 1, 3, FORWARD)
    for i in range(len(ds)):
        item = ds[i]
        prev = torch.cat([item["context"][-1:], item["targets"][:-1]])
        for k in range(3):
            if item["blocked"][k]:
                assert item["actions"][k] == FORWARD and torch.equal(item["targets"][k], prev[k])
    assert ds.window_has_blocked().any()


def test_weighted_loss_reduces_to_mse_and_upweights_blocked_steps():
    torch.manual_seed(0)
    dyn = MLPDynamics(4, 3, [8], predict_residual=True)
    ds = BlockedFlagWindows([trajectory(s) for s in range(3)], 1, 3, FORWARD)
    batch = {k: torch.stack([ds[i][k] for i in range(len(ds))]) for k in ds[0]}
    assert torch.allclose(weighted_rollout_loss(dyn, batch, 1.0), rollout_loss(dyn, batch))
    w = weighted_rollout_loss(dyn, batch, 4.0)
    from world_model.models.dynamics import rollout_with_context
    pred = rollout_with_context(dyn, batch["context"], batch["past_actions"], batch["actions"])
    err = ((pred - batch["targets"]) ** 2).mean(-1)
    manual = (torch.where(batch["blocked"], 4.0, 1.0) * err).mean()
    assert torch.allclose(w, manual)


def test_variants_train_deterministically(tmp_path):
    data = [trajectory(s, 20) for s in range(6)]

    def run(window_w, step_w, tag):
        seed_everything(1)
        dyn = MLPDynamics(4, 3, [8], predict_residual=True)
        train_dynamics(dyn, data[:4], data[4:], 3, 3, 8, 1e-3, 0.0, 1, MetricsWriter(tmp_path / f"{tag}.jsonl"),
                       blocked_window_weight=window_w, blocked_step_weight=step_w, forward_action=FORWARD)
        return dyn.state_dict()

    for w, s in ((4.0, 1.0), (1.0, 4.0)):
        a, b = run(w, s, "a"), run(w, s, "b")
        assert all(torch.equal(a[k], b[k]) for k in a)
    base, v1 = run(1.0, 1.0, "base"), run(4.0, 1.0, "v1")
    assert not all(torch.equal(base[k], v1[k]) for k in base)
