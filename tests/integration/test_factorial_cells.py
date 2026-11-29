"""Factorial diagnostics: the exact-value decoder, and that a fully exact cell recovers the oracle."""

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("minigrid")

from world_model.envs.minigrid import MiniGridSim, TaskReward  # noqa: E402
from world_model.evaluation.planning_experiment import (  # noqa: E402
    ExactValueFromLatent,
    LayoutCache,
    PerfectDynamicsAgent,
    StepProbe,
)
from world_model.evaluation.rollout import run_episode  # noqa: E402
from world_model.planning.mpc import enumerate_action_sequences  # noqa: E402

CONFIG = {
    "task": {"goal_reward": 1.0, "step_cost": 0.01, "discount": 0.99},
    "evaluation": {"ranking_atol": 1e-9},
    "environment": {"observation_mode": "topdown"},
}


def test_exact_value_averages_over_aliased_latents():
    latents = torch.tensor([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])  # poses 0 and 1 look identical
    decoder = ExactValueFromLatent(latents, np.array([1.0, 3.0, 10.0]))
    out = decoder(torch.tensor([[0.1, -0.1], [4.0, 4.5]]))
    torch.testing.assert_close(out, torch.tensor([2.0, 10.0]))


class RandomProjectionEncoder(nn.Module):
    """Injective-in-practice fixed linear map of pixels (distinct top-down images -> distinct latents)."""

    def __init__(self, pixels: int) -> None:
        super().__init__()
        self.proj = torch.randn(pixels, 32, generator=torch.Generator().manual_seed(0))

    def forward(self, images):
        return images.flatten(1).float() @ self.proj / 255.0


def test_fully_exact_cell_recovers_the_oracle():
    """Perfect dynamics + exact V* + exact termination => Q*-optimal action every step, even at H = 1."""
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "topdown", 8, TaskReward(1.0, 0.01), randomize_start=True)
    cache = LayoutCache(RandomProjectionEncoder(72 * 72 * 3), discount=0.99)

    class ExactTermination(nn.Module):
        def forward(self, z, actions):
            graph, latents = cache.get(sim)
            pose = torch.cdist(z, latents).argmin(dim=1)
            return torch.where(torch.as_tensor(graph.terminal)[pose, actions], 50.0, -50.0)

    for horizon in (1, 3):
        agent = PerfectDynamicsAgent(CONFIG, ExactTermination(), None,
                                     enumerate_action_sequences([0, 1, 2], horizon, 100), sim, cache)
        for seed in range(6):
            record = run_episode(sim, agent, seed, 60, step_metrics=StepProbe(CONFIG, cache))
            assert record.success
            assert max(m["regret"] for m in record.step_metrics) == pytest.approx(0.0, abs=1e-12)
