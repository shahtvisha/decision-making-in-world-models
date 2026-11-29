import pytest
import torch
from torch import nn

from world_model.models.dynamics import MLPDynamics, build_dynamics, rollout
from world_model.models.encoder import build_encoder, preprocess_images
from world_model.models.world_model import WorldModel


def test_preprocess_images_layout_and_values():
    images = torch.tensor([[[[0, 255, 51]]]], dtype=torch.uint8)  # (B=1, H=1, W=1, C=3)
    out = preprocess_images(images, mean=[0.0, 0.5, 0.0], std=[1.0, 0.5, 0.2])
    assert out.shape == (1, 3, 1, 1) and out.dtype == torch.float32
    torch.testing.assert_close(out.flatten(), torch.tensor([0.0, 1.0, 1.0]))


def test_preprocess_images_rejects_bad_input():
    with pytest.raises(TypeError):
        preprocess_images(torch.zeros(1, 2, 2, 3), [0, 0, 0], [1, 1, 1])
    with pytest.raises(ValueError):
        preprocess_images(torch.zeros(1, 2, 2, 3, dtype=torch.uint8), [0, 0], [1, 1])


def test_dinov2_encoder_is_explicitly_unimplemented():
    with pytest.raises(NotImplementedError):
        build_encoder({"encoder": {"name": "dinov2"}}, image_size=(56, 56))


@pytest.mark.parametrize("residual", [True, False])
def test_mlp_dynamics_shapes(residual):
    model = MLPDynamics(feature_dim=5, num_actions=3, hidden_dims=[8], predict_residual=residual)
    out = model(torch.randn(4, 5), torch.tensor([0, 1, 2, 0]))
    assert out.shape == (4, 5)


def test_residual_dynamics_with_zero_output_is_identity():
    model = MLPDynamics(feature_dim=3, num_actions=2, hidden_dims=[], predict_residual=True)
    nn.init.zeros_(model.net[-1].weight)
    nn.init.zeros_(model.net[-1].bias)
    z = torch.randn(2, 3)
    torch.testing.assert_close(model(z, torch.tensor([0, 1])), z)


def test_mlp_dynamics_validates_inputs():
    model = MLPDynamics(feature_dim=3, num_actions=2, hidden_dims=[4], predict_residual=False)
    with pytest.raises(ValueError):
        model(torch.randn(2, 4), torch.tensor([0, 1]))  # wrong feature dim
    with pytest.raises(ValueError):
        model(torch.randn(2, 3), torch.tensor([0, 2]))  # action out of range
    with pytest.raises(TypeError):
        model(torch.randn(2, 3), torch.tensor([0.0, 1.0]))  # float actions


def test_rollout_matches_manual_autoregressive_loop_and_propagates_gradients():
    torch.manual_seed(0)
    model = MLPDynamics(feature_dim=4, num_actions=3, hidden_dims=[6], predict_residual=True)
    z0 = torch.randn(2, 4)
    actions = torch.tensor([[0, 2, 1], [1, 1, 0]])
    predicted = rollout(model, z0, actions)
    assert predicted.shape == (2, 3, 4)
    z = z0
    for k in range(3):
        z = model(z, actions[:, k])
        torch.testing.assert_close(predicted[:, k], z)
    predicted[:, -1].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_rollout_rejects_empty_or_mismatched_actions():
    model = MLPDynamics(feature_dim=2, num_actions=2, hidden_dims=[], predict_residual=False)
    with pytest.raises(ValueError):
        rollout(model, torch.randn(2, 2), torch.zeros(2, 0, dtype=torch.int64))
    with pytest.raises(ValueError):
        rollout(model, torch.randn(2, 2), torch.zeros(3, 1, dtype=torch.int64))


def test_build_dynamics_requires_explicit_settings():
    config = {"dynamics": {"name": "mlp", "hidden_dims": [8], "predict_residual": None}}
    with pytest.raises(ValueError, match="predict_residual"):
        build_dynamics(config, feature_dim=3, num_actions=2)


class _DropoutEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 3)
        self.dropout = nn.Dropout(0.5)
        self.feature_shape = (3,)

    def forward(self, images):
        return self.dropout(self.linear(images.flatten(start_dim=1).float()))


def test_world_model_keeps_frozen_encoder_frozen_in_train_mode():
    dynamics = MLPDynamics(feature_dim=3, num_actions=2, hidden_dims=[], predict_residual=True)
    world_model = WorldModel(_DropoutEncoder(), dynamics, freeze_encoder=True).train()
    assert not world_model.encoder.training and world_model.dynamics.training
    assert not any(p.requires_grad for p in world_model.encoder.parameters())
    images = torch.randint(0, 255, (2, 2, 2, 1), dtype=torch.uint8)
    z = world_model.encode(images)
    torch.testing.assert_close(z, world_model.encode(images))  # dropout inactive: deterministic
    assert not z.requires_grad
    assert world_model.predict(z, torch.tensor([[0, 1], [1, 1]])).shape == (2, 2, 3)


def test_history_dynamics_rollout_matches_manual_loop_and_padding():
    from world_model.models.dynamics import HistoryMLPDynamics, onehot_with_padding, rollout_with_context

    torch.manual_seed(0)
    model = HistoryMLPDynamics(feature_dim=3, num_actions=3, history_length=4, hidden_dims=[8], predict_residual=True)
    context = torch.randn(2, 4, 3)
    past = torch.tensor([[-1, -1, 2], [0, 1, 2]])
    actions = torch.tensor([[0, 1], [2, 2]])
    predicted = rollout_with_context(model, context, past, actions)
    z1 = model(context, past, actions[:, 0])
    z2 = model(torch.cat([context[:, 1:], z1[:, None]], 1), torch.cat([past[:, 1:], actions[:, :1]], 1), actions[:, 1])
    torch.testing.assert_close(predicted, torch.stack([z1, z2], 1))
    torch.testing.assert_close(onehot_with_padding(torch.tensor([-1, 1]), 3, torch.float32),
                               torch.tensor([[0.0, 0, 0], [0, 1, 0]]))


def test_history_model_capacity_is_matched_to_current_frame_model():
    from world_model.models.dynamics import build_dynamics, count_parameters

    base = {"name": "mlp", "hidden_dims": [256, 256], "predict_residual": True, "match_capacity": True}
    current = build_dynamics({"dynamics": {**base, "history_length": 1}}, 64, 3)
    history = build_dynamics({"dynamics": {**base, "history_length": 4}}, 64, 3)
    assert abs(count_parameters(history) - count_parameters(current)) / count_parameters(current) < 0.01


def test_context_windows_are_identical_sample_sets_for_k1_and_k4():
    import numpy as np

    from world_model.data.dataset import ContextWindowDataset
    from world_model.data.trajectory import Trajectory

    obs = np.arange(6 * 2, dtype=np.float32).reshape(6, 2)
    traj = Trajectory(obs, np.array([0, 1, 2, 0, 1]), np.zeros(5), 0, 0, False, True)
    k1, k4 = ContextWindowDataset([traj], 1, 2), ContextWindowDataset([traj], 4, 2)
    assert len(k1) == len(k4) == 4
    item = k4[1]  # t = 1: context o_{-2..1} -> [o0, o0, o0, o1], past a_{-2..0} -> [-1, -1, 0]
    np.testing.assert_array_equal(item["context"].numpy(), obs[[0, 0, 0, 1]])
    assert item["past_actions"].tolist() == [-1, -1, 0]
    np.testing.assert_array_equal(item["targets"].numpy(), obs[[2, 3]])
    np.testing.assert_array_equal(k1[1]["targets"].numpy(), item["targets"].numpy())
