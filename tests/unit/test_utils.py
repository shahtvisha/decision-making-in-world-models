import numpy as np
import torch

from world_model.models.dynamics import MLPDynamics
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.logging import MetricsWriter, read_metrics
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def test_seed_everything_makes_global_rngs_reproducible():
    seed_everything(123)
    first = (np.random.rand(3), torch.rand(3))  # noqa: NPY002 -- testing the global RNG
    seed_everything(123)
    second = (np.random.rand(3), torch.rand(3))  # noqa: NPY002
    np.testing.assert_array_equal(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])


def test_run_metadata_has_traceability_fields():
    metadata = collect_run_metadata(["prog", "--flag"])
    assert metadata["command"] == ["prog", "--flag"]
    assert {"commit", "dirty"} <= set(metadata["git"])
    assert "torch" in metadata["packages"]


def test_checkpoint_roundtrip(tmp_path):
    model = MLPDynamics(feature_dim=3, num_actions=2, hidden_dims=[4], predict_residual=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "ckpt" / "step_5.pt"
    save_checkpoint(path, model, step=5, config={"a": {"b": 1}}, metadata={"seed": 0}, optimizer=optimizer)
    payload = load_checkpoint(path)
    restored = MLPDynamics(feature_dim=3, num_actions=2, hidden_dims=[4], predict_residual=True)
    restored.load_state_dict(payload["model"])
    for p, q in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(p, q)
    assert payload["step"] == 5 and payload["config"] == {"a": {"b": 1}}
    assert not path.with_suffix(".pt.tmp").exists()


def test_metrics_writer_preserves_nan(tmp_path):
    writer = MetricsWriter(tmp_path / "metrics.jsonl")
    writer.write({"step": 1, "kendall": float("nan")})
    writer.write({"step": 2, "kendall": 0.5})
    records = read_metrics(tmp_path / "metrics.jsonl")
    assert np.isnan(records[0]["kendall"]) and records[1]["kendall"] == 0.5
