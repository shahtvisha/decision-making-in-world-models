"""Autoencoder pretraining of the conv encoder, followed by feature caching."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model.data.trajectory import Trajectory
from world_model.models.encoder import ConvDecoder, ConvEncoder
from world_model.training.loop import fit, make_loader
from world_model.utils.logging import MetricsWriter


class FrameDataset(Dataset):
    """Every observation of every trajectory, as {"images": (H, W, C) uint8}."""

    def __init__(self, trajectories: Sequence[Trajectory]) -> None:
        self.frames = np.concatenate([t.observations for t in trajectories])

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"images": torch.from_numpy(self.frames[i])}


def train_autoencoder(
    encoder: ConvEncoder,
    channels: Sequence[int],
    train: Sequence[Trajectory],
    val: Sequence[Trajectory],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    writer: MetricsWriter,
    max_fraction_unexplained: float = 0.9,
) -> dict[str, float]:
    """Fit encoder + decoder on the residual from the mean training image, then
    set the feature standardization from train-split latents.

    Returns the best validation metrics, including `val_fvu`: the validation
    MSE divided by the MSE of predicting the mean image (the fraction of pixel
    variance unexplained).

    Raises:
        RuntimeError: if `val_fvu > max_fraction_unexplained`. The encoder
        then explains almost nothing (e.g. a collapsed decoder), and every
        downstream result would be meaningless.
    """
    decoder = ConvDecoder(encoder, channels)
    model = torch.nn.ModuleDict({"encoder": encoder, "decoder": decoder})
    train_frames = FrameDataset(train).frames
    mean_image = torch.as_tensor(train_frames.mean(axis=0) / 255.0, dtype=torch.float32).permute(2, 0, 1)

    def loss_fn(batch):
        images = batch["images"]
        target = images.permute(0, 3, 1, 2).float() / 255.0 - mean_image
        return torch.nn.functional.mse_loss(decoder(encoder.raw_features(images)), target)

    best = fit(
        model, loss_fn,
        make_loader(FrameDataset(train), batch_size, shuffle=True, seed=seed),
        make_loader(FrameDataset(val), batch_size, shuffle=False, seed=seed),
        epochs, learning_rate, writer, tag="encoder",
    )
    val_frames = FrameDataset(val).frames.astype(np.float32) / 255.0
    mean_image_mse = float(((val_frames - mean_image.permute(1, 2, 0).numpy()) ** 2).mean())
    best["val_fvu"] = best["val_loss"] / mean_image_mse
    writer.write({"stage": "encoder", "val_mean_image_mse": mean_image_mse, "val_fvu": best["val_fvu"]})
    if best["val_fvu"] > max_fraction_unexplained:
        raise RuntimeError(
            f"autoencoder explains only {1 - best['val_fvu']:.1%} of pixel variance (FVU {best['val_fvu']:.3f}); "
            "the representation is unusable. Check training before running downstream stages."
        )
    raw = encode_frames(encoder, train_frames, batch_size, standardized=False)
    encoder.set_standardization(torch.as_tensor(raw.mean(axis=0)), torch.as_tensor(raw.std(axis=0)))
    return best


def encode_frames(encoder: ConvEncoder, frames: np.ndarray, batch_size: int, standardized: bool = True) -> np.ndarray:
    """(N, H, W, C) uint8 -> (N, D) float32 features, in eval mode without gradients."""
    encoder.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(frames), batch_size):
            batch = torch.from_numpy(frames[start : start + batch_size])
            features = encoder(batch) if standardized else encoder.raw_features(batch)
            outputs.append(features.numpy())
    return np.concatenate(outputs).astype(np.float32)


def encode_trajectories(encoder: ConvEncoder, trajectories: Sequence[Trajectory], batch_size: int) -> list[Trajectory]:
    """Same trajectories with observations replaced by standardized features (T+1, D)."""
    return [
        Trajectory(
            observations=encode_frames(encoder, t.observations, batch_size),
            actions=t.actions, rewards=t.rewards, episode_id=t.episode_id, env_seed=t.env_seed,
            terminated=t.terminated, truncated=t.truncated, behavior=t.behavior,
        )
        for t in trajectories
    ]
