"""Visual encoder phi: z_t = phi(o_t).

Contract every encoder module must satisfy
------------------------------------------
- `forward(images)` takes raw observations `(B, H, W, C) uint8` and does its
  own preprocessing, so preprocessing cannot drift between training, planning,
  and evaluation.
- It returns `(B, *feature_shape) float32`, where `feature_shape` is an
  attribute of the module, e.g. `(D,)` for a CLS-style vector or `(N, E)` for
  patch tokens.
- The encoder is independent of the dynamics model. For the initial
  baseline it is frozen (see `freeze_module` and `WorldModel`).

Implemented: `ConvEncoder`, a small CNN trained as an autoencoder (with
`ConvDecoder`, which reconstructs the residual from the mean training image)
and then frozen. Reconstruction is the training signal
because a latent-prediction loss alone admits the collapsed solution
z = const. Its outputs are standardized with train-split statistics, so
feature MSE is in units of per-dimension standard deviation.

Not yet implemented: the DINOv2 encoder. These choices are open and must be
recorded in research_log.md before implementing it:
  * model variant (ViT-S/B/L/g) and the source of the weights;
  * representation: CLS token vs. patch tokens (DINO-WM uses patch tokens,
    Zhou et al. 2025, Sec. 3.1.1), and which layer;
  * input resolution. DINOv2 uses 14-pixel patches, and MiniGrid's RGB
    rendering is tile_size x grid_size pixels, so resizing changes how cells
    map to patches;
  * normalization constants.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from world_model.utils.config import require


def preprocess_images(images: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """Convert raw observations to normalized float images.

    Args:
        images: (B, H, W, C) uint8, values in [0, 255].
        mean, std: per-channel constants, length C, applied after scaling to [0, 1].

    Returns:
        (B, C, H, W) float32, equal to (images / 255 - mean) / std.

    Resizing is intentionally not done here, because the target resolution
    has not been decided.
    """
    if images.dtype != torch.uint8:
        raise TypeError(f"expected uint8 images, got {images.dtype}")
    if images.ndim != 4:
        raise ValueError(f"expected (B, H, W, C) images, got shape {tuple(images.shape)}")
    channels = images.shape[-1]
    if len(mean) != channels or len(std) != channels:
        raise ValueError(f"mean/std need {channels} entries, got {len(mean)}/{len(std)}")
    if any(s <= 0 for s in std):
        raise ValueError(f"std must be positive, got {list(std)}")
    x = images.permute(0, 3, 1, 2).to(torch.float32) / 255.0
    mean_t = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    return (x - mean_t) / std_t


def freeze_module(module: nn.Module) -> nn.Module:
    """Disable gradients and switch to eval mode (in place). Returns `module`."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module.eval()


class ConvEncoder(nn.Module):
    """phi: (B, H, W, 3) uint8 -> (B, latent_dim) standardized features.

    Stride-2 4x4 convolutions halve the resolution exactly, so H and W must
    be divisible by 2 ** len(channels).
    """

    def __init__(self, image_size: tuple[int, int], channels: Sequence[int], latent_dim: int) -> None:
        super().__init__()
        height, width = image_size
        factor = 2 ** len(channels)
        if height % factor or width % factor:
            raise ValueError(f"image size {image_size} not divisible by {factor}")
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            layers += [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1), nn.ReLU()]
            in_channels = out_channels
        self.conv = nn.Sequential(*layers)
        self.grid_shape = (in_channels, height // factor, width // factor)
        self.fc = nn.Linear(in_channels * (height // factor) * (width // factor), latent_dim)
        self.image_size = (height, width)
        self.feature_shape = (latent_dim,)
        self.register_buffer("feature_mean", torch.zeros(latent_dim))
        self.register_buffer("feature_std", torch.ones(latent_dim))

    def raw_features(self, images: torch.Tensor) -> torch.Tensor:
        """Unstandardized latent (used during autoencoder training)."""
        if tuple(images.shape[1:3]) != self.image_size:
            raise ValueError(f"expected images of size {self.image_size}, got {tuple(images.shape[1:3])}")
        x = preprocess_images(images, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])  # scale to [0, 1]
        return self.fc(self.conv(x).flatten(start_dim=1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (self.raw_features(images) - self.feature_mean) / self.feature_std

    def set_standardization(self, mean: torch.Tensor, std: torch.Tensor, min_std: float = 1e-6) -> None:
        """Fix the feature standardization (train-split statistics). Dims with
        std below `min_std` keep std = min_std rather than dividing by ~0."""
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std.clamp_min(min_std))


class ConvDecoder(nn.Module):
    """Mirror of ConvEncoder: (B, latent_dim) raw latent -> (B, 3, H, W) pixel *residual*.

    It predicts x - mean_image with a linear output, without a sigmoid.
    Egocentric frames are mostly black, and a sigmoid decoder trained on raw
    pixels collapsed to an all-black output (2026-11-28 smoke run: validation
    MSE equal to that of predicting zeros). With residual targets, the
    mean-image baseline is the zero output instead of an attractor.
    """

    def __init__(self, encoder: ConvEncoder, channels: Sequence[int]) -> None:
        super().__init__()
        self.grid_shape = encoder.grid_shape
        self.fc = nn.Linear(encoder.feature_shape[0], int(torch.tensor(self.grid_shape).prod()))
        layers: list[nn.Module] = []
        reversed_channels = list(channels)[::-1] + [3]
        for i in range(len(channels)):
            layers.append(nn.ConvTranspose2d(reversed_channels[i], reversed_channels[i + 1], 4, stride=2, padding=1))
            if i < len(channels) - 1:
                layers.append(nn.ReLU())
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv(self.fc(z).view(-1, *self.grid_shape))


def build_encoder(config: dict[str, Any], image_size: tuple[int, int]) -> nn.Module:
    """Construct the encoder named by `encoder.name`.

    Raises NotImplementedError for DINOv2 until its open choices (see the
    module docstring) are decided.
    """
    name = require(config, "encoder.name")
    if name == "conv_ae":
        return ConvEncoder(image_size, require(config, "encoder.channels"), int(require(config, "encoder.latent_dim")))
    if name == "dinov2":
        raise NotImplementedError(
            "DINOv2 encoder not implemented yet: variant, representation (CLS vs patch tokens), "
            "resolution, and weight source are undecided. See research_log.md."
        )
    raise ValueError(f"unknown encoder.name {name!r}")
