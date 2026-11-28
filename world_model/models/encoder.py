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


def build_encoder(config: dict[str, Any]) -> nn.Module:
    """Construct the encoder named by `encoder.name`.

    Raises NotImplementedError for DINOv2 until its open choices (see the
    module docstring) are decided.
    """
    name = require(config, "encoder.name")
    if name == "dinov2":
        raise NotImplementedError(
            "DINOv2 encoder not implemented yet: variant, representation (CLS vs patch tokens), "
            "resolution, and weight source are undecided. See research_log.md."
        )
    raise ValueError(f"unknown encoder.name {name!r}")
