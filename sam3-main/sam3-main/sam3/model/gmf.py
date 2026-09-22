"""RGB + DSM gated multimodal fusion for the SAM3 image encoder.

The module follows the AIRS fusion path::

    RGB(3) -> RGB feature ----┐
                              concat -> 1x1 conv -> dual attention -> F16
    DSM(1) -> DSM feature ----┘

The internal fused representation has 16 channels (``F16``).  A final
projection maps it back to three channels so the original SAM3 ViT patch
embedding and its pretrained checkpoint remain usable.
"""

from __future__ import annotations

import torch
from torch import nn


class ChannelSpatialAttention(nn.Module):
    """CBAM-style channel attention followed by spatial attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=(2, 3), keepdim=True)
        max_value = x.amax(dim=(2, 3), keepdim=True)
        channel_gate = torch.sigmoid(self.channel_mlp(avg) + self.channel_mlp(max_value))
        x = x * channel_gate

        spatial_input = torch.cat(
            [x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1
        )
        spatial_gate = torch.sigmoid(self.spatial(spatial_input))
        return x * spatial_gate


class GMF(nn.Module):
    """Fuse RGB and DSM before the SAM3 ViT patch embedding.

    ``fusion_channels=16`` is the F16 representation requested by the AIRS
    design.  The output remains three-channel by default for compatibility
    with the original SAM3 ViT and its RGB checkpoint.
    """

    def __init__(
        self,
        rgb_channels: int = 3,
        dsm_channels: int = 1,
        fusion_channels: int = 16,
        output_channels: int = 3,
    ) -> None:
        super().__init__()
        if rgb_channels != 3 or dsm_channels != 1:
            raise ValueError("AIRS GMF expects RGB=3 channels and DSM=1 channel")
        if fusion_channels < 2:
            raise ValueError("fusion_channels must be at least 2")

        groups = 4 if fusion_channels % 4 == 0 else 1
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(rgb_channels, fusion_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
        )
        self.dsm_encoder = nn.Sequential(
            nn.Conv2d(dsm_channels, fusion_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * fusion_channels, fusion_channels, kernel_size=1),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
        )
        self.attention = ChannelSpatialAttention(fusion_channels)
        self.output = nn.Conv2d(fusion_channels, output_channels, kernel_size=1)

        # Start as an RGB-preserving adapter.  This makes loading a pretrained
        # SAM3 checkpoint stable while the new fusion weights learn.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, rgb: torch.Tensor, dsm: torch.Tensor | None) -> torch.Tensor:
        if dsm is None:
            return rgb
        if rgb.ndim != 4 or dsm.ndim != 4:
            raise ValueError(
                f"GMF expects RGB and DSM as [B,C,H,W], got {tuple(rgb.shape)} and {tuple(dsm.shape)}"
            )
        if rgb.shape[1] != 3 or dsm.shape[1] != 1:
            raise ValueError(
                f"GMF expects RGB=3 and DSM=1 channels, got {rgb.shape[1]} and {dsm.shape[1]}"
            )
        if rgb.shape[0] != dsm.shape[0] or rgb.shape[-2:] != dsm.shape[-2:]:
            raise ValueError(
                "RGB and DSM must have matching batch and spatial dimensions, "
                f"got RGB={tuple(rgb.shape)} and DSM={tuple(dsm.shape)}"
            )

        dsm = dsm.to(device=rgb.device, dtype=rgb.dtype)
        rgb_feature = self.rgb_encoder(rgb)
        dsm_feature = self.dsm_encoder(dsm)
        fused_f16 = self.attention(self.fuse(torch.cat([rgb_feature, dsm_feature], dim=1)))
        return rgb + self.output(fused_f16)
