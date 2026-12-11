"""RGB-DSM Feature Fusion (RDFF) for the SAM3 image encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    # Keep at least two channels per group so 1x1 low-resolution features
    # remain valid for a batch size of one.
    for groups in range(min(maximum, max(channels // 2, 1)), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Sequential):
    """Stride-controlled convolution block used by each modality pyramid."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )


class ModalityPyramid(nn.Module):
    """Extract features at 1/4, 1/8, 1/16, and 1/32 input resolution."""

    def __init__(self, in_channels: int, channels: int) -> None:
        super().__init__()
        self.stage_half = ConvBlock(in_channels, channels, stride=2)
        self.scales = nn.ModuleList(
            ConvBlock(channels, channels, stride=2) for _ in range(4)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stage_half(x)
        outputs = []
        for block in self.scales:
            x = block(x)
            outputs.append(x)
        return outputs


class ChannelSpatialAttention(nn.Module):
    """CBAM-style channel and spatial attention used independently per scale."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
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
        maximum = x.amax(dim=(2, 3), keepdim=True)
        channel_gate = torch.sigmoid(self.channel_mlp(avg) + self.channel_mlp(maximum))
        spatial_input = torch.cat(
            [x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1
        )
        spatial_gate = torch.sigmoid(self.spatial(spatial_input))
        joint_gate = channel_gate * spatial_gate
        return x + x * joint_gate


class RDFF(nn.Module):
    """Fuse RGB and DSM at four scales, then adapt the result to SAM3 RGB input.

    The paper concatenates the four refined scale features before the image
    encoder. SAM3's pretrained PatchEmbed accepts RGB, so this implementation
    aligns the four features at the 1/4 scale, concatenates and fuses them,
    then projects a zero-initialized residual back to RGB. This preserves the
    original checkpoint interface while keeping all four scales trainable.
    """

    SCALE_FACTORS = (4, 8, 16, 32)

    def __init__(
        self,
        rgb_channels: int = 3,
        dsm_channels: int = 1,
        fusion_channels: int = 32,
        output_channels: int = 3,
    ) -> None:
        super().__init__()
        if rgb_channels != 3 or dsm_channels != 1 or output_channels != 3:
            raise ValueError("RDFF uses RGB=3, DSM=1, and a SAM3-compatible RGB output")
        if fusion_channels < 4:
            raise ValueError("fusion_channels must be at least 4")

        self.rgb_pyramid = ModalityPyramid(rgb_channels, fusion_channels)
        self.dsm_pyramid = ModalityPyramid(dsm_channels, fusion_channels)
        groups = _group_count(fusion_channels)
        self.scale_fusions = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(2 * fusion_channels, fusion_channels, kernel_size=1, bias=False),
                nn.GroupNorm(groups, fusion_channels),
                nn.GELU(),
            )
            for _ in self.SCALE_FACTORS
        )
        self.scale_attention = nn.ModuleList(
            ChannelSpatialAttention(fusion_channels) for _ in self.SCALE_FACTORS
        )
        self.multiscale_fusion = nn.Sequential(
            nn.Conv2d(4 * fusion_channels, fusion_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
        )
        self.sam3_projection = nn.Conv2d(fusion_channels, output_channels, kernel_size=1)
        nn.init.zeros_(self.sam3_projection.weight)
        nn.init.zeros_(self.sam3_projection.bias)

    def forward(self, rgb: torch.Tensor, dsm: torch.Tensor | None) -> torch.Tensor:
        if dsm is None:
            return rgb
        if rgb.ndim != 4 or dsm.ndim != 4:
            raise ValueError(
                f"RDFF expects RGB and DSM as [B,C,H,W], got {tuple(rgb.shape)} and {tuple(dsm.shape)}"
            )
        if rgb.shape[1] != 3 or dsm.shape[1] != 1:
            raise ValueError(f"RDFF expects RGB=3 and DSM=1 channels, got {rgb.shape[1]} and {dsm.shape[1]}")
        if rgb.shape[0] != dsm.shape[0] or rgb.shape[-2:] != dsm.shape[-2:]:
            raise ValueError("RGB and DSM must have matching batch and spatial dimensions")

        dsm = dsm.to(device=rgb.device, dtype=rgb.dtype)
        rgb_scales = self.rgb_pyramid(rgb)
        dsm_scales = self.dsm_pyramid(dsm)
        refined = []
        for rgb_feature, dsm_feature, fusion, attention in zip(
            rgb_scales, dsm_scales, self.scale_fusions, self.scale_attention
        ):
            fused = fusion(torch.cat([rgb_feature, dsm_feature], dim=1))
            refined.append(attention(fused))

        target_size = refined[0].shape[-2:]
        aligned = [
            feature
            if feature.shape[-2:] == target_size
            else F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            for feature in refined
        ]
        multiscale = self.multiscale_fusion(torch.cat(aligned, dim=1))
        residual = self.sam3_projection(multiscale)
        residual = F.interpolate(
            residual, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        return rgb + residual.to(dtype=rgb.dtype)


# Backwards-compatible import name for older AIRS scripts.
GMF = RDFF
