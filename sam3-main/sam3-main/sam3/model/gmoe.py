"""Gated mixture of convolutional experts for SAM3 image features."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GMoEExpert(nn.Module):
    """One spatial expert with a C -> C/r -> C bottleneck."""

    def __init__(self, channels: int, reduction: int, dilation: int):
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                hidden_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GMoERouter(nn.Module):
    """Route using only aligned Block 11 and Block 32 features."""

    def __init__(self, channels: int, num_experts: int = 3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(channels * 2, num_experts)

    def forward(self, f_low: torch.Tensor, f_high: torch.Tensor) -> torch.Tensor:
        if f_low.shape != f_high.shape:
            raise ValueError(
                "GMoE router inputs must have the same shape after alignment, "
                f"got F_low={tuple(f_low.shape)} and F_high={tuple(f_high.shape)}"
            )
        pooled = self.pool(torch.cat([f_low, f_high], dim=1)).flatten(1)
        return torch.softmax(self.proj(pooled), dim=-1)


class GMoE(nn.Module):
    """A single residual G-MoE applied after the SAM3 image encoder.

    The router intentionally consumes only F_low (Block 11) and F_high
    (Block 32). Variance and frequency features are not used.
    """

    def __init__(
        self,
        feature_channels: int,
        context_channels: int,
        reductions=(8, 4, 2),
        dilations=(1, 2, 3),
    ):
        super().__init__()
        if len(reductions) != 3 or len(dilations) != 3:
            raise ValueError("GMoE requires exactly three experts")
        self.low_proj = nn.Conv2d(context_channels, feature_channels, kernel_size=1)
        self.high_proj = nn.Conv2d(context_channels, feature_channels, kernel_size=1)
        self.router = GMoERouter(feature_channels, num_experts=3)
        self.experts = nn.ModuleList(
            GMoEExpert(feature_channels, reduction, dilation)
            for reduction, dilation in zip(reductions, dilations)
        )

    def forward(
        self,
        feature: torch.Tensor,
        f_low: torch.Tensor,
        f_high: torch.Tensor,
    ) -> torch.Tensor:
        if feature.ndim != 4:
            raise ValueError(f"feature must be [B,C,H,W], got {tuple(feature.shape)}")
        if f_low.ndim != 4 or f_high.ndim != 4:
            raise ValueError("F_low and F_high must be [B,C,H,W] tensors")
        if feature.shape[0] != f_low.shape[0] or feature.shape[0] != f_high.shape[0]:
            raise ValueError("feature, F_low, and F_high must have the same batch size")

        target_size = feature.shape[-2:]
        if f_low.shape[-2:] != target_size:
            f_low = F.interpolate(
                f_low, size=target_size, mode="bilinear", align_corners=False
            )
        if f_high.shape[-2:] != target_size:
            f_high = F.interpolate(
                f_high, size=target_size, mode="bilinear", align_corners=False
            )
        f_low = self.low_proj(f_low)
        f_high = self.high_proj(f_high)

        route_weights = self.router(f_low, f_high)
        expert_outputs = torch.stack([expert(feature) for expert in self.experts], dim=1)
        fused = (expert_outputs * route_weights[:, :, None, None, None]).sum(dim=1)
        return feature + fused
