"""Detail-Enhanced Low-Rank Adaptation (DELRA) for SAM3 Q/K/V projections."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class LowRankUpdate(nn.Module):
    """LoRA update BAx with Kaiming A and zero-initialized B."""

    def __init__(self, channels: int, rank: int) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.A = nn.Parameter(torch.empty(rank, channels))
        self.B = nn.Parameter(torch.zeros(channels, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B)


class DetailConv(nn.Module):
    """Depthwise-separable 3x3/9x9 spatial update with a residual connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.norm3 = nn.GroupNorm(_groups(channels), channels)
        self.conv9 = nn.Conv2d(
            channels, channels, kernel_size=9, padding=4, groups=channels, bias=False
        )
        self.norm9 = nn.GroupNorm(_groups(channels), channels)
        # Pointwise channel mixing is the channel-wise part of depthwise-separable
        # convolution. Zero initialization keeps the pretrained path unchanged.
        self.channel_mix = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.channel_mix.weight)
        nn.init.zeros_(self.channel_mix.bias)

    def _spatial_input(
        self, x: torch.Tensor, cls_token: bool
    ) -> tuple[torch.Tensor, tuple[str, int, int, int, int]]:
        if x.ndim == 4:
            batch, height, width, channels = x.shape
            return x.permute(0, 3, 1, 2), ("nhwc", batch, height, width, channels)
        if x.ndim != 3:
            raise ValueError(f"DELRA expects [B,H,W,C] or [B,L,C], got {tuple(x.shape)}")
        batch, length, channels = x.shape
        start = 1 if cls_token else 0
        patch_length = length - start
        side = math.isqrt(patch_length)
        if side * side != patch_length:
            raise ValueError(
                "Detail Conv requires a square token grid after any class token; "
                f"got sequence length {length}"
            )
        patches = x[:, start:, :]
        spatial = patches.transpose(1, 2).reshape(batch, channels, side, side)
        return spatial, ("tokens", batch, side, side, start)

    @staticmethod
    def _restore(
        x: torch.Tensor, layout: tuple[str, int, int, int, int], reference: torch.Tensor
    ) -> torch.Tensor:
        kind, batch, height, width, trailing = layout
        if kind == "nhwc":
            return x.permute(0, 2, 3, 1)
        patches = x.flatten(2).transpose(1, 2)
        if trailing:
            cls_update = reference.new_zeros((batch, trailing, reference.shape[-1]))
            patches = torch.cat([cls_update, patches], dim=1)
        return patches

    def forward(self, x: torch.Tensor, cls_token: bool = False) -> torch.Tensor:
        spatial, layout = self._spatial_input(x, cls_token)
        detail = self.norm3(F.relu(self.conv3(spatial)))
        detail = spatial + detail
        detail = self.norm9(F.relu(self.conv9(detail)))
        detail = self.channel_mix(detail)
        return self._restore(detail, layout, x)

    def reset_output(self) -> None:
        nn.init.zeros_(self.channel_mix.weight)
        nn.init.zeros_(self.channel_mix.bias)


class DELRA(nn.Module):
    """Paper DELRA: LoRA on Q/V and a Detail Conv update on Q/K/V."""

    def __init__(self, channels: int, rank: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if rank < 0:
            raise ValueError("rank must be non-negative")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.channels = channels
        self.rank = rank
        self.lora_q = LowRankUpdate(channels, rank) if rank else None
        self.lora_v = LowRankUpdate(channels, rank) if rank else None
        self.detail_q = DetailConv(channels)
        self.detail_k = DetailConv(channels)
        self.detail_v = DetailConv(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, cls_token: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta_q = self.detail_q(x, cls_token=cls_token)
        delta_k = self.detail_k(x, cls_token=cls_token)
        delta_v = self.detail_v(x, cls_token=cls_token)
        if self.lora_q is not None:
            delta_q = delta_q + self.lora_q(x)
            delta_v = delta_v + self.lora_v(x)
        # The paper applies dropout to the combined LoRA + convolutional update.
        return self.dropout(delta_q), self.dropout(delta_k), self.dropout(delta_v)

    def reset_detail_output(self) -> None:
        self.detail_q.reset_output()
        self.detail_k.reset_output()
        self.detail_v.reset_output()
