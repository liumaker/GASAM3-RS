"""Gated Mixture of Multi-Scale Experts (G-MoSE) for SAM3 blocks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GMoSEExpert(nn.Module):
    """HFE followed by parallel 3x3, 5x5, and 7x7 convolution branches.

    SAM3 has 1024-channel tokens. The paper's parallel convolutions are
    implemented as depthwise branches behind a shared 1x1 bottleneck to keep
    the per-block four-expert design tractable.
    """

    def __init__(self, channels: int, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        hidden = max(1, channels // bottleneck_ratio)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
        )
        self.hfe_conv = nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False
        )
        self.hfe_norm = nn.GroupNorm(1, hidden)
        self.branches = nn.ModuleList(
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=kernel,
                padding=kernel // 2,
                groups=hidden,
                bias=False,
            )
            for kernel in (3, 5, 7)
        )
        self.fuse = nn.Conv2d(3 * hidden, channels, kernel_size=1, bias=False)
        self.norm = nn.LayerNorm(channels)
        nn.init.zeros_(self.fuse.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduce(x)
        high_pass = x - F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        x = F.gelu(self.hfe_norm(self.hfe_conv(x) + high_pass))
        scales = [branch(x) for branch in self.branches]
        fused = self.fuse(torch.cat(scales, dim=1))
        fused = self.norm(fused.permute(0, 2, 3, 1))
        return F.gelu(fused).permute(0, 3, 1, 2)


class GMoSERouter(nn.Module):
    """Route from global appearance, spatial variance, and high-frequency ratio."""

    def __init__(
        self,
        channels: int,
        num_experts: int = 4,
        top_k: int = 3,
        hidden_channels: int | None = None,
        high_frequency_cutoff: float = 0.5,
    ) -> None:
        super().__init__()
        if num_experts != 4:
            raise ValueError("The paper's G-MoSE uses four experts")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        if not 0.0 < high_frequency_cutoff < 1.0:
            raise ValueError("high_frequency_cutoff must be in (0, 1)")
        hidden_channels = hidden_channels or max(channels // 4, 32)
        self.num_experts = num_experts
        self.top_k = top_k
        self.high_frequency_cutoff = high_frequency_cutoff
        self.complexity_norm = nn.LayerNorm(2)
        self.input_norm = nn.LayerNorm(channels + 2)
        self.gate = nn.Sequential(
            nn.Linear(channels + 2, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, num_experts),
        )

    def _high_frequency_ratio(self, x: torch.Tensor) -> torch.Tensor:
        # x is [B,C,H,W]; the paper computes a 2-D DFT after channel averaging.
        signal = x.float().mean(dim=1)
        power = torch.fft.fft2(signal, dim=(-2, -1), norm="ortho").abs().square()
        height, width = signal.shape[-2:]
        fy = torch.fft.fftfreq(height, device=x.device, dtype=power.dtype)
        fx = torch.fft.fftfreq(width, device=x.device, dtype=power.dtype)
        radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
        max_radius = radius.max().clamp_min(torch.finfo(power.dtype).eps)
        high = radius >= self.high_frequency_cutoff * max_radius
        numerator = power[..., high].sum(dim=-1)
        denominator = power.sum(dim=(-2, -1)).clamp_min(torch.finfo(power.dtype).eps)
        return (numerator / denominator).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"G-MoSE router expects [B,C,H,W], got {tuple(x.shape)}")
        values = x.float()
        appearance = values.mean(dim=(-2, -1))
        variance = values.var(dim=(-2, -1), unbiased=False).mean(dim=1, keepdim=True)
        frequency = self._high_frequency_ratio(values)
        complexity = self.complexity_norm(torch.cat([variance, frequency], dim=1))
        gate_input = self.input_norm(torch.cat([appearance, complexity], dim=1))
        scores = self.gate(gate_input)

        top_indices = scores.topk(self.top_k, dim=-1).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, top_indices, True)
        sparse_scores = scores.masked_fill(~selected, torch.finfo(scores.dtype).min)
        weights = torch.softmax(sparse_scores, dim=-1)
        return weights, scores


class GMoSE(nn.Module):
    """Four-expert, sparse Top-3 feature-level routing used after each MLP."""

    def __init__(
        self,
        channels: int,
        num_experts: int = 4,
        top_k: int = 3,
        bottleneck_ratio: int = 4,
    ) -> None:
        super().__init__()
        if num_experts != 4:
            raise ValueError("The paper's G-MoSE uses four experts")
        self.router = GMoSERouter(channels, num_experts=num_experts, top_k=top_k)
        self.experts = nn.ModuleList(
            GMoSEExpert(channels, bottleneck_ratio=bottleneck_ratio)
            for _ in range(num_experts)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"G-MoSE expects [B,H,W,C], got {tuple(x.shape)}")
        spatial = x.permute(0, 3, 1, 2)
        weights, _ = self.router(spatial)
        fused = spatial.new_zeros(spatial.shape)
        for expert_index, expert in enumerate(self.experts):
            sample_indices = torch.nonzero(
                weights[:, expert_index] > 0, as_tuple=False
            ).flatten()
            if sample_indices.numel() == 0:
                continue
            expert_input = spatial.index_select(0, sample_indices)
            expert_output = expert(expert_input)
            expert_weights = weights.index_select(0, sample_indices)[
                :, expert_index, None, None, None
            ].to(dtype=expert_output.dtype)
            fused = fused.index_add(
                0, sample_indices, expert_output * expert_weights
            )
        return fused.permute(0, 2, 3, 1)


# Backwards-compatible import name. The implementation follows paper G-MoSE.
GMoE = GMoSE
