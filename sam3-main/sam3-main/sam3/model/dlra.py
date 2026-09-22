"""Detail-enhanced low-rank adaptation for Transformer projections."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DLRALinear(nn.Linear):
    """A Linear layer with frozen base weights, LoRA, and detail convolutions.

    The base parameters intentionally remain named ``weight`` and ``bias`` so
    checkpoints containing the original ``attn.qkv.weight`` and
    ``attn.qkv.bias`` keys can be loaded without key rewriting.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rank: int = 0,
        dropout: float = 0.0,
        detail_conv_enabled: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        if rank < 0:
            raise ValueError(f"rank must be non-negative, got {rank}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.rank = rank
        self.lora_dropout = nn.Dropout(dropout)
        self.weight.requires_grad_(False)

        if rank:
            self.lora_A = nn.Parameter(torch.empty(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        self.detail_conv_enabled = detail_conv_enabled
        if detail_conv_enabled:
            # Depthwise spatial kernels keep the 3x3/9x9 detail path practical
            # for SAM3's 1024-channel tokens while preserving channel layout.
            self.detail_conv3 = nn.Conv2d(
                in_features,
                in_features,
                kernel_size=3,
                padding=1,
                groups=in_features,
                bias=False,
            )
            self.detail_norm3 = nn.BatchNorm2d(in_features)
            self.detail_conv9 = nn.Conv2d(
                in_features,
                in_features,
                kernel_size=9,
                padding=4,
                groups=in_features,
                bias=False,
            )
            self.detail_norm9 = nn.BatchNorm2d(in_features)
            projection_groups = in_features if out_features % in_features == 0 else 1
            self.detail_proj = nn.Conv2d(
                in_features,
                out_features,
                kernel_size=1,
                groups=projection_groups,
                bias=True,
            )
            # The new branch starts as an exact zero update for pretrained SAM3.
            nn.init.zeros_(self.detail_proj.weight)
            nn.init.zeros_(self.detail_proj.bias)
        else:
            self.detail_conv3 = None
            self.detail_norm3 = None
            self.detail_conv9 = None
            self.detail_norm9 = None
            self.detail_proj = None

    def reset_detail_output(self) -> None:
        """Keep the new detail branch at zero until its parameters are trained."""
        if self.detail_proj is not None:
            with torch.no_grad():
                self.detail_proj.weight.zero_()
                self.detail_proj.bias.zero_()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # Materialize defaults for adaptation-only keys before child modules
        # are traversed by nn.Module.load_state_dict. This makes an original
        # qkv checkpoint strict-loadable while retaining strict base weights.
        current_state = self.state_dict()
        optional_keys = set(current_state.keys()) - {"weight", "bias"}
        for key in optional_keys:
            full_key = prefix + key
            if full_key not in state_dict:
                state_dict[full_key] = current_state[key].detach().clone()

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _detail_update(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            batch, height, width, channels = x.shape
            spatial = x.permute(0, 3, 1, 2)
            token_layout = False
        elif x.ndim == 3:
            batch, length, channels = x.shape
            side = math.isqrt(length)
            if side * side != length:
                raise ValueError(
                    "Detail Conv requires [B, H, W, C] input or square [B, L, C] "
                    f"input, got sequence length {length}"
                )
            spatial = x.transpose(1, 2).reshape(batch, channels, side, side)
            token_layout = True
        else:
            raise ValueError(f"DLRALinear expects a 3D or 4D input, got {x.shape}")

        detail = self.detail_conv3(spatial)
        detail = self.detail_norm3(F.relu(detail))
        detail = detail + spatial
        detail = self.detail_conv9(detail)
        detail = self.detail_norm9(F.relu(detail))
        detail = self.detail_proj(detail)
        detail = detail.permute(0, 2, 3, 1)
        if token_layout:
            return detail.reshape(batch, side * side, self.out_features)
        return detail

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected last dimension {self.in_features}, got {x.shape[-1]}"
            )

        output = F.linear(x, self.weight, self.bias)
        if self.rank:
            lora = F.linear(self.lora_dropout(x), self.lora_A)
            output = output + F.linear(lora, self.lora_B)
        if self.detail_conv_enabled:
            output = output + self._detail_update(x)
        return output
