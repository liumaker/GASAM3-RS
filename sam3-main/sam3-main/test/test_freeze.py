"""Tests for freezing pretrained SAM3 parameters while training adaptations."""

import sys
import types
from pathlib import Path

import torch.nn as nn

if "pkg_resources" not in sys.modules:
    pkg_resources = types.ModuleType("pkg_resources")
    pkg_resources.resource_filename = lambda package, resource: resource
    sys.modules["pkg_resources"] = pkg_resources

repo_root = Path(__file__).resolve().parents[1]
sam3_package = types.ModuleType("sam3")
sam3_package.__path__ = [str(repo_root / "sam3")]
model_package = types.ModuleType("sam3.model")
model_package.__path__ = [str(repo_root / "sam3" / "model")]
sys.modules.setdefault("sam3", sam3_package)
sys.modules.setdefault("sam3.model", model_package)

from sam3.model.dlra import DLRALinear
from sam3.model.freeze import freeze_sam3_weights
from sam3.model.gmoe import GMoE


def test_freezes_base_weights_and_keeps_adaptations_trainable() -> None:
    base = nn.Linear(8, 8)
    qkv = DLRALinear(8, 24, rank=2, detail_conv_enabled=True)
    gmoe = GMoE(feature_channels=8, context_channels=8)
    model = nn.ModuleDict({"base": base, "qkv": qkv, "gmoe": gmoe})

    freeze_sam3_weights(model)

    assert not base.weight.requires_grad
    assert not base.bias.requires_grad
    assert not qkv.weight.requires_grad
    assert not qkv.bias.requires_grad
    assert qkv.lora_A.requires_grad
    assert qkv.lora_B.requires_grad
    assert qkv.detail_conv3.weight.requires_grad
    assert qkv.detail_norm3.weight.requires_grad
    assert qkv.detail_conv9.weight.requires_grad
    assert qkv.detail_proj.weight.requires_grad
    assert all(parameter.requires_grad for parameter in gmoe.parameters())
