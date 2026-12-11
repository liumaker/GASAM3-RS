"""Tests that paper adaptation modules remain trainable with SAM3 frozen."""

import sys
import types
from pathlib import Path

import torch.nn as nn

if "pkg_resources" not in sys.modules:
    pkg_resources = types.ModuleType("pkg_resources")
    pkg_resources.resource_filename = lambda package, resource: resource

repo_root = Path(__file__).resolve().parents[1]
sam3_package = types.ModuleType("sam3")
sam3_package.__path__ = [str(repo_root / "sam3")]
model_package = types.ModuleType("sam3.model")
model_package.__path__ = [str(repo_root / "sam3" / "model")]
sys.modules.setdefault("sam3", sam3_package)
sys.modules.setdefault("sam3.model", model_package)

from sam3.model.dlra import DELRA
from sam3.model.freeze import freeze_sam3_weights
from sam3.model.gmf import RDFF
from sam3.model.gmoe import GMoSE


def test_freezes_pretrained_weights_and_keeps_paper_modules_trainable():
    base = nn.Linear(8, 8)
    qkv = nn.Linear(8, 24)
    qkv.weight.requires_grad_(False)
    qkv.bias.requires_grad_(False)
    delora = DELRA(8, rank=2, dropout=0.0)
    gmose = GMoSE(8)
    rdff = RDFF(fusion_channels=8)
    model = nn.ModuleDict(
        {"base": base, "qkv": qkv, "delora": delora, "gmose": gmose, "rdff": rdff}
    )

    freeze_sam3_weights(model)

    assert not base.weight.requires_grad
    assert not base.bias.requires_grad
    assert not qkv.weight.requires_grad
    assert not qkv.bias.requires_grad
    assert all(parameter.requires_grad for parameter in delora.parameters())
    assert all(parameter.requires_grad for parameter in gmose.parameters())
    assert all(parameter.requires_grad for parameter in rdff.parameters())
