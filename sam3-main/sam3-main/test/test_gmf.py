"""Tests for paper-style four-scale RGB-DSM fusion."""

import sys
import types
from pathlib import Path

import pytest
import torch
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

from sam3.model.gmf import RDFF
from sam3.model.vitdet import ViT


def test_rdff_starts_as_rgb_preserving_adapter():
    module = RDFF(fusion_channels=8)
    rgb = torch.randn(1, 3, 64, 64)
    dsm = torch.randn(1, 1, 64, 64)
    assert torch.equal(module(rgb, dsm), rgb)


def test_rdff_extracts_four_scales_and_backpropagates():
    module = RDFF(fusion_channels=8)
    nn.init.normal_(module.sam3_projection.weight, std=0.01)
    rgb = torch.randn(2, 3, 64, 64, requires_grad=True)
    dsm = torch.randn(2, 1, 64, 64, requires_grad=True)
    rgb_scales = module.rgb_pyramid(rgb)
    dsm_scales = module.dsm_pyramid(dsm)
    expected = [(16, 16), (8, 8), (4, 4), (2, 2)]
    assert [feature.shape[-2:] for feature in rgb_scales] == expected
    assert [feature.shape[-2:] for feature in dsm_scales] == expected
    output = module(rgb, dsm)
    assert output.shape == rgb.shape
    output.square().mean().backward()
    assert module.scale_fusions[0][0].weight.grad is not None
    assert module.scale_fusions[-1][0].weight.grad is not None
    assert module.sam3_projection.weight.grad is not None
    assert dsm.grad is not None


@pytest.mark.parametrize(
    "rgb,dsm",
    [
        (torch.randn(1, 4, 16, 16), torch.randn(1, 1, 16, 16)),
        (torch.randn(1, 3, 16, 16), torch.randn(1, 2, 16, 16)),
        (torch.randn(1, 3, 16, 16), torch.randn(2, 1, 16, 16)),
    ],
)
def test_rdff_rejects_invalid_modalities(rgb, dsm):
    with pytest.raises(ValueError):
        RDFF(fusion_channels=8)(rgb, dsm)


def test_rdff_is_inserted_before_patch_embedding():
    model = ViT(
        img_size=32,
        patch_size=4,
        embed_dim=32,
        depth=2,
        num_heads=4,
        pretrain_img_size=32,
        pretrain_use_cls_token=False,
        retain_cls_token=False,
        use_abs_pos=False,
        tile_abs_pos=False,
        rel_pos_blocks=(),
        global_att_blocks=(1,),
        window_size=2,
        use_act_checkpoint=False,
        delora_rank=1,
        delora_dropout=0.0,
        gmose_enabled=False,
        rdff=RDFF(fusion_channels=8),
    )
    with torch.no_grad():
        output = model(torch.randn(1, 3, 32, 32), dsm=torch.randn(1, 1, 32, 32))
    assert output[0].shape == (1, 32, 8, 8)
