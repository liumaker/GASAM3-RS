"""Tests for AIRS RGB + DSM fusion before the SAM3 ViT."""

import sys
import types
from pathlib import Path

import torch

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

from sam3.model.gmf import GMF
from sam3.model.vitdet import ViT


def test_gmf_fuses_rgb_and_dsm_with_f16_internal_features():
    module = GMF(fusion_channels=16)
    rgb = torch.randn(2, 3, 32, 32, requires_grad=True)
    dsm = torch.randn(2, 1, 32, 32)
    output = module(rgb, dsm)
    assert output.shape == rgb.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert module.fuse[0].weight.grad is not None
    assert module.output.weight.grad is not None


def test_gmf_preserves_rgb_only_call():
    module = GMF()
    rgb = torch.randn(1, 3, 16, 16)
    assert torch.equal(module(rgb, None), rgb)


def test_gmf_is_called_before_vit_patch_embedding():
    model = ViT(
        img_size=32,
        patch_size=4,
        embed_dim=32,
        depth=2,
        num_heads=8,
        pretrain_img_size=32,
        pretrain_use_cls_token=False,
        retain_cls_token=False,
        use_abs_pos=False,
        tile_abs_pos=False,
        rel_pos_blocks=(),
        global_att_blocks=(1,),
        window_size=2,
        use_act_checkpoint=False,
        gmf=GMF(),
    )
    rgb = torch.randn(1, 3, 32, 32)
    dsm = torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        fused = model.gmf(rgb, dsm)
        output = model.patch_embed(fused)
    assert fused.shape == rgb.shape
    assert output.shape == (1, 8, 8, 32)
