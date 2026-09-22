"""Tests for the single post-encoder G-MoE and its two feature inputs."""

import sys
import types
from pathlib import Path

import pytest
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

from sam3.model.gmoe import GMoE
from sam3.model.necks import Sam3DualViTDetNeck
from sam3.model.vitdet import ViT


def test_gmoe_two_feature_router_and_residual() -> None:
    module = GMoE(feature_channels=16, context_channels=32)
    feature = torch.randn(2, 16, 8, 8, requires_grad=True)
    f_low = torch.randn(2, 32, 4, 4)
    f_high = torch.randn(2, 32, 8, 8)
    output = module(feature, f_low, f_high)
    assert output.shape == feature.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert feature.grad is not None
    assert module.router.proj.weight.grad is not None


def test_gmoe_rejects_missing_batch_alignment() -> None:
    module = GMoE(feature_channels=8, context_channels=8)
    with pytest.raises(ValueError, match="same batch size"):
        module(
            torch.randn(2, 8, 4, 4),
            torch.randn(1, 8, 4, 4),
            torch.randn(2, 8, 4, 4),
        )


def test_vit_captures_one_based_blocks_11_and_32() -> None:
    model = ViT(
        img_size=32,
        patch_size=4,
        in_chans=3,
        embed_dim=32,
        depth=32,
        num_heads=8,
        pretrain_img_size=32,
        pretrain_use_cls_token=False,
        retain_cls_token=False,
        use_abs_pos=False,
        tile_abs_pos=False,
        rel_pos_blocks=(),
        global_att_blocks=(10, 31),
        window_size=2,
        use_act_checkpoint=False,
        capture_block_indices=(10, 31),
    )
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 32, 32))
    assert output[0].shape == (1, 32, 8, 8)
    assert model.block_features[10].shape == (1, 32, 8, 8)
    assert model.block_features[31].shape == (1, 32, 8, 8)


def test_gmoe_is_called_on_the_main_neck_feature() -> None:
    trunk = ViT(
        img_size=32,
        patch_size=4,
        embed_dim=32,
        depth=32,
        num_heads=8,
        pretrain_img_size=32,
        pretrain_use_cls_token=False,
        retain_cls_token=False,
        use_abs_pos=False,
        tile_abs_pos=False,
        rel_pos_blocks=(),
        global_att_blocks=(10, 31),
        window_size=2,
        use_act_checkpoint=False,
        capture_block_indices=(10, 31),
    )
    neck = Sam3DualViTDetNeck(
        trunk=trunk,
        position_encoding=lambda x: torch.zeros_like(x),
        d_model=16,
        scale_factors=(1.0,),
        gmoe=GMoE(feature_channels=16, context_channels=32),
    )
    with torch.no_grad():
        sam3_out, _, _, _ = neck(torch.randn(1, 3, 32, 32))
    assert sam3_out[0].shape == (1, 16, 8, 8)
