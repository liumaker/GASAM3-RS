"""Focused tests for unified qkv DLRA in the SAM3 Image Encoder."""

import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


# setuptools 84 no longer ships pkg_resources, while model_builder imports it
# for runtime asset lookup. Keep this test focused without changing production
# dependency behavior in the repository.
if "pkg_resources" not in sys.modules:
    pkg_resources = types.ModuleType("pkg_resources")
    pkg_resources.resource_filename = lambda package, resource: resource
    sys.modules["pkg_resources"] = pkg_resources

# Import only the Image Encoder modules; importing sam3's package root also
# imports optional model-builder dependencies that are unrelated to these tests.
repo_root = Path(__file__).resolve().parents[1]
sam3_package = types.ModuleType("sam3")
sam3_package.__path__ = [str(repo_root / "sam3")]
model_package = types.ModuleType("sam3.model")
model_package.__path__ = [str(repo_root / "sam3" / "model")]
sys.modules.setdefault("sam3", sam3_package)
sys.modules.setdefault("sam3.model", model_package)

from sam3.model.dlra import DLRALinear
from sam3.model.vitdet import Attention, Block, ViT
import sam3.model.vitdet as vitdet


def _cpu_addmm_act(activation, linear, inputs):
    return F.gelu(F.linear(inputs, linear.weight, linear.bias))


vitdet.addmm_act = _cpu_addmm_act


def test_dlra_linear_shape_and_gradients() -> None:
    layer = DLRALinear(1024, 3072, rank=8, detail_conv_enabled=True)
    x = torch.randn(2, 8, 8, 1024)
    output = layer(x)
    assert output.shape == (2, 8, 8, 3072)
    token_output = layer(torch.randn(2, 64, 1024))
    assert token_output.shape == (2, 64, 3072)
    output.square().mean().backward()
    assert layer.weight.grad is None
    assert layer.bias.grad is not None
    assert layer.lora_A.grad is not None
    assert layer.lora_B.grad is not None
    assert layer.detail_conv3.weight.grad is not None
    assert layer.detail_conv9.weight.grad is not None
    assert layer.detail_proj.weight.grad is not None


def test_old_qkv_state_dict_loads_strictly() -> None:
    layer = DLRALinear(4, 12, rank=2, detail_conv_enabled=True)
    old_state = {"weight": torch.randn(12, 4), "bias": torch.randn(12)}
    result = layer.load_state_dict(old_state, strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert torch.equal(layer.weight, old_state["weight"])
    assert torch.equal(layer.bias, old_state["bias"])


def test_attention_qkv_shape() -> None:
    attention = Attention(1024, num_heads=16, dlra_rank=2, detail_conv_enabled=True)
    x = torch.randn(1, 8, 8, 1024)
    output = attention(x)
    assert output.shape == x.shape
    assert isinstance(attention.qkv, DLRALinear)


@pytest.mark.parametrize("window_size", [0, 4])
def test_block_window_and_global_forward(window_size: int) -> None:
    block = Block(
        dim=64,
        num_heads=8,
        window_size=window_size,
        input_size=(8, 8),
        dlra_rank=2,
        detail_conv_enabled=True,
    )
    x = torch.randn(1, 8, 8, 64)
    block.eval()
    with torch.no_grad():
        assert block(x).shape == x.shape


def test_small_vit_has_dlra_on_all_blocks() -> None:
    model = ViT(
        img_size=32,
        patch_size=4,
        in_chans=3,
        embed_dim=64,
        depth=4,
        num_heads=8,
        pretrain_img_size=32,
        pretrain_use_cls_token=False,
        retain_cls_token=False,
        use_abs_pos=False,
        tile_abs_pos=False,
        rel_pos_blocks=(),
        global_att_blocks=(1, 3),
        window_size=2,
        use_act_checkpoint=False,
        dlra_rank=2,
        detail_conv_enabled=True,
    )
    model.eval()
    qkv_layers = [block.attn.qkv for block in model.blocks]
    assert len(qkv_layers) == 4
    assert all(isinstance(layer, DLRALinear) for layer in qkv_layers)
    assert all(layer.weight.requires_grad is False for layer in qkv_layers)
    with torch.no_grad():
        output = model(torch.randn(1, 3, 32, 32))
    assert len(output) == 1
    assert output[0].shape == (1, 64, 8, 8)
