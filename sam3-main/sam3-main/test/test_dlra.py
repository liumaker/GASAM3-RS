"""Focused tests for paper-style DELRA on the SAM3 attention projections."""

import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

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

from sam3.model.dlra import DELRA
from sam3.model.vitdet import Attention, Block, ViT
import sam3.model.vitdet as vitdet


def _cpu_addmm_act(activation, linear, inputs):
    return F.gelu(F.linear(inputs, linear.weight, linear.bias))


vitdet.addmm_act = _cpu_addmm_act


def test_delora_uses_lora_only_for_q_and_v():
    module = DELRA(channels=16, rank=4, dropout=0.0)
    assert module.lora_q is not None
    assert module.lora_v is not None
    assert not hasattr(module, "lora_k")
    x = torch.randn(2, 8, 8, 16, requires_grad=True)
    q, k, v = module(x)
    assert q.shape == k.shape == v.shape == x.shape
    (q.square().mean() + k.square().mean() + v.square().mean()).backward()
    assert module.lora_q.B.grad is not None
    assert module.lora_v.B.grad is not None
    assert module.detail_q.channel_mix.weight.grad is not None
    assert module.detail_k.channel_mix.weight.grad is not None
    assert module.detail_v.channel_mix.weight.grad is not None


def test_delora_handles_square_token_sequences():
    module = DELRA(channels=16, rank=2, dropout=0.0)
    q, k, v = module(torch.randn(1, 64, 16))
    assert q.shape == k.shape == v.shape == (1, 64, 16)


def test_attention_preserves_fused_checkpoint_qkv_and_adds_delora():
    attention = Attention(32, num_heads=4, delora_rank=2, delora_dropout=0.0)
    assert isinstance(attention.qkv, torch.nn.Linear)
    assert attention.qkv.weight.requires_grad is False
    assert attention.qkv.bias.requires_grad is False
    x = torch.randn(1, 8, 8, 32)
    with torch.no_grad():
        assert torch.count_nonzero(attention.delora(x)[0]) == 0
        assert attention(x).shape == x.shape


def test_window_and_global_blocks_with_delora():
    for window_size in (0, 4):
        block = Block(
            dim=32,
            num_heads=4,
            window_size=window_size,
            input_size=(8, 8),
            delora_rank=2,
            delora_dropout=0.0,
            gmose_enabled=False,
        ).eval()
        with torch.no_grad():
            assert block(torch.randn(1, 8, 8, 32)).shape == (1, 8, 8, 32)


def test_every_vit_block_has_delora_and_gmose_when_enabled():
    model = ViT(
        img_size=32,
        patch_size=4,
        in_chans=3,
        embed_dim=32,
        depth=4,
        num_heads=4,
        pretrain_img_size=32,
        pretrain_use_cls_token=False,
        retain_cls_token=False,
        use_abs_pos=False,
        tile_abs_pos=False,
        rel_pos_blocks=(),
        global_att_blocks=(1, 3),
        window_size=2,
        use_act_checkpoint=False,
        delora_rank=2,
        delora_dropout=0.0,
        gmose_enabled=True,
    ).eval()
    assert len(model.blocks) == 4
    assert all(block.attn.delora is not None for block in model.blocks)
    assert all(block.gmose is not None for block in model.blocks)
    with torch.no_grad():
        output = model(torch.randn(1, 3, 32, 32))
    assert output[0].shape == (1, 32, 8, 8)
