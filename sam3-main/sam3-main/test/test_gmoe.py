"""Tests for paper-style four-expert, sparse Top-3 G-MoSE."""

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

from sam3.model.gmoe import GMoSE
from sam3.model.vitdet import ViT


def test_router_uses_four_experts_and_sparse_top_three():
    module = GMoSE(channels=16, num_experts=4, top_k=3)
    weights, scores = module.router(torch.randn(2, 16, 8, 8))
    assert weights.shape == scores.shape == (2, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2))
    assert torch.all((weights > 0).sum(dim=-1) == 3)
    assert torch.isfinite(scores).all()


def test_gmose_has_hfe_and_three_parallel_kernel_scales():
    module = GMoSE(channels=16)
    expert = module.experts[0]
    assert len(expert.branches) == 3
    assert [branch.kernel_size for branch in expert.branches] == [
        (3, 3), (5, 5), (7, 7)
    ]
    output = module(torch.randn(2, 8, 8, 16))
    assert output.shape == (2, 8, 8, 16)


def test_gmose_backpropagates_through_router_and_experts():
    module = GMoSE(channels=16)
    module.router.gate[-1].weight.data.zero_()
    module.router.gate[-1].bias.data.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    x = torch.randn(2, 8, 8, 16, requires_grad=True)
    call_counts = [0, 0, 0, 0]
    handles = [
        expert.register_forward_hook(
            lambda _module, _inputs, _output, i=index: call_counts.__setitem__(
                i, call_counts[i] + 1
            )
        )
        for index, expert in enumerate(module.experts)
    ]
    module(x).square().mean().backward()
    for handle in handles:
        handle.remove()
    assert x.grad is not None
    assert module.router.gate[-1].weight.grad is not None
    assert module.experts[0].fuse.weight.grad is not None
    assert call_counts == [1, 1, 1, 0]


def test_gmose_is_applied_in_each_transformer_block():
    model = ViT(
        img_size=32,
        patch_size=4,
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
        delora_rank=1,
        delora_dropout=0.0,
        gmose_enabled=True,
    )
    assert len(model.blocks) == 4
    assert all(block.gmose is not None for block in model.blocks)
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 32, 32))
    assert output[0].shape == (1, 32, 8, 8)
