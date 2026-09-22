"""Parameter-freezing policy for training SAM3 adaptations."""

import torch.nn as nn

from sam3.model.dlra import DLRALinear
from sam3.model.gmf import GMF
from sam3.model.gmoe import GMoE


def freeze_sam3_weights(model: nn.Module) -> nn.Module:
    """Freeze original SAM3 parameters and keep adaptation modules trainable.

    The pretrained SAM3 parameters, including the base qkv weight and bias,
    are frozen. The newly added G-MoE and LoRA/detail branches attached to
    ``DLRALinear`` remain trainable.
    """

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    for module in model.modules():
        if isinstance(module, GMoE):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        elif isinstance(module, GMF):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        elif isinstance(module, DLRALinear):
            for name, parameter in module.named_parameters():
                if name.startswith("lora_") or name.startswith("detail_"):
                    parameter.requires_grad_(True)

    return model
