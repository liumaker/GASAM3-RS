"""Parameter-freezing policy for training SAM3 adaptations."""

import torch.nn as nn

from sam3.model.dlra import DELRA
from sam3.model.gmf import RDFF
from sam3.model.gmoe import GMoSE


def freeze_sam3_weights(model: nn.Module) -> nn.Module:
    """Freeze original SAM3 parameters and keep adaptation modules trainable.

    Pretrained SAM3 weights remain frozen. RDFF, each block's DELRA branches,
    and each block's G-MoSE experts and routers remain trainable.
    """

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    for module in model.modules():
        if isinstance(module, (GMoSE, RDFF, DELRA)):
            for parameter in module.parameters():
                parameter.requires_grad_(True)

    return model
