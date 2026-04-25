import copy
from typing import Optional

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential moving average of model weights (stabilizes validation accuracy)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.shadow.eval()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if not v.dtype.is_floating_point:
                v.copy_(msd[k])
            else:
                v.mul_(self.decay).add_(msd[k], alpha=1.0 - self.decay)

    def module(self) -> nn.Module:
        return self.shadow
