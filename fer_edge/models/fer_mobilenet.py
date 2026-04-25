from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class FERMobileNetV2(nn.Module):
    """
    MobileNetV2 backbone (ImageNet pretrained), emotion classifier,
    and auxiliary 3-D head pose regression head on pooled features.
    """

    def __init__(self, num_classes: int = 7, width_mult: float = 1.0, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v2(weights=weights, width_mult=width_mult)
        feat_dim = self.backbone.last_channel
        self.backbone.classifier = nn.Identity()
        self.emotion_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(feat_dim, num_classes),
        )
        self.pose_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, 3),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.forward_features(x)
        logits = self.emotion_head(feat)
        pose = self.pose_head(feat)
        return logits, pose


def magnitude_channel_prune_conv(conv: nn.Conv2d, amount: float) -> None:
    """Structured-ish pruning: zero out entire filters with lowest L1 norm (output channels)."""
    if amount <= 0:
        return
    w = conv.weight.data
    if w.dim() != 4:
        return
    norms = w.abs().sum(dim=(1, 2, 3))
    num = int(amount * w.size(0))
    if num < 1:
        return
    _, idx = torch.topk(norms, k=num, largest=False)
    conv.weight.data[idx] = 0
    if conv.bias is not None:
        conv.bias.data[idx] = 0


def prune_mobilenet_blocks(model: FERMobileNetV2, amount: float) -> None:
    """Prune 1×1 pointwise convs only (skips depthwise layers)."""
    for m in model.backbone.features.modules():
        if (
            isinstance(m, nn.Conv2d)
            and m.kernel_size == (1, 1)
            and m.groups == 1
        ):
            magnitude_channel_prune_conv(m, amount)
