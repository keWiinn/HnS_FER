from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmotionCorrelationLoss(nn.Module):
    """
    Trainable K×K matrix C (paper Eq. 1 style): penalize probability mass on
    classes j ≠ y weighted by C[y, j], using -log(1 - p̂_j) for stability.
    Diagonal is masked out so only inter-class relations matter.
    """

    def __init__(self, num_classes: int, lambda_corr: float = 0.15):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_corr = lambda_corr
        self.raw_c = nn.Parameter(torch.zeros(num_classes, num_classes))

    def matrix(self) -> torch.Tensor:
        c = torch.sigmoid(self.raw_c)
        eye = torch.eye(self.num_classes, device=c.device, dtype=c.dtype)
        c = c * (1.0 - eye)
        return c

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        c = self.matrix()
        y = targets.long()
        c_y = c[y]
        not_y = 1.0 - F.one_hot(y, self.num_classes).to(dtype=logits.dtype)
        clamped = (1.0 - probs).clamp(min=1e-7)
        penalty = not_y * (-torch.log(clamped)) * c_y
        return self.lambda_corr * penalty.sum(dim=1).mean()


class MultiTaskFERLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        lambda_corr: float,
        lambda_pose: float,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.corr = EmotionCorrelationLoss(num_classes, lambda_corr=lambda_corr)
        self.lambda_pose = lambda_pose

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pose_pred: torch.Tensor,
        pose_target: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        loss_e = self.ce(logits, targets)
        loss_c = self.corr(logits, targets)
        total = loss_e + loss_c
        parts = {"ce": loss_e.detach(), "corr": loss_c.detach()}
        if pose_target is not None and self.lambda_pose > 0:
            loss_p = F.smooth_l1_loss(pose_pred, pose_target)
            total = total + self.lambda_pose * loss_p
            parts["pose"] = loss_p.detach()
        return total, parts
