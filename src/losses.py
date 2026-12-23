"""Clinically motivated loss functions for polyp segmentation and semi-supervised consistency."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEOnlyLoss(nn.Module):
    """Standard pixel-wise Binary Cross-Entropy with Logits (ablation baseline)."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets)


class CompoundSegLoss(nn.Module):
    """0.35 * BCE + 0.35 * SoftDice + 0.30 * FocalTversky(alpha=0.3, beta=0.7, gamma=1.33).
    beta > alpha penalizes False Negatives more strongly to avoid missing small/flat polyps.
    """

    def __init__(
        self,
        bce_w: float = 0.35,
        dice_w: float = 0.35,
        ft_w: float = 0.30,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.33,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.bce_w, self.dice_w, self.ft_w = bce_w, dice_w, ft_w
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)

        inter = (probs * targets).sum(dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (probs.sum(dims) + targets.sum(dims) + self.smooth)).mean()

        fp = (probs * (1.0 - targets)).sum(dims)
        fn = ((1.0 - probs) * targets).sum(dims)
        tversky = (inter + self.smooth) / (inter + self.alpha * fp + self.beta * fn + self.smooth)
        ft_loss = ((1.0 - tversky) ** self.gamma).mean()

        return self.bce_w * bce_loss + self.dice_w * dice_loss + self.ft_w * ft_loss


def masked_bce_consistency(
    logits: torch.Tensor,
    pseudo_targets: torch.Tensor,
    conf_mask: torch.Tensor,
) -> torch.Tensor:
    """Confidence-gated pixel-wise BCE consistency used in UniMatch (CVPR 2023)."""
    loss_map = F.binary_cross_entropy_with_logits(logits, pseudo_targets, reduction="none")
    return (loss_map * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)
