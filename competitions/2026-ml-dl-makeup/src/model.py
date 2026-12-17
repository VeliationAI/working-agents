"""Segmentation models via SMP — SegFormer / Unet++ / DeepLabV3+."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from paths import IGNORE_INDEX, NUM_CLASSES


def build_model(arch: str = "segformer", encoder: str = "mit_b2", pretrained: bool = True) -> nn.Module:
    weights = "imagenet" if pretrained else None
    arch = arch.lower()
    if arch in {"segformer", "segformer_unet"}:
        # SMP Unet with MiT encoder ≈ SegFormer-style encoder + decoder
        return smp.Unet(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=NUM_CLASSES,
        )
    if arch in {"unetpp", "unet++"}:
        return smp.UnetPlusPlus(
            encoder_name=encoder if encoder.startswith("efficientnet") else "efficientnet-b4",
            encoder_weights=weights,
            in_channels=3,
            classes=NUM_CLASSES,
        )
    if arch in {"deeplab", "deeplabv3plus"}:
        return smp.DeepLabV3Plus(
            encoder_name=encoder if encoder.startswith("efficientnet") else "efficientnet-b4",
            encoder_weights=weights,
            in_channels=3,
            classes=NUM_CLASSES,
        )
    raise ValueError(f"Unknown arch: {arch}")


class DiceCELoss(nn.Module):
    def __init__(self, ce_weight: torch.Tensor | None = None, dice_weight: float = 1.0, ce_w: float = 1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=ce_weight, ignore_index=IGNORE_INDEX)
        self.dice_weight = dice_weight
        self.ce_w = ce_w

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, target)
        dice = soft_dice_loss(logits, target)
        return self.ce_w * ce + self.dice_weight * dice


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Multi-class soft Dice, ignoring IGNORE_INDEX pixels."""
    num_classes = logits.shape[1]
    probs = F.softmax(logits, dim=1)
    valid = target != IGNORE_INDEX
    target_safe = target.clone()
    target_safe[~valid] = 0
    one_hot = F.one_hot(target_safe, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid_f = valid.unsqueeze(1).float()
    probs = probs * valid_f
    one_hot = one_hot * valid_f
    dims = (0, 2, 3)
    inter = (probs * one_hot).sum(dims)
    denom = probs.sum(dims) + one_hot.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    # Exclude wall (class 0) from Dice emphasis — competition scores cell classes
    return 1.0 - dice[1:].mean()
