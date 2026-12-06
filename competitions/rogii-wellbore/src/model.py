"""U-Net with curve mask head + discriminative pixel embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
except ImportError:  # pragma: no cover
    smp = None


class CurveEmbeddingUNet(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet34",
        encoder_weights: str | None = "imagenet",
        embed_dim: int = 8,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if smp is None:
            raise ImportError("pip install segmentation-models-pytorch")
        self.unet = smp.Unet(
            encoder_name=backbone,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=1 + embed_dim,
            activation=None,
        )
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.unet(x)
        logits = out[:, :1]
        embeds = F.normalize(out[:, 1:], dim=1)
        return logits, embeds


def discriminative_loss(
    embeds: torch.Tensor,
    instance_ids: torch.Tensor,
    delta_v: float = 0.5,
    delta_d: float = 1.5,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.001,
) -> torch.Tensor:
    """De Bruin / Neven-style discriminative loss on flattened HxW embeddings.

    instance_ids: (B, H, W) int64, 0 = background.
    """
    b, c, h, w = embeds.shape
    embeds = embeds.permute(0, 2, 3, 1).reshape(b, h * w, c)
    ids = instance_ids.reshape(b, h * w)
    losses = []
    for bi in range(b):
        e = embeds[bi]
        lab = ids[bi]
        uniq = lab.unique()
        uniq = uniq[uniq > 0]
        if len(uniq) == 0:
            losses.append(embeds.new_zeros(()))
            continue
        means = []
        var_terms = []
        for uid in uniq:
            m = lab == uid
            cluster = e[m]
            mu = cluster.mean(dim=0)
            means.append(mu)
            dist = torch.norm(cluster - mu[None], dim=1)
            var_terms.append(torch.clamp(dist - delta_v, min=0).pow(2).mean())
        means_t = torch.stack(means, dim=0)
        l_var = torch.stack(var_terms).mean()
        if means_t.shape[0] > 1:
            diff = means_t[:, None, :] - means_t[None, :, :]
            dist = torch.norm(diff, dim=2)
            mask = ~torch.eye(means_t.shape[0], dtype=torch.bool, device=dist.device)
            l_dist = torch.clamp(2 * delta_d - dist[mask], min=0).pow(2).mean()
        else:
            l_dist = embeds.new_zeros(())
        l_reg = torch.norm(means_t, dim=1).mean()
        losses.append(alpha * l_var + beta * l_dist + gamma * l_reg)
    return torch.stack(losses).mean()


def dice_bce_loss(logits: torch.Tensor, masks: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    num = 2 * (probs * masks).sum(dim=(2, 3))
    den = probs.sum(dim=(2, 3)) + masks.sum(dim=(2, 3)) + eps
    dice = 1 - (num / den).mean()
    return bce + dice
