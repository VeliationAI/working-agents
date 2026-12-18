"""Train CurveEmbeddingUNet on ROGII crops."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .cached_dataset import CachedCropDataset
from .dataset import WellCropDataset
from .model import CurveEmbeddingUNet, dice_bce_loss, discriminative_loss
from .paths import CKPT, CONFIG, TRAIN, ensure_dirs


def load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--batches", type=str, default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--crops-per-well", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_cfg(args.config)
    ensure_dirs()

    batches = (
        [int(x) for x in args.batches.split(",") if x.strip()]
        if args.batches
        else list(cfg["train_batches"])
    )
    epochs = args.epochs or int(cfg["epochs"])
    crops_per_well = args.crops_per_well or int(cfg.get("crops_per_well", 3))

    if args.cache_dir is not None:
        ds = CachedCropDataset(args.cache_dir, augment=True)
    else:
        if not TRAIN.exists() or not any(TRAIN.iterdir()):
            raise SystemExit("No train data. Run: python -m src.download")
        ds = WellCropDataset(
            TRAIN,
            batches=batches,
            crop_h=cfg["image_height"],
            crop_w=cfg["image_width"],
            crops_per_well=crops_per_well,
            augment=True,
        )
    loader = DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 0),
        pin_memory=True,
        drop_last=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CurveEmbeddingUNet(
        backbone=cfg["backbone"],
        encoder_weights=cfg.get("encoder_weights"),
        embed_dim=cfg["embed_dim"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        pbar = tqdm(loader, desc=f"epoch {epoch}/{epochs}")
        for x, y, inst in pbar:
            x, y, inst = x.to(device), y.to(device), inst.to(device)
            logits, embeds = model(x)
            loss_seg = dice_bce_loss(logits, y)
            loss_emb = discriminative_loss(embeds, inst)
            loss = loss_seg + 0.5 * loss_emb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", seg=f"{loss_seg.item():.4f}")
        sched.step()
        avg = total / max(len(loader), 1)
        ckpt_path = CKPT / f"epoch_{epoch:03d}.pt"
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, ckpt_path)
        if avg < best:
            best = avg
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, CKPT / "best.pt")
            print(f"saved best → {CKPT / 'best.pt'} (loss={avg:.4f})")


if __name__ == "__main__":
    main()
