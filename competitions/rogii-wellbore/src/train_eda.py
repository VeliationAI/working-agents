"""EDA-driven U-Net training with zone-masked BCE+Dice, thin centerline aux head, and discriminative embeddings."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
DEFAULT_CACHE = Path(r"C:\Users\akhil\AppData\Local\rogii_data\crop_cache_v1")
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


class CropCacheDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        in_channels: int = 6,
        augment: bool = True,
        min_zone_px: int = 1024,
        crop_size: int = 512,
    ) -> None:
        self.split_dir = split_dir
        self.in_channels = in_channels
        self.augment = augment
        self.crop_size = crop_size
        raw = json.loads((split_dir / "index.json").read_text(encoding="utf-8"))
        self.items = [m for m in raw if m.get("zone_px", 0) >= min_zone_px]
        print(f"CropCacheDataset({split_dir.name}): {len(self.items)} crops (in_ch={in_channels}, crop={crop_size}, aug={augment})")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        stem = self.items[idx]["stem"]
        d = np.load(self.split_dir / f"{stem}.npz")
        img6 = d["img6"]  # (H, W, 6) uint8: [R_min, G_min, B_min, R_mean, G_mean, B_mean]
        inst = d["inst"]  # (H, W) int16
        thin = d["thin"]  # (H, W) uint8
        zone = d["zone"]  # (H, W) uint8

        if self.in_channels == 3:
            # Mean RGB only (for baseline ablation)
            img = img6[..., 3:6].astype(np.float32) / 255.0
        else:
            img = img6.astype(np.float32) / 255.0

        # Optional random/center sub-crop for faster training
        cs = self.crop_size
        if cs > 0 and img.shape[0] > cs:
            if self.augment:
                y0 = int(np.random.randint(0, img.shape[0] - cs + 1))
                x0 = int(np.random.randint(0, img.shape[1] - cs + 1))
            else:
                y0 = (img.shape[0] - cs) // 2
                x0 = (img.shape[1] - cs) // 2
            img = img[y0 : y0 + cs, x0 : x0 + cs]
            inst = inst[y0 : y0 + cs, x0 : x0 + cs]
            thin = thin[y0 : y0 + cs, x0 : x0 + cs]
            zone = zone[y0 : y0 + cs, x0 : x0 + cs]

        if self.augment:
            # Horizontal flip (valid for well logs)
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                inst = np.ascontiguousarray(inst[:, ::-1])
                thin = np.ascontiguousarray(thin[:, ::-1])
                zone = np.ascontiguousarray(zone[:, ::-1])
            # Vertical flip (valid for depth logs)
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                inst = np.ascontiguousarray(inst[::-1, :])
                thin = np.ascontiguousarray(thin[::-1, :])
                zone = np.ascontiguousarray(zone[::-1, :])
            # Mild brightness / contrast jitter (preserving RGB hue relationships)
            if np.random.rand() < 0.7:
                alpha = float(np.random.uniform(0.85, 1.15))
                beta = float(np.random.uniform(-0.08, 0.08))
                img = np.clip(img * alpha + beta, 0.0, 1.0)
            # Mild per-channel paper tint shift (matches scanned paper variations)
            if np.random.rand() < 0.5:
                tint = np.random.uniform(-0.05, 0.05, size=(1, 1, 3)).astype(np.float32)
                if self.in_channels == 6:
                    tint = np.concatenate([tint, tint], axis=-1)
                img = np.clip(img + tint, 0.0, 1.0)
            # Grayscale conversion (19.6% of test set is 1-channel B&W/CCITT!)
            if np.random.rand() < 0.28:
                if self.in_channels == 6:
                    g1 = img[..., :3].mean(axis=-1, keepdims=True)
                    g2 = img[..., 3:6].mean(axis=-1, keepdims=True)
                    img = np.concatenate([g1, g1, g1, g2, g2, g2], axis=-1)
                else:
                    g = img.mean(axis=-1, keepdims=True)
                    img = np.concatenate([g, g, g], axis=-1)
                # Occasional 1-bit CCITT binarization simulation
                if np.random.rand() < 0.45:
                    thr_b = float(np.random.uniform(0.55, 0.85))
                    img = (img >= thr_b).astype(np.float32)
            # Slight additive Gaussian scan noise
            if np.random.rand() < 0.35:
                sigma = float(np.random.uniform(0.005, 0.025))
                img = np.clip(img + np.random.normal(0.0, sigma, size=img.shape).astype(np.float32), 0.0, 1.0)

        # Normalize around ImageNet-like stats (0.5/0.25 or exact ImageNet repeated for 6-ch)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        if self.in_channels == 6:
            mean = np.concatenate([mean, mean])
            std = np.concatenate([std, std])
        img = (img - mean[None, None, :]) / std[None, None, :]

        x = torch.from_numpy(img.transpose(2, 0, 1).copy())
        y_thick = torch.from_numpy((inst > 0).astype(np.float32)[None])
        y_thin = torch.from_numpy((thin > 0).astype(np.float32)[None])
        z_t = torch.from_numpy((zone > 0).astype(np.float32)[None])
        inst_t = torch.from_numpy(inst.astype(np.int64))
        return x, y_thick, y_thin, z_t, inst_t


class CurveNet(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet18",
        in_channels: int = 6,
        embed_dim: int = 8,
        encoder_weights: str | None = "imagenet",
        arch: str = "unet",
        slim_decoder: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.backbone = backbone
        self.arch = arch
        out_ch = 2 + embed_dim  # [thick_logit, thin_logit, emb...]
        dec_ch = (128, 64, 32, 16, 16) if slim_decoder else (256, 128, 64, 32, 16)
        if arch == "unetpp":
            self.net = smp.UnetPlusPlus(
                encoder_name=backbone,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=out_ch,
                decoder_channels=dec_ch,
                activation=None,
            )
        elif arch == "fpn":
            self.net = smp.FPN(
                encoder_name=backbone,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=out_ch,
                activation=None,
            )
        else:
            self.net = smp.Unet(
                encoder_name=backbone,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=out_ch,
                decoder_channels=dec_ch,
                activation=None,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        out = self.net(x)
        thick = out[:, 0:1]
        thin = out[:, 1:2]
        if self.embed_dim > 0:
            emb = F.normalize(out[:, 2:], dim=1, eps=1e-6)
        else:
            emb = None
        return thick, thin, emb


def masked_bce_dice(
    logits: torch.Tensor,
    targets: torch.Tensor,
    zone: torch.Tensor | None = None,
    pos_weight: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    pw = logits.new_tensor([pos_weight])
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    probs = torch.sigmoid(logits)
    if zone is not None:
        z = zone
        zsum = z.sum().clamp(min=1.0)
        bce = (bce_map * z).sum() / zsum
        inter = (probs * targets * z).sum(dim=(1, 2, 3))
        den = (probs * z).sum(dim=(1, 2, 3)) + (targets * z).sum(dim=(1, 2, 3)) + eps
        # Only average dice over crops that have positive pixels in zone
        has_pos = (targets * z).sum(dim=(1, 2, 3)) > 0
        if has_pos.any():
            dice = (1.0 - (2.0 * inter[has_pos] / den[has_pos])).mean()
        else:
            dice = logits.new_zeros(())
    else:
        bce = bce_map.mean()
        inter = (probs * targets).sum(dim=(1, 2, 3))
        den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + eps
        dice = (1.0 - (2.0 * inter / den)).mean()
    return 0.6 * bce + 1.0 * dice


def masked_discriminative_loss(
    embeds: torch.Tensor,
    inst: torch.Tensor,
    zone: torch.Tensor,
    delta_v: float = 0.25,
    delta_d: float = 0.85,
    max_k: int = 48,
) -> torch.Tensor:
    """Fully vectorized, zero-sync discriminative loss on the unit sphere (2*delta_d=1.70 <= 2.0)."""
    # Subsample 2x spatially for speed (every curve still has plenty of pixels)
    e = embeds[:, :, ::2, ::2].permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
    lab = inst[:, ::2, ::2].clamp(0, max_k)
    z = zone[:, 0, ::2, ::2] > 0.5
    lab = torch.where(z, lab, torch.zeros_like(lab))

    b, h, w, c = e.shape
    slots = max_k + 1
    e_flat = e.view(b * h * w, c)
    batch_off = torch.arange(b, device=e.device).view(b, 1, 1) * slots
    gid = (lab + batch_off).view(-1)  # 0..B*slots-1
    fg = (lab > 0).view(-1)

    counts = torch.bincount(gid, minlength=b * slots).to(e.dtype)
    sums = e.new_zeros((b * slots, c))
    sums.scatter_add_(0, gid.unsqueeze(1).expand(-1, c), e_flat)
    means = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), dim=1, eps=1e-6)

    # Pull term (variance)
    dist = torch.norm(e_flat - means[gid], dim=1)
    pull = F.relu(dist - delta_v).pow(2) * fg.to(e.dtype)
    l_var = pull.sum() / fg.sum().clamp(min=1.0).to(e.dtype)

    # Push term (inter-cluster) within each batch item (skipping slot 0 = background)
    m_b = means.view(b, slots, c)[:, 1:, :]  # (B, K, C)
    valid = (counts.view(b, slots)[:, 1:] >= 4.0)  # (B, K)
    dmat = torch.cdist(m_b, m_b, p=2)  # (B, K, K)
    eye = torch.eye(max_k, dtype=torch.bool, device=e.device).unsqueeze(0)
    pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye)
    push = F.relu(2.0 * delta_d - dmat).pow(2) * pair_mask.to(e.dtype)
    l_dist = push.sum() / pair_mask.sum().clamp(min=1.0).to(e.dtype)
    return l_var + l_dist


@torch.no_grad()
def evaluate_crops(model: CurveNet, loader: DataLoader, device: torch.device, thr: float = 0.5) -> dict:
    model.eval()
    inter_t, den_t = 0.0, 0.0
    inter_n, den_n = 0.0, 0.0
    for x, y_thick, y_thin, z, _ in loader:
        x = x.to(device, non_blocking=True)
        y_thick = y_thick.to(device, non_blocking=True)
        y_thin = y_thin.to(device, non_blocking=True)
        z = z.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            lt, ln, _ = model(x)
        pt = (torch.sigmoid(lt) >= thr).float() * z
        yt = y_thick * z
        inter_t += float((pt * yt).sum().item())
        den_t += float((pt + yt).sum().item())

        pn = (torch.sigmoid(ln) >= thr).float() * z
        yn = y_thin * z
        inter_n += float((pn * yn).sum().item())
        den_n += float((pn + yn).sum().item())
    return {
        "dice_thick": 2.0 * inter_t / max(den_t, 1.0),
        "dice_thin": 2.0 * inter_n / max(den_n, 1.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--backbone", type=str, default="resnet18")
    ap.add_argument("--arch", type=str, default="unet", choices=["unet", "unetpp", "fpn"])
    ap.add_argument("--in-channels", type=int, default=6)
    ap.add_argument("--embed-dim", type=int, default=8)
    ap.add_argument("--zone-mask", action="store_true", help="Mask loss strictly inside zone")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--emb-weight", type=float, default=0.35)
    ap.add_argument("--thin-weight", type=float, default=0.4)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--crop-size", type=int, default=384)
    ap.add_argument("--slim-decoder", action="store_true")
    ap.add_argument("--log-file", type=str, default="")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"=== Train {args.name} on {device} | backbone={args.backbone} arch={args.arch} ch={args.in_channels} zone_mask={args.zone_mask} emb={args.embed_dim} ===", flush=True)

    tr_ds = CropCacheDataset(args.cache / "train", in_channels=args.in_channels, augment=not args.no_augment, crop_size=args.crop_size)
    va_ds = CropCacheDataset(args.cache / "val", in_channels=args.in_channels, augment=False, crop_size=512)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = CurveNet(
        backbone=args.backbone,
        in_channels=args.in_channels,
        embed_dim=args.embed_dim,
        encoder_weights="imagenet",
        arch=args.arch,
        slim_decoder=args.slim_decoder,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_dice = -1.0
    out_ckpt = CKPT_DIR / f"{args.name}.pt"
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for x, y_thick, y_thin, z, inst in tr_loader:
            x = x.to(device, non_blocking=True)
            y_thick = y_thick.to(device, non_blocking=True)
            y_thin = y_thin.to(device, non_blocking=True)
            z = z.to(device, non_blocking=True)
            inst = inst.to(device, non_blocking=True)

            zm = z if args.zone_mask else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                lt, ln, emb = model(x)
                l_thick = masked_bce_dice(lt, y_thick, zm, pos_weight=args.pos_weight)
                l_thin = masked_bce_dice(ln, y_thin, zm, pos_weight=args.pos_weight + 1.0)
                loss = l_thick + args.thin_weight * l_thin
                if emb is not None and args.emb_weight > 0:
                    l_emb = masked_discriminative_loss(emb.float(), inst, z if args.zone_mask else torch.ones_like(z))
                    loss = loss + args.emb_weight * l_emb
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item())
        sched.step()

        metrics = evaluate_crops(model, va_loader, device, thr=0.5)
        avg_loss = loss_sum / max(len(tr_loader), 1)
        dt = time.time() - t0
        mark = ""
        if metrics["dice_thick"] > best_dice:
            best_dice = metrics["dice_thick"]
            torch.save({
                "model": model.state_dict(),
                "args": vars(args),
                "epoch": ep,
                "val_dice_thick": best_dice,
                "val_dice_thin": metrics["dice_thin"],
            }, out_ckpt)
            mark = " *BEST*"
        msg = (
            f"ep {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | val_dice={metrics['dice_thick']:.4f} | "
            f"val_thin={metrics['dice_thin']:.4f} | lr={sched.get_last_lr()[0]:.1e} | {dt:.1f}s{mark}"
        )
        print(msg, flush=True)
        if args.log_file:
            lp = Path(args.log_file)
            lp.parent.mkdir(parents=True, exist_ok=True)
            with open(lp, "a", encoding="utf-8") as lf:
                lf.write(msg + "\n")

    print(f"Finished {args.name} in {(time.time()-t_start)/60:.2f} min | best_val_dice={best_dice:.4f} -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
