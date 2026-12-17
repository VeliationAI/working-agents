"""Train fold models for foam cell segmentation."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running as script from src/ or via python path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import FoamSegDataset, list_train_pairs, train_aug, val_aug
from metrics import mean_tile_iou
from model import DiceCELoss, build_model
from paths import IGNORE_INDEX, MODELS, NUM_CLASSES


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    truths, preds = [], []
    for x, y, _ in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(1).cpu().numpy()
        y_np = y.numpy()
        for i in range(pred.shape[0]):
            truths.append(y_np[i])
            preds.append(pred[i])
    return mean_tile_iou(truths, preds)


def train_one_fold(
    fold: int,
    train_pairs,
    val_pairs,
    args,
    device,
) -> dict:
    train_ds = FoamSegDataset(train_pairs, transform=train_aug(), train=True)
    val_ds = FoamSegDataset(val_pairs, transform=val_aug(), train=False)
    # Oversample train by repeating pairs so RandomCrop sees more windows per epoch
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = build_model(args.arch, args.encoder, pretrained=True).to(device)
    # Mild up-weight medium/large (often rarer / harder)
    ce_w = torch.tensor([0.5, 1.0, 1.5, 1.5], device=device)
    criterion = DiceCELoss(ce_weight=ce_w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = {"fold": fold, "val_iou": -1.0, "epoch": -1}
    ckpt_path = MODELS / f"fold{fold}_{args.arch}_{args.encoder.replace('/', '-')}.pt"
    MODELS.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"fold{fold} ep{epoch}", leave=False)
        for x, y, _ in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            pbar.set_postfix(loss=float(np.mean(losses[-20:])))
        sched.step()

        # Multi-crop val approximation: run several random crops via train_aug on val images
        val_iou = evaluate(model, val_loader, device)
        print(f"fold {fold} epoch {epoch}: train_loss={np.mean(losses):.4f} val_tile_iou={val_iou:.5f}")
        if val_iou > best["val_iou"]:
            best.update({"val_iou": val_iou, "epoch": epoch})
            torch.save(
                {
                    "model": model.state_dict(),
                    "arch": args.arch,
                    "encoder": args.encoder,
                    "fold": fold,
                    "val_iou": val_iou,
                    "epoch": epoch,
                },
                ckpt_path,
            )
            print(f"  saved {ckpt_path} (best {val_iou:.5f})")

    best["ckpt"] = str(ckpt_path)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arch", default="segformer")
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds-run", type=str, default="all", help="e.g. all or 0,1,2")
    args = ap.parse_args()

    set_seed(args.seed)
    pairs = list_train_pairs()
    if not pairs:
        print(
            "No training pairs found under data/train/images + labels.\n"
            "Run: python src/download.py  (requires competition invitation).",
            file=sys.stderr,
        )
        return 2

    print(f"Found {len(pairs)} labeled images")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    names = np.array([p[0].name for p in pairs])
    kf = KFold(n_splits=min(args.folds, len(pairs)), shuffle=True, random_state=args.seed)
    run_folds = (
        list(range(kf.get_n_splits()))
        if args.folds_run == "all"
        else [int(x) for x in args.folds_run.split(",")]
    )

    results = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(names)):
        if fold not in run_folds:
            continue
        train_pairs = [pairs[i] for i in tr_idx]
        val_pairs = [pairs[i] for i in va_idx]
        # Expand train loader epochs by repeating dataset indices conceptually via more epochs
        best = train_one_fold(fold, train_pairs, val_pairs, args, device)
        results.append(best)

    summary = {
        "folds": results,
        "mean_val_iou": float(np.mean([r["val_iou"] for r in results])) if results else None,
        "arch": args.arch,
        "encoder": args.encoder,
        "epochs": args.epochs,
    }
    out = MODELS / "cv_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
