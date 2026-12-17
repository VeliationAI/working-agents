"""Predict test tiles with optional TTA and fold ensemble."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import TestTileDataset
from make_submission import pack
from model import build_model
from paths import MODELS, NUM_CLASSES, PREDS, SAMPLE_SUB, SUBMISSIONS, TEST_IMAGES, TILE


def dihedral_aug(x: torch.Tensor, k: int) -> torch.Tensor:
    """k in 0..7: rotations + flips."""
    rot = k % 4
    flip = k >= 4
    y = torch.rot90(x, rot, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=[-1])
    return y


def dihedral_deaug(logits: torch.Tensor, k: int) -> torch.Tensor:
    flip = k >= 4
    rot = k % 4
    y = logits
    if flip:
        y = torch.flip(y, dims=[-1])
    y = torch.rot90(y, -rot, dims=(-2, -1))
    return y


@torch.no_grad()
def predict_logits(model, x: torch.Tensor, tta: bool) -> torch.Tensor:
    if not tta:
        return model(x)
    acc = None
    for k in range(8):
        logits = model(dihedral_aug(x, k))
        logits = dihedral_deaug(logits, k)
        acc = logits if acc is None else acc + logits
    return acc / 8.0


def load_models(ckpts: list[Path], device) -> list:
    models = []
    for ckpt in ckpts:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model = build_model(state.get("arch", "segformer"), state.get("encoder", "mit_b2"), pretrained=False)
        model.load_state_dict(state["model"])
        model.to(device).eval()
        models.append(model)
        print(f"Loaded {ckpt.name} val_iou={state.get('val_iou')}")
    return models


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--ensemble", action="store_true", help="Average all fold checkpoints in models/")
    ap.add_argument("--ckpt", type=str, default="", help="Single checkpoint path")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out-name", default="submission.csv")
    args = ap.parse_args()

    if not TEST_IMAGES.exists():
        print(f"Missing {TEST_IMAGES}. Run download.py first.", file=sys.stderr)
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.ckpt:
        ckpts = [Path(args.ckpt)]
    else:
        ckpts = sorted(MODELS.glob("fold*.pt"))
        if not args.ensemble and ckpts:
            # best single by filename order — prefer highest val from summary later
            ckpts = ckpts[:1]
    if not ckpts:
        print(f"No checkpoints in {MODELS}. Train first.", file=sys.stderr)
        return 2

    models = load_models(ckpts, device)
    ds = TestTileDataset(TEST_IMAGES)
    if len(ds) == 0:
        print(f"No test tiles in {TEST_IMAGES}", file=sys.stderr)
        return 2
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    PREDS.mkdir(parents=True, exist_ok=True)
    for x, names in tqdm(loader, desc="predict"):
        x = x.to(device)
        logit_sum = None
        for model in models:
            logits = predict_logits(model, x, args.tta)
            logit_sum = logits if logit_sum is None else logit_sum + logits
        probs = F.softmax(logit_sum / len(models), dim=1)
        pred = probs.argmax(1).cpu().numpy().astype(np.uint8)
        for i, name in enumerate(names):
            Image.fromarray(pred[i]).save(PREDS / f"{name}.png")

    out = SUBMISSIONS / args.out_name
    pack(PREDS, out, SAMPLE_SUB if SAMPLE_SUB.exists() else None)
    print(f"Predictions in {PREDS}, submission {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
