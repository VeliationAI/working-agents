"""Tiled inference over test wells → submission.csv.zip."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from .dataset import load_rgb
from .model import CurveEmbeddingUNet
from .paths import CKPT, CONFIG, SUBMISSIONS, TEST, ensure_dirs
from .postprocess import curves_to_json, instances_to_curves


def find_sample_submission(test_root: Path) -> Path:
    hits = list(test_root.rglob("sample_submission.csv"))
    if not hits:
        raise FileNotFoundError("sample_submission.csv not found under data/test")
    return hits[0]


def find_test_image(test_root: Path, wid: str) -> Path | None:
    for p in test_root.rglob(f"{wid}*"):
        if p.suffix.lower() in {".tif", ".tiff", ".png"} and p.is_file():
            return p
    return None


def predict_well(
    model: CurveEmbeddingUNet,
    img: np.ndarray,
    device: torch.device,
    tile_h: int,
    overlap: int,
    mask_thr: float,
) -> list:
    h, w = img.shape[:2]
    # Accumulate soft mask + embeddings
    prob_acc = np.zeros((h, w), dtype=np.float32)
    emb_acc = np.zeros((model.embed_dim, h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)

    ys = list(range(0, max(h - tile_h, 0) + 1, max(tile_h - overlap, 1)))
    if not ys or ys[-1] + tile_h < h:
        ys.append(max(0, h - tile_h))

    model.eval()
    with torch.no_grad():
        for y0 in ys:
            y1 = min(y0 + tile_h, h)
            # pad vertically if needed
            crop = img[y0:y1]
            pad = tile_h - crop.shape[0]
            if pad > 0:
                crop = np.pad(crop, ((0, pad), (0, 0), (0, 0)), mode="edge")
            # full width; if wider than training, process as-is (UNet is fully conv)
            x = torch.from_numpy(crop.transpose(2, 0, 1)).float()[None] / 255.0
            x = x.to(device)
            logits, embeds = model(x)
            logits = logits[0, 0, : y1 - y0].float().cpu().numpy()
            embeds = embeds[0, :, : y1 - y0].float().cpu().numpy()
            prob = 1 / (1 + np.exp(-logits))
            prob_acc[y0:y1] += prob
            emb_acc[:, y0:y1] += embeds
            weight[y0:y1] += 1.0

    weight = np.maximum(weight, 1e-6)
    prob_acc /= weight
    emb_acc /= weight[None]
    # Convert prob back to logits-ish for postprocess API
    logits_full = np.log(np.clip(prob_acc, 1e-6, 1 - 1e-6) / np.clip(1 - prob_acc, 1e-6, 1))
    return instances_to_curves(logits_full[None], emb_acc, mask_thr=mask_thr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--ckpt", type=Path, default=CKPT / "best.pt")
    parser.add_argument("--out", type=Path, default=SUBMISSIONS / "submission.csv.zip")
    parser.add_argument("--limit", type=int, default=0, help="Debug: first N wells only")
    args = parser.parse_args()
    ensure_dirs()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not args.ckpt.exists():
        raise SystemExit(f"Missing checkpoint {args.ckpt}. Train first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = CurveEmbeddingUNet(
        backbone=cfg["backbone"],
        encoder_weights=None,
        embed_dim=cfg["embed_dim"],
    ).to(device)
    model.load_state_dict(blob["model"])
    model.eval()

    sample = find_sample_submission(TEST)
    df = pd.read_csv(sample)
    if args.limit:
        df = df.head(args.limit)

    rows = []
    for wid in tqdm(df["id"].astype(str).tolist(), desc="infer"):
        path = find_test_image(TEST, wid)
        if path is None:
            rows.append({"id": wid, "curves": "[]"})
            continue
        img = load_rgb(path)
        curves = predict_well(
            model,
            img,
            device,
            tile_h=int(cfg.get("tile_h", 1600)),
            overlap=int(cfg.get("tile_overlap", 128)),
            mask_thr=float(cfg.get("mask_threshold", 0.35)),
        )
        rows.append({"id": wid, "curves": curves_to_json(curves)})

    out_csv = args.out.with_suffix("") if args.out.suffix == ".zip" else args.out
    if out_csv.suffix != ".csv":
        out_csv = Path(str(out_csv) + ".csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    zip_path = args.out if args.out.suffix == ".zip" else Path(str(args.out) + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname="submission.csv")
    print("Wrote", zip_path)


if __name__ == "__main__":
    main()
