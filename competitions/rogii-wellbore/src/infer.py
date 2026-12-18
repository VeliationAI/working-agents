"""Tiled inference over test wells → submission.csv.zip."""

from __future__ import annotations

import argparse
import time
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


def index_test_images(test_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in test_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png"}:
            out[p.stem] = p
    return out


def predict_well(
    model: CurveEmbeddingUNet,
    img: np.ndarray,
    device: torch.device,
    tile_h: int,
    overlap: int,
    mask_thr: float,
) -> list:
    """Run U-Net tile-by-tile and extract curves per tile (avoids huge full-image arrays)."""
    h, w = img.shape[:2]
    step = max(tile_h - overlap, 1)
    ys = list(range(0, max(h - tile_h, 0) + 1, step))
    if not ys or ys[-1] + tile_h < h:
        ys.append(max(0, h - tile_h))

    all_curves: list = []
    model.eval()
    with torch.no_grad():
        for y0 in ys:
            y1 = min(y0 + tile_h, h)
            crop = img[y0:y1]
            pad = tile_h - crop.shape[0]
            if pad > 0:
                crop = np.pad(crop, ((0, pad), (0, 0), (0, 0)), mode="edge")
            x = torch.from_numpy(crop.transpose(2, 0, 1)).float()[None] / 255.0
            x = x.to(device, non_blocking=True)
            logits, embeds = model(x)
            logits_np = logits[0, :, : y1 - y0].float().cpu().numpy()
            embeds_np = embeds[0, :, : y1 - y0].float().cpu().numpy()
            curves = instances_to_curves(
                logits_np,
                embeds_np,
                mask_thr=mask_thr,
                y_offset=y0,
            )
            all_curves.extend(curves)
            if len(all_curves) >= 300:
                break
    return all_curves[:300]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--ckpt", type=Path, default=CKPT / "best.pt")
    parser.add_argument("--out", type=Path, default=SUBMISSIONS / "submission.csv.zip")
    parser.add_argument("--limit", type=int, default=0, help="First N wells only")
    args = parser.parse_args()
    ensure_dirs()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not args.ckpt.exists():
        raise SystemExit(f"Missing checkpoint {args.ckpt}. Train first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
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

    print("indexing test images...")
    index = index_test_images(TEST)
    print(f"indexed {len(index)} images; running {len(df)} wells")

    rows = []
    for wid in tqdm(df["id"].astype(str).tolist(), desc="infer"):
        t0 = time.time()
        path = index.get(wid)
        if path is None:
            rows.append({"id": wid, "curves": "[]"})
            print(f"{wid}: missing image")
            continue
        img = load_rgb(path)
        curves = predict_well(
            model,
            img,
            device,
            tile_h=int(cfg.get("tile_h", 1280)),
            overlap=int(cfg.get("tile_overlap", 96)),
            mask_thr=float(cfg.get("mask_threshold", 0.35)),
        )
        rows.append({"id": wid, "curves": curves_to_json(curves)})
        print(f"{wid}: shape={img.shape} curves={len(curves)} sec={time.time()-t0:.1f}")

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
