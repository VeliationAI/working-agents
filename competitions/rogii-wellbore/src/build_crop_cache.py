"""Prebuild RGB/mask/instance crops on a fast local disk for quick training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

from .dataset import find_batch_dirs, find_curves_csv, find_mask_dir, rasterize_curves
from .paths import TRAIN


def load_rgb(path: Path) -> np.ndarray:
    img = tifffile.imread(str(path))
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=str, default="1,2,3")
    parser.add_argument("--wells-per-batch", type=int, default=120)
    parser.add_argument("--crops-per-well", type=int, default=4)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "AppData" / "Local" / "rogii_crop_cache",
    )
    args = parser.parse_args()
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = []

    batch_dirs = find_batch_dirs(TRAIN)
    idx = 0
    for b in batches:
        img_dir = batch_dirs.get(b)
        csv_path = find_curves_csv(TRAIN, b)
        mask_dir = find_mask_dir(TRAIN, b)
        if img_dir is None or csv_path is None:
            print("skip", b)
            continue
        df = pd.read_csv(csv_path).head(args.wells_per_batch)
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"b{b:02d}"):
            wid = str(row["id"])
            matches = list(img_dir.glob(f"{wid}*"))
            if not matches:
                continue
            img = load_rgb(matches[0])
            h, w = img.shape[:2]
            if mask_dir is not None:
                mp = None
                for ext in (".png", ".tif"):
                    cand = mask_dir / f"{wid}{ext}"
                    if cand.exists():
                        mp = cand
                        break
                if mp is not None:
                    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        if m.shape[:2] != (h, w):
                            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                        n, labels = cv2.connectedComponents((m > 0).astype(np.uint8))
                        inst = labels.astype(np.int32)
                        mask = (m > 0).astype(np.float32)
                    else:
                        inst, mask = rasterize_curves(h, w, row["curves"])
                else:
                    inst, mask = rasterize_curves(h, w, row["curves"])
            else:
                inst, mask = rasterize_curves(h, w, row["curves"])

            ch = cw = args.size
            if h < ch or w < cw:
                continue
            ys, xs = np.where(mask > 0)
            for _ in range(args.crops_per_well):
                if len(ys) and np.random.rand() < 0.85:
                    pick = np.random.randint(0, len(ys))
                    y0 = int(np.clip(ys[pick] - ch // 2, 0, h - ch))
                    x0 = int(np.clip(xs[pick] - cw // 2, 0, w - cw))
                else:
                    y0 = np.random.randint(0, h - ch + 1)
                    x0 = np.random.randint(0, w - cw + 1)
                img_c = img[y0 : y0 + ch, x0 : x0 + cw]
                mask_c = mask[y0 : y0 + ch, x0 : x0 + cw]
                inst_c = inst[y0 : y0 + ch, x0 : x0 + cw]
                stem = f"{idx:06d}"
                np.savez_compressed(
                    out / f"{stem}.npz",
                    image=img_c,
                    mask=mask_c.astype(np.uint8),
                    inst=inst_c.astype(np.int16),
                )
                meta.append(stem)
                idx += 1

    (out / "index.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"Wrote {len(meta)} crops → {out}")


if __name__ == "__main__":
    main()
