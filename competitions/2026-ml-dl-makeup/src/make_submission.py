"""Pack preds/*.png (0-3 uint8, 384x384) into submission.csv — mirrors official script."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from rle import rle_encode
from paths import PREDS, SAMPLE_SUB, SUBMISSIONS, TILE


# Official CSV has 339 rows = 113 tiles × {small, medium, large} (wall not submitted).
SCORED_CLASSES = ((1, "small"), (2, "medium"), (3, "large"))


def pack(preds_dir: Path, out_csv: Path, sample_csv: Path | None = None) -> Path:
    rows = []
    tiles = sorted(preds_dir.glob("t*.png"))
    if not tiles:
        raise FileNotFoundError(f"No prediction PNGs in {preds_dir}")

    for path in tiles:
        arr = np.array(Image.open(path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape != (TILE, TILE):
            raise ValueError(f"{path.name}: expected {TILE}x{TILE} single-channel, got {arr.shape}")
        if int(arr.min()) < 0 or int(arr.max()) > 3:
            raise ValueError(f"{path.name}: values must be in 0..3, got [{arr.min()}, {arr.max()}]")
        tile_id = path.stem
        for cls_id, name in SCORED_CLASSES:
            binary = (arr == cls_id).astype(np.uint8)
            rows.append(
                {
                    "id": f"{tile_id}_{name}",
                    "predicted": rle_encode(binary) if binary.any() else "",
                }
            )

    df = pd.DataFrame(rows)
    if sample_csv and sample_csv.exists():
        sample = pd.read_csv(sample_csv)
        if list(df["id"]) != list(sample["id"]):
            # Keep official row order if ids match as sets
            df = df.set_index("id").reindex(sample["id"]).reset_index()
            if df["predicted"].isna().any():
                missing = df.loc[df["predicted"].isna(), "id"].tolist()
                raise ValueError(f"Missing prediction rows: {missing[:5]}...")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} rows from {len(tiles)} tiles)")
    return out_csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, default=PREDS)
    ap.add_argument("--out", type=Path, default=SUBMISSIONS / "submission.csv")
    ap.add_argument("--sample", type=Path, default=SAMPLE_SUB)
    args = ap.parse_args()
    pack(args.preds, args.out, args.sample)


if __name__ == "__main__":
    main()
