"""Build fast local crop cache (0.5x scale, 6-ch [RGB_min, RGB_mean]) with true JSON instance IDs & zone masks."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
REPO_TRAIN = ROOT / "data" / "train"
LOCAL_TRAIN = Path(r"C:\Users\akhil\AppData\Local\rogii_data\train")
DEFAULT_OUT = Path(r"C:\Users\akhil\AppData\Local\rogii_data\crop_cache_v1")


def find_csv(part: str) -> Path | None:
    name = f"train_curves_{part}.csv"
    for base in (REPO_TRAIN, LOCAL_TRAIN):
        p = base / name
        if p.exists():
            return p
    return None


def load_rgb(path: Path) -> np.ndarray:
    """Decode any ROGII TIFF (RGB, RGBA, 1-bit CCITT bool, 8-bit PALETTE, MINISWHITE) to uint8 RGB."""
    with tifffile.TiffFile(str(path)) as tf:
        pg = tf.pages[0]
        photo = int(pg.photometric)
        cmap = pg.colormap
        arr = tf.asarray()
    if photo == 3 and cmap is not None:
        lut = (cmap.T >> 8).astype(np.uint8) if cmap.max() > 255 else cmap.T.astype(np.uint8)
        arr = lut[arr.astype(np.int32)]
    else:
        if arr.dtype == np.bool_:
            arr = arr.astype(np.uint8) * 255
        elif arr.dtype == np.uint16:
            arr = (arr >> 8).astype(np.uint8)
        elif arr.dtype != np.uint8:
            mx = float(arr.max())
            arr = ((arr * 255.0) if mx <= 1.0 else arr).clip(0, 255).astype(np.uint8)
        if arr.ndim == 2:
            if photo == 0:  # MINISWHITE
                arr = 255 - arr
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] == 4:
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            arr = (arr[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(arr)


def downsample_2x_min_mean(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (H//2, W//2, 6) uint8 [RGB_min, RGB_mean]. Pure uint8 (no float64!)."""
    h, w, _ = rgb.shape
    h2, w2 = h // 2, w // 2
    r = rgb[: h2 * 2, : w2 * 2]
    r_min = np.minimum(r[0::2, 0::2], r[0::2, 1::2])
    np.minimum(r_min, r[1::2, 0::2], out=r_min)
    np.minimum(r_min, r[1::2, 1::2], out=r_min)
    r_mean = cv2.resize(r, (w2, h2), interpolation=cv2.INTER_AREA)
    out = np.empty((h2, w2, 6), dtype=np.uint8)
    out[..., :3] = r_min
    out[..., 3:6] = r_mean
    return out


def rasterize_crop_half(
    y0: int,
    x0: int,
    full_sz: int,
    curves: list,
    zones: list,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize true instance IDs (thickness=2), thin mask (thickness=1), and zone mask at 0.5x."""
    s = full_sz // 2
    inst = np.zeros((s, s), dtype=np.int16)
    thin = np.zeros((s, s), dtype=np.uint8)
    zmask = np.zeros((s, s), dtype=np.uint8)

    for z in zones:
        zx0 = max(0, int((z[0] - x0) * 0.5))
        zy0 = max(0, int((z[1] - y0) * 0.5))
        zx1 = min(s, int(np.ceil((z[2] - x0) * 0.5)))
        zy1 = min(s, int(np.ceil((z[3] - y0) * 0.5)))
        if zx1 > zx0 and zy1 > zy0:
            zmask[zy0:zy1, zx0:zx1] = 1

    pad = 16
    for ci, c in enumerate(curves, start=1):
        pts: list[list[int]] = []
        for p in c:
            if p is None:
                if len(pts) >= 2:
                    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(inst, [arr], False, int(ci), thickness=2, lineType=cv2.LINE_8)
                    cv2.polylines(thin, [arr], False, 1, thickness=1, lineType=cv2.LINE_8)
                pts = []
                continue
            fx, fy = p[0] - x0, p[1] - y0
            if -pad <= fx <= full_sz + pad and -pad <= fy <= full_sz + pad:
                pts.append([int(round(fx * 0.5)), int(round(fy * 0.5))])
            else:
                if len(pts) >= 2:
                    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(inst, [arr], False, int(ci), thickness=2, lineType=cv2.LINE_8)
                    cv2.polylines(thin, [arr], False, 1, thickness=1, lineType=cv2.LINE_8)
                pts = []
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(inst, [arr], False, int(ci), thickness=2, lineType=cv2.LINE_8)
            cv2.polylines(thin, [arr], False, 1, thickness=1, lineType=cv2.LINE_8)

    # Also build naive connected-component mask for optional comparison/ablation
    return inst, thin, zmask


def build_split(
    parts: list[str],
    out_dir: Path,
    full_sz: int,
    crops_per_well: int,
    seed: int,
    max_wells_per_part: int = 0,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = []
    idx = 0

    for part in parts:
        img_dir = LOCAL_TRAIN / f"train_images_{part}"
        csv_path = find_csv(part)
        if not img_dir.exists() or csv_path is None:
            print(f"Skip {part}: missing dir or csv")
            continue
        tifs = sorted(img_dir.glob("*.tif"))
        if max_wells_per_part > 0:
            tifs = tifs[:max_wells_per_part]
        tif_ids = {p.stem: p for p in tifs}
        print(f"[{part}] loading {csv_path.name} ({len(tif_ids)} local TIFFs)...", flush=True)
        df = pd.read_csv(csv_path, dtype={"id": str})
        df = df[df["id"].isin(tif_ids)].reset_index(drop=True)

        t0 = time.time()
        for wi, row in df.iterrows():
            wid = str(row["id"])
            try:
                img = load_rgb(tif_ids[wid])
            except Exception as e:
                print(f"  WARN {wid}: {e}")
                continue
            h, w = img.shape[:2]
            curves = json.loads(row["curves"]) if isinstance(row["curves"], str) else []
            zones = json.loads(row["zone"]) if isinstance(row["zone"], str) and row["zone"].strip() else []
            if not zones:
                continue

            # Collect candidate curve points inside zone (subsampled for fast sampling)
            c_pts = []
            for c in curves:
                step = max(1, len(c) // 40)
                for p in c[::step]:
                    if p is not None:
                        px, py = float(p[0]), float(p[1])
                        if 0 <= px < w and 0 <= py < h:
                            c_pts.append((px, py))

            # Ensure image padded if smaller than full_sz
            if h < full_sz or w < full_sz:
                pad_h = max(0, full_sz - h)
                pad_w = max(0, full_sz - w)
                img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                h, w = img.shape[:2]

            for _ in range(crops_per_well):
                if c_pts and rng.random() < 0.85:
                    px, py = c_pts[int(rng.integers(0, len(c_pts)))]
                    jx = int(rng.integers(-full_sz // 4, full_sz // 4 + 1))
                    jy = int(rng.integers(-full_sz // 4, full_sz // 4 + 1))
                    x0 = int(np.clip(px - full_sz // 2 + jx, 0, w - full_sz))
                    y0 = int(np.clip(py - full_sz // 2 + jy, 0, h - full_sz))
                else:
                    # Sample inside a random zone rect (hard negative / background inside zone)
                    z = zones[int(rng.integers(0, len(zones)))]
                    zx = rng.uniform(z[0], max(z[0] + 1, z[2]))
                    zy = rng.uniform(z[1], max(z[1] + 1, z[3]))
                    x0 = int(np.clip(zx - full_sz // 2, 0, w - full_sz))
                    y0 = int(np.clip(zy - full_sz // 2, 0, h - full_sz))

                # Align to even pixel
                x0 -= x0 % 2
                y0 -= y0 % 2
                crop_rgb = img[y0 : y0 + full_sz, x0 : x0 + full_sz]
                img6 = downsample_2x_min_mean(crop_rgb)
                inst, thin, zmask = rasterize_crop_half(y0, x0, full_sz, curves, zones)

                stem = f"{part}_{idx:05d}"
                np.savez(
                    out_dir / f"{stem}.npz",
                    img6=img6,
                    inst=inst,
                    thin=thin,
                    zone=zmask,
                )
                meta.append({
                    "stem": stem,
                    "well_id": wid,
                    "batch": part,
                    "pos_px": int((inst > 0).sum()),
                    "zone_px": int(zmask.sum()),
                })
                idx += 1

            if (wi + 1) % 15 == 0 or (wi + 1) == len(df):
                print(f"  [{part}] {wi+1}/{len(df)} wells -> {idx} crops ({time.time()-t0:.1f}s)", flush=True)

    (out_dir / "index.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--train-parts", type=str, default="b01,b02,b03,b06")
    ap.add_argument("--val-parts", type=str, default="b12")
    ap.add_argument("--full-size", type=int, default=1024)
    ap.add_argument("--train-crops", type=int, default=12)
    ap.add_argument("--val-crops", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    tr_parts = [s.strip() for s in args.train_parts.split(",") if s.strip()]
    va_parts = [s.strip() for s in args.val_parts.split(",") if s.strip()]

    tr_meta = build_split(tr_parts, args.out / "train", args.full_size, args.train_crops, seed=42)
    va_meta = build_split(va_parts, args.out / "val", args.full_size, args.val_crops, seed=123)
    print(f"Done in {time.time()-t0:.1f}s: train={len(tr_meta)} crops, val={len(va_meta)} crops")


if __name__ == "__main__":
    main()
