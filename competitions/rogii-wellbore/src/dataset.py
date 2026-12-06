"""Crop dataset from ROGII train TIFF + mask PNGs / curve CSVs."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import Dataset


def load_rgb(path: Path) -> np.ndarray:
    img = tifffile.imread(str(path))
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def rasterize_curves(h: int, w: int, curves_json: str, thickness: int = 2) -> np.ndarray:
    """Return (instance_id_map, binary_mask). instance ids start at 1."""
    curves = json.loads(curves_json) if isinstance(curves_json, str) else curves_json
    inst = np.zeros((h, w), dtype=np.int32)
    for i, curve in enumerate(curves, start=1):
        pts: list[list[int]] = []
        for p in curve:
            if p is None:
                if len(pts) >= 2:
                    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(inst, [arr], False, int(i), thickness, lineType=cv2.LINE_8)
                pts = []
                continue
            x, y = int(p[0]), int(p[1])
            if 0 <= x < w and 0 <= y < h:
                pts.append([x, y])
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(inst, [arr], False, int(i), thickness, lineType=cv2.LINE_8)
    mask = (inst > 0).astype(np.float32)
    return inst, mask


def find_batch_dirs(train_root: Path) -> dict[int, Path]:
    """Map batch number -> images directory."""
    out: dict[int, Path] = {}
    for p in train_root.rglob("train_images_b*"):
        if p.is_dir():
            try:
                n = int(p.name.split("_b")[-1])
                out[n] = p
            except ValueError:
                continue
    return out


def find_curves_csv(train_root: Path, batch: int) -> Path | None:
    for p in train_root.rglob(f"train_curves_b{batch:02d}.csv"):
        return p
    for p in train_root.rglob(f"train_curves_b{batch}.csv"):
        return p
    return None


def find_mask_dir(train_root: Path, batch: int) -> Path | None:
    for p in train_root.rglob(f"train_masks_b{batch:02d}"):
        if p.is_dir():
            return p
    for p in train_root.rglob(f"train_masks_b{batch}"):
        if p.is_dir():
            return p
    return None


class WellCropDataset(Dataset):
    def __init__(
        self,
        train_root: Path,
        batches: list[int],
        crop_h: int = 512,
        crop_w: int = 512,
        crops_per_well: int = 8,
        augment: bool = True,
    ) -> None:
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.crops_per_well = crops_per_well
        self.augment = augment
        self.items: list[tuple[Path, Path | None, str]] = []

        batch_dirs = find_batch_dirs(train_root)
        for b in batches:
            img_dir = batch_dirs.get(b)
            csv_path = find_curves_csv(train_root, b)
            mask_dir = find_mask_dir(train_root, b)
            if img_dir is None or csv_path is None:
                print(f"skip batch {b}: missing images or curves csv")
                continue
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                wid = str(row["id"])
                img_path = None
                for ext in (".tif", ".tiff", ".png"):
                    cand = img_dir / f"{wid}{ext}"
                    if cand.exists():
                        img_path = cand
                        break
                if img_path is None:
                    matches = list(img_dir.glob(f"{wid}*"))
                    if matches:
                        img_path = matches[0]
                if img_path is None:
                    continue
                mpath = None
                if mask_dir is not None:
                    for ext in (".png", ".tif"):
                        cand = mask_dir / f"{wid}{ext}"
                        if cand.exists():
                            mpath = cand
                            break
                self.items.append((img_path, mpath, row["curves"]))

        self.index = [(i, c) for i in range(len(self.items)) for c in range(crops_per_well)]
        print(f"WellCropDataset: {len(self.items)} wells, {len(self.index)} crops")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        well_i, _ = self.index[idx]
        img_path, mask_path, curves = self.items[well_i]
        img = load_rgb(img_path)
        h, w = img.shape[:2]
        if mask_path is not None:
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is None:
                inst, mask = rasterize_curves(h, w, curves)
            else:
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (m > 0).astype(np.float32)
                # Approximate instances from connected components of the mask.
                n, labels = cv2.connectedComponents((m > 0).astype(np.uint8))
                inst = labels.astype(np.int32)
        else:
            inst, mask = rasterize_curves(h, w, curves)

        ch, cw = self.crop_h, self.crop_w
        if h < ch or w < cw:
            pad_h = max(0, ch - h)
            pad_w = max(0, cw - w)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant")
            inst = np.pad(inst, ((0, pad_h), (0, pad_w)), mode="constant")
            h, w = img.shape[:2]

        # Bias crops toward annotated pixels when possible.
        ys, xs = np.where(mask > 0)
        if len(ys) > 0 and np.random.rand() < 0.8:
            pick = np.random.randint(0, len(ys))
            y0 = int(np.clip(ys[pick] - ch // 2, 0, h - ch))
            x0 = int(np.clip(xs[pick] - cw // 2, 0, w - cw))
        else:
            y0 = np.random.randint(0, h - ch + 1)
            x0 = np.random.randint(0, w - cw + 1)

        img_c = img[y0 : y0 + ch, x0 : x0 + cw]
        mask_c = mask[y0 : y0 + ch, x0 : x0 + cw]
        inst_c = inst[y0 : y0 + ch, x0 : x0 + cw]

        if self.augment and np.random.rand() < 0.5:
            img_c = np.ascontiguousarray(img_c[:, ::-1])
            mask_c = np.ascontiguousarray(mask_c[:, ::-1])
            inst_c = np.ascontiguousarray(inst_c[:, ::-1])

        x = torch.from_numpy(img_c.transpose(2, 0, 1)).float() / 255.0
        y = torch.from_numpy(mask_c[None]).float()
        inst_t = torch.from_numpy(inst_c.astype(np.int64))
        return x, y, inst_t
