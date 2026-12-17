"""Dataset: random 384 crops from full SEM images (labels carry full-cell size)."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from paths import IGNORE_INDEX, TILE, TRAIN_IMAGES, TRAIN_LABELS


def list_train_pairs(images_dir: Path = TRAIN_IMAGES, labels_dir: Path = TRAIN_LABELS) -> list[tuple[Path, Path]]:
    if not images_dir.exists():
        return []
    pairs = []
    for img in sorted(images_dir.glob("*")):
        if img.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        lab = labels_dir / img.name
        if not lab.exists():
            # try stem match
            cands = list(labels_dir.glob(img.stem + ".*"))
            if not cands:
                continue
            lab = cands[0]
        pairs.append((img, lab))
    return pairs


def train_aug(size: int = TILE) -> A.Compose:
    return A.Compose(
        [
            A.RandomCrop(size, size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.75),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.CLAHE(p=0.3),
            A.RandomBrightnessContrast(p=0.4),
            A.GaussNoise(p=0.2),
        ]
    )


def val_aug(size: int = TILE) -> A.Compose:
    # Center-ish crop via PadIfNeeded + CenterCrop for variable sizes
    return A.Compose(
        [
            A.PadIfNeeded(size, size, border_mode=cv2.BORDER_REFLECT_101),
            A.CenterCrop(size, size),
        ]
    )


class FoamSegDataset(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], transform: A.Compose | None, train: bool = True):
        self.pairs = pairs
        self.transform = transform
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        ipath, lpath = self.pairs[idx]
        image = cv2.imread(str(ipath), cv2.IMREAD_GRAYSCALE)
        label = cv2.imread(str(lpath), cv2.IMREAD_UNCHANGED)
        if image is None or label is None:
            raise FileNotFoundError(f"Failed to read {ipath} / {lpath}")
        if label.ndim == 3:
            label = label[..., 0]
        if image.shape != label.shape:
            label = cv2.resize(label, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Ensure crop possible
        h, w = image.shape
        if h < TILE or w < TILE:
            pad_h = max(0, TILE - h)
            pad_w = max(0, TILE - w)
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            label = cv2.copyMakeBorder(label, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=IGNORE_INDEX)

        if self.transform is not None:
            out = self.transform(image=image, mask=label)
            image, label = out["image"], out["mask"]

        # 3-channel for ImageNet-pretrained encoders
        x = np.stack([image, image, image], axis=0).astype(np.float32) / 255.0
        y = label.astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y), ipath.name


class TestTileDataset(Dataset):
    def __init__(self, image_dir: Path):
        self.paths = sorted(image_dir.glob("t*.png"))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        if image.shape != (TILE, TILE):
            image = cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_AREA)
        x = np.stack([image, image, image], axis=0).astype(np.float32) / 255.0
        return torch.from_numpy(x), path.stem
