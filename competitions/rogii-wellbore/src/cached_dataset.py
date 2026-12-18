"""Fast training dataset from prebuilt npz crops on local disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CachedCropDataset(Dataset):
    def __init__(self, cache_dir: Path, augment: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        index_path = self.cache_dir / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing {index_path}. Run: python -m src.build_crop_cache")
        self.stems = json.loads(index_path.read_text(encoding="utf-8"))
        self.augment = augment
        print(f"CachedCropDataset: {len(self.stems)} crops from {self.cache_dir}")

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        path = self.cache_dir / f"{self.stems[idx]}.npz"
        data = np.load(path)
        img = data["image"]
        mask = data["mask"].astype(np.float32)
        inst = data["inst"].astype(np.int64)
        if self.augment and np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
            inst = np.ascontiguousarray(inst[:, ::-1])
        x = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        y = torch.from_numpy(mask[None])
        return x, y, torch.from_numpy(inst)
