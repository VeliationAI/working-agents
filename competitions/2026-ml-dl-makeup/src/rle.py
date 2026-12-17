"""RLE encode/decode for competition submission masks (official-compatible)."""

from __future__ import annotations

import numpy as np


def rle_encode(mask: np.ndarray) -> str:
    """Fortran-order run-length encode of a binary mask."""
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def rle_decode(rle: str, shape: tuple[int, int]) -> np.ndarray:
    s = list(map(int, rle.split()))
    starts, lengths = s[0::2], s[1::2]
    starts = np.asarray(starts) - 1
    ends = starts + np.asarray(lengths)
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(shape, order="F")
