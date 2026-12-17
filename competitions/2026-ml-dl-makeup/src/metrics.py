"""Competition metric: mean over tiles of mean IoU over cell classes present in GT or pred."""

from __future__ import annotations

import numpy as np

from paths import IGNORE_INDEX

CELL_CLASSES = (1, 2, 3)


def tile_mean_iou(truth: np.ndarray, pred: np.ndarray) -> float:
    """Per-tile score. Ignored pixels removed. Wall not scored."""
    valid = truth != IGNORE_INDEX
    truth = truth[valid]
    pred = pred[valid]

    present = set()
    for c in CELL_CLASSES:
        if (truth == c).any() or (pred == c).any():
            present.add(c)
    if not present:
        return 1.0

    ious = []
    for c in sorted(present):
        t = truth == c
        p = pred == c
        inter = np.logical_and(t, p).sum()
        union = np.logical_or(t, p).sum()
        ious.append(0.0 if union == 0 else float(inter) / float(union))
    return float(np.mean(ious))


def mean_tile_iou(truths: list[np.ndarray], preds: list[np.ndarray]) -> float:
    assert len(truths) == len(preds)
    if not truths:
        return float("nan")
    return float(np.mean([tile_mean_iou(t, p) for t, p in zip(truths, preds)]))
