"""Mask + embedding → instance polylines for Curve-PQ submission."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _mean_shift_labels(embeds: np.ndarray, mask: np.ndarray, bandwidth: float = 0.6) -> np.ndarray:
    """Greedy mean-shift style clustering on masked embedding pixels."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros(mask.shape, dtype=np.int32)
    feats = embeds[:, ys, xs].T  # N,C
    labels = np.full(len(ys), -1, dtype=np.int32)
    centers: list[np.ndarray] = []
    next_id = 1
    order = np.random.permutation(len(ys))
    for i in order:
        if labels[i] >= 0:
            continue
        f = feats[i]
        assigned = False
        for cid, c in enumerate(centers, start=1):
            if np.linalg.norm(f - c) < bandwidth:
                labels[i] = cid
                # online update
                n = np.sum(labels == cid)
                centers[cid - 1] = (c * (n - 1) + f) / n
                assigned = True
                break
        if not assigned:
            labels[i] = next_id
            centers.append(f.copy())
            next_id += 1
            if next_id > 300:
                break
    out = np.zeros(mask.shape, dtype=np.int32)
    out[ys, xs] = labels
    return out


def _skeleton_to_polyline(skel: np.ndarray) -> list[list[int]]:
    """Order skeleton pixels roughly by row (depth)."""
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return []
    pts = sorted(zip(ys.tolist(), xs.tolist()))  # (y, x)
    # Deduplicate consecutive duplicates
    poly: list[list[int]] = []
    last = None
    for y, x in pts:
        cur = [int(x), int(y)]
        if cur != last:
            poly.append(cur)
            last = cur
    return poly


def _split_gaps(poly: list[list[int]], max_jump: int = 8) -> list[Any]:
    """Insert null when consecutive points jump too far (broken dash)."""
    if not poly:
        return []
    out: list[Any] = [poly[0]]
    for a, b in zip(poly, poly[1:]):
        dist = abs(b[0] - a[0]) + abs(b[1] - a[1])
        if dist > max_jump:
            out.append(None)
        out.append(b)
    return out


def instances_to_curves(
    logits: np.ndarray,
    embeds: np.ndarray,
    mask_thr: float = 0.35,
    embed_bandwidth: float = 0.55,
    min_len: int = 50,
) -> list[list[Any]]:
    """logits/embeds: (1,H,W) / (C,H,W) numpy."""
    prob = 1 / (1 + np.exp(-logits[0]))
    mask = prob >= mask_thr
    # Remove tiny blobs first
    mask_u8 = mask.astype(np.uint8)
    nlab, cc, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    clean = np.zeros_like(mask_u8)
    for i in range(1, nlab):
        if stats[i, cv2.CC_STAT_AREA] >= 20:
            clean[cc == i] = 1
    if clean.sum() == 0:
        return []

    inst = _mean_shift_labels(embeds, clean.astype(bool), bandwidth=embed_bandwidth)
    curves: list[list[Any]] = []
    for uid in range(1, int(inst.max()) + 1):
        m = (inst == uid).astype(np.uint8)
        if m.sum() < min_len // 2:
            continue
        skel = skeletonize(m.astype(bool)).astype(np.uint8)
        poly = _skeleton_to_polyline(skel)
        if len(poly) < min_len // 4:
            continue
        # Resample densely along polyline
        dense: list[list[int]] = []
        for a, b in zip(poly, poly[1:]):
            n = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
            for t in range(n):
                x = int(round(a[0] + (b[0] - a[0]) * t / n))
                y = int(round(a[1] + (b[1] - a[1]) * t / n))
                if not dense or dense[-1] != [x, y]:
                    dense.append([x, y])
        dense.append(poly[-1])
        if len(dense) < min_len // 2:
            continue
        curves.append(_split_gaps(dense))
        if len(curves) >= 300:
            break
    return curves


def curves_to_json(curves: list[list[Any]]) -> str:
    return json.dumps(curves, separators=(",", ":"))
