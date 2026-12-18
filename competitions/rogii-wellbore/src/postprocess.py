"""Mask + embedding → instance polylines for Curve-PQ submission (fast path)."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _skeleton_to_polyline(skel: np.ndarray) -> list[list[int]]:
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return []
    # Group by row, take median x (curve-like vertical traces)
    order = np.argsort(ys)
    ys, xs = ys[order], xs[order]
    poly: list[list[int]] = []
    i = 0
    n = len(ys)
    while i < n:
        y = int(ys[i])
        j = i
        while j < n and int(ys[j]) == y:
            j += 1
        x = int(np.median(xs[i:j]))
        poly.append([x, y])
        i = j
    return poly


def _split_gaps(poly: list[list[int]], max_jump: int = 12) -> list[Any]:
    if not poly:
        return []
    out: list[Any] = [poly[0]]
    for a, b in zip(poly, poly[1:]):
        if abs(b[0] - a[0]) + abs(b[1] - a[1]) > max_jump:
            out.append(None)
        out.append(b)
    return out


def _cluster_by_embedding(
    embeds: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    bandwidth: float = 0.55,
    max_points: int = 8000,
) -> np.ndarray:
    """Fast subsampled clustering; returns label per input point (1..K)."""
    n = len(ys)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if n > max_points:
        sel = np.linspace(0, n - 1, max_points).astype(np.int64)
    else:
        sel = np.arange(n)
    feats = embeds[:, ys[sel], xs[sel]].T
    centers: list[np.ndarray] = []
    seed_labels = np.zeros(len(sel), dtype=np.int32)
    for i, f in enumerate(feats):
        best, best_d = -1, 1e9
        for cid, c in enumerate(centers, start=1):
            d = float(np.linalg.norm(f - c))
            if d < best_d:
                best_d, best = d, cid
        if best > 0 and best_d < bandwidth:
            seed_labels[i] = best
            n_c = int(np.sum(seed_labels == best))
            centers[best - 1] = (centers[best - 1] * (n_c - 1) + f) / n_c
        else:
            centers.append(f.copy())
            seed_labels[i] = len(centers)
            if len(centers) >= 40:
                # assign remaining to nearest
                for k in range(i + 1, len(sel)):
                    f2 = feats[k]
                    best, best_d = 1, 1e9
                    for cid, c in enumerate(centers, start=1):
                        d = float(np.linalg.norm(f2 - c))
                        if d < best_d:
                            best_d, best = d, cid
                    seed_labels[k] = best
                break

    if not centers:
        return np.ones(n, dtype=np.int32)
    means = np.stack(centers, axis=0)
    all_feats = embeds[:, ys, xs].T
    # chunked nearest-center assignment
    labels = np.zeros(n, dtype=np.int32)
    chunk = 50000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = ((all_feats[s:e, None, :] - means[None, :, :]) ** 2).sum(-1)
        labels[s:e] = d.argmin(axis=1).astype(np.int32) + 1
    return labels


def instances_to_curves(
    logits: np.ndarray,
    embeds: np.ndarray,
    mask_thr: float = 0.35,
    embed_bandwidth: float = 0.55,
    min_len: int = 50,
    y_offset: int = 0,
) -> list[list[Any]]:
    """logits/embeds: (1,H,W) / (C,H,W). y_offset shifts polyline rows to full-image coords."""
    prob = 1 / (1 + np.exp(-logits[0]))
    mask_u8 = (prob >= mask_thr).astype(np.uint8)
    if mask_u8.sum() == 0:
        return []

    # Morph open to kill speckles
    kernel = np.ones((3, 3), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)

    nlab, cc, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    curves: list[list[Any]] = []
    for i in range(1, nlab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < max(20, min_len // 3):
            continue
        component = cc == i
        ys, xs = np.where(component)
        # Split overlapping curves inside a blob via embeddings when large
        if area > 2000 and embeds is not None:
            local_labels = _cluster_by_embedding(embeds, ys, xs, bandwidth=embed_bandwidth)
            for lab in np.unique(local_labels):
                m = np.zeros_like(mask_u8)
                m[ys[local_labels == lab], xs[local_labels == lab]] = 1
                if m.sum() < min_len // 3:
                    continue
                skel = skeletonize(m.astype(bool))
                poly = _skeleton_to_polyline(skel)
                if len(poly) < min_len // 4:
                    continue
                if y_offset:
                    poly = [[p[0], p[1] + y_offset] for p in poly]
                curves.append(_split_gaps(poly))
                if len(curves) >= 300:
                    return curves
        else:
            skel = skeletonize(component)
            poly = _skeleton_to_polyline(skel)
            if len(poly) < min_len // 4:
                continue
            if y_offset:
                poly = [[p[0], p[1] + y_offset] for p in poly]
            curves.append(_split_gaps(poly))
            if len(curves) >= 300:
                break
    return curves


def curves_to_json(curves: list[list[Any]]) -> str:
    return json.dumps(curves, separators=(",", ":"))
