"""Fast bounding-box CC extraction + EDA-driven vertical-gap linking & horizontal-spike preservation."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .tracker import _polyline_length, simplify_curve_with_nulls, pack_curves_to_limit


def _cc_to_polyline_fast(
    sub_mask: np.ndarray,
    x_off: int,
    y_off: int,
    preserve_horiz: int = 5,
) -> tuple[list[list[float]], float, float, float, float]:
    """Convert a tight binary bounding box (h, w) of 1 CC into a polyline in window coords.

    For normal vertical rows (width <= preserve_horiz), emit [x_mid, y].
    For wide horizontal rows (width > preserve_horiz), emit [x_enter, y], [x_exit, y]
    preserving sharp horizontal spikes without shattering the curve.
    """
    ys, xs = np.nonzero(sub_mask)
    if len(ys) == 0:
        return [], 0.0, 0.0, 0.0, 0.0
    # np.nonzero is already sorted by y (row-major)!
    # Find row boundaries in O(N) vectorized
    change = np.flatnonzero(np.diff(ys)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(ys)]))

    poly: list[list[float]] = []
    prev_x: float | None = None
    for s, e in zip(starts, ends):
        y = float(ys[s] + y_off)
        x_row = xs[s:e]
        xmin = float(x_row[0] + x_off)
        xmax = float(x_row[-1] + x_off)
        if xmax - xmin <= preserve_horiz:
            xm = 0.5 * (xmin + xmax)
            poly.append([xm, y])
            prev_x = xm
        else:
            if prev_x is None or abs(prev_x - xmin) <= abs(prev_x - xmax):
                poly.append([xmin, y])
                poly.append([xmax, y])
                prev_x = xmax
            else:
                poly.append([xmax, y])
                poly.append([xmin, y])
                prev_x = xmin
    return poly, poly[0][0], poly[0][1], poly[-1][0], poly[-1][1]


def extract_curves_window_cc_link(
    prob: np.ndarray,
    rgb: np.ndarray,
    embeds: np.ndarray | None = None,
    mask_thr: float = 0.50,
    min_prob: float = 0.52,
    min_frag_area: int = 10,
    min_frag_len: float = 6.0,
    max_gap_y: int = 240,
    max_gap_x: float = 55.0,
    w_dx: float = 1.6,
    w_dy: float = 0.14,
    w_color: float = 0.28,
    w_emb: float = 14.0,
    link_thr: float = 70.0,
    bridge_dy: int = 3,
    min_len_local: float = 35.0,
    preserve_horiz: int = 5,
    morph_close_v: int = 0,
) -> list[list[Any]]:
    """Fast (~3 ms/window) CC extraction + global 1-to-1 linking across vertical dashed/broken gaps."""
    mask_u8 = (prob >= mask_thr).astype(np.uint8)
    if mask_u8.sum() < min_frag_area:
        return []
    if morph_close_v >= 3:
        k = np.ones((morph_close_v, 1), dtype=np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)

    nlab, cc, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if nlab <= 1:
        return []

    frags = []  # (y0, x0, y1, x1, poly, mean_rgb, mean_emb, plen)
    for i in range(1, nlab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_frag_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        sub = (cc[y : y + h, x : x + w] == i)
        sub_p = prob[y : y + h, x : x + w]
        mp = float(sub_p[sub].mean())
        if mp < min_prob:
            continue

        poly, x0, y0, x1, y1 = _cc_to_polyline_fast(sub, x, y, preserve_horiz=preserve_horiz)
        if len(poly) < 2:
            continue
        plen = _polyline_length(poly)
        if plen < min_frag_len:
            continue

        # Mean dark-ink RGB inside the component (subsample if huge)
        sub_rgb = rgb[y : y + h, x : x + w][sub]
        if len(sub_rgb) > 200:
            sub_rgb = sub_rgb[:: len(sub_rgb) // 200]
        m_rgb = sub_rgb.mean(axis=0).astype(np.float32)

        m_emb = None
        if embeds is not None and w_emb > 0:
            sub_e = embeds[:, y : y + h, x : x + w][:, sub]
            if sub_e.shape[1] > 200:
                sub_e = sub_e[:, :: sub_e.shape[1] // 200]
            v = sub_e.mean(axis=1).astype(np.float32)
            vn = float(np.linalg.norm(v))
            m_emb = v / vn if vn > 1e-6 else v

        frags.append((y0, x0, y1, x1, poly, m_rgb, m_emb, plen))

    if not frags:
        return []

    frags.sort(key=lambda t: (t[0], t[1]))
    nf = len(frags)

    # Global greedy 1-to-1 linking of fragment pairs (a -> b) where 0 <= y0(b) - y1(a) <= max_gap_y
    edges: list[tuple[float, int, int]] = []
    for i in range(nf):
        _, _, yi1, xi1, _, rgbi, embi, _ = frags[i]
        for j in range(i + 1, nf):
            yj0, xj0, _, _, _, rgbj, embj, _ = frags[j]
            dy = yj0 - yi1
            if dy < -2.0:
                continue
            if dy > max_gap_y:
                break
            dx = abs(xj0 - xi1)
            if dx > max_gap_x:
                continue
            c = w_dx * dx + w_dy * max(0.0, dy) + w_color * float(np.linalg.norm(rgbi - rgbj))
            if embi is not None and embj is not None:
                c += w_emb * float(np.linalg.norm(embi - embj))
            if c <= link_thr:
                edges.append((c, i, j))

    edges.sort(key=lambda e: e[0])
    nxt = [-1] * nf
    prv = [-1] * nf
    for _, i, j in edges:
        if nxt[i] == -1 and prv[j] == -1:
            nxt[i] = j
            prv[j] = i

    curves: list[list[Any]] = []
    for i in range(nf):
        if prv[i] != -1:
            continue
        poly: list[Any] = []
        tot_len = 0.0
        cur = i
        while cur != -1:
            yj0, xj0, _, _, fpoly, _, _, flen = frags[cur]
            if poly:
                last = poly[-1]
                dy = yj0 - last[1]
                dx = abs(xj0 - last[0])
                if dy > bridge_dy or dx > 6.0:
                    poly.append(None)
                else:
                    tot_len += math.hypot(dx, dy)
            poly.extend(fpoly)
            tot_len += flen
            cur = nxt[cur]
        if tot_len >= min_len_local:
            curves.append(poly)
    return curves
