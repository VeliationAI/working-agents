"""Self-contained Kaggle GPU inference for ROGII Wellbore Curve Tracing (EDA-v1)."""
from __future__ import annotations

import concurrent.futures as cf
import gc
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

# Ensure segmentation-models-pytorch & imagecodecs are available
for pkg, mod in [("segmentation-models-pytorch", "segmentation_models_pytorch"), ("imagecodecs", "imagecodecs")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)


def find_file(name: str, root: str = "/kaggle/input") -> Path:
    for d, dirs, files in os.walk(root):
        if name in files:
            return Path(d) / name
    raise FileNotFoundError(f"Could not find {name} under {root}")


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
            if photo == 0:
                arr = 255 - arr
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] == 4:
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            arr = (arr[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(arr)


def downsample_2x_min_mean(rgb: np.ndarray) -> np.ndarray:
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


class CurveNet(nn.Module):
    def __init__(self, backbone="resnet18", in_channels=6, embed_dim=8, arch="unet", slim_decoder=False):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        out_ch = 2 + embed_dim
        dec_ch = (128, 64, 32, 16, 16) if slim_decoder else (256, 128, 64, 32, 16)
        if arch == "unetpp":
            self.net = smp.UnetPlusPlus(encoder_name=backbone, encoder_weights=None, in_channels=in_channels,
                                        classes=out_ch, decoder_channels=dec_ch, activation=None)
        elif arch == "fpn":
            self.net = smp.FPN(encoder_name=backbone, encoder_weights=None, in_channels=in_channels,
                               classes=out_ch, activation=None)
        else:
            self.net = smp.Unet(encoder_name=backbone, encoder_weights=None, in_channels=in_channels,
                                classes=out_ch, decoder_channels=dec_ch, activation=None)

    def forward(self, x):
        out = self.net(x)
        return out[:, 0:1], out[:, 1:2], None


def _polyline_length(pts: list) -> float:
    total = 0.0
    prev = None
    for p in pts:
        if p is None:
            prev = None
            continue
        if prev is not None:
            total += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
    return total


def _simplify_rdp(pts: np.ndarray, eps: float = 1.0) -> list[list[int]]:
    if len(pts) <= 2:
        out = [[int(round(p[0])), int(round(p[1]))] for p in pts]
    else:
        simp = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, False).reshape(-1, 2)
        out = [[int(round(p[0])), int(round(p[1]))] for p in simp]
    dedup = [out[0]]
    for q in out[1:]:
        if q != dedup[-1]:
            dedup.append(q)
    return dedup


def simplify_curve_with_nulls(pts: list, eps: float = 1.0) -> list:
    out, seg = [], []
    for p in pts:
        if p is None:
            if seg:
                s = _simplify_rdp(np.asarray(seg, dtype=np.float32), eps)
                if len(s) >= 2:
                    if out:
                        out.append(None)
                    out.extend(s)
                seg = []
        else:
            seg.append(p)
    if seg:
        s = _simplify_rdp(np.asarray(seg, dtype=np.float32), eps)
        if len(s) >= 2:
            if out:
                out.append(None)
            out.extend(s)
    return out


def _cc_to_polyline_fast(sub_mask: np.ndarray, x_off: int, y_off: int, preserve_horiz: int = 5):
    ys, xs = np.nonzero(sub_mask)
    if len(ys) == 0:
        return [], 0.0, 0.0, 0.0, 0.0
    change = np.flatnonzero(np.diff(ys)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(ys)]))
    poly = []
    prev_x = None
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
                poly.append([xmin, y]); poly.append([xmax, y]); prev_x = xmax
            else:
                poly.append([xmax, y]); poly.append([xmin, y]); prev_x = xmin
    return poly, poly[0][0], poly[0][1], poly[-1][0], poly[-1][1]


def extract_curves_window_cc_link(
    prob: np.ndarray,
    rgb: np.ndarray,
    mask_thr: float = 0.55,
    min_prob: float = 0.62,
    max_gap_y: int = 380,
    max_gap_x: float = 90.0,
    w_dx: float = 1.6,
    w_dy: float = 0.14,
    w_color: float = 0.22,
    link_thr: float = 135.0,
    bridge_dy: int = 3,
    min_len_local: float = 55.0,
    morph_close_v: int = 0,
) -> list:
    mask_u8 = (prob >= mask_thr).astype(np.uint8)
    if mask_u8.sum() < 10:
        return []
    if morph_close_v >= 3:
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((morph_close_v, 1), dtype=np.uint8))
    nlab, cc, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if nlab <= 1:
        return []
    frags = []
    for i in range(1, nlab):
        if int(stats[i, cv2.CC_STAT_AREA]) < 10:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT]); y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        sub = (cc[y : y + h, x : x + w] == i)
        if float(prob[y : y + h, x : x + w][sub].mean()) < min_prob:
            continue
        poly, x0, y0, x1, y1 = _cc_to_polyline_fast(sub, x, y, preserve_horiz=5)
        if len(poly) < 2:
            continue
        plen = _polyline_length(poly)
        if plen < 6.0:
            continue
        sub_rgb = rgb[y : y + h, x : x + w][sub]
        if len(sub_rgb) > 200:
            sub_rgb = sub_rgb[:: len(sub_rgb) // 200]
        m_rgb = sub_rgb.mean(axis=0).astype(np.float32)
        frags.append((y0, x0, y1, x1, poly, m_rgb, plen))
    if not frags:
        return []
    frags.sort(key=lambda t: (t[0], t[1]))
    nf = len(frags)
    edges = []
    for i in range(nf):
        _, _, yi1, xi1, _, rgbi, _ = frags[i]
        for j in range(i + 1, nf):
            yj0, xj0, _, _, _, rgbj, _ = frags[j]
            dy = yj0 - yi1
            if dy < -2.0:
                continue
            if dy > max_gap_y:
                break
            dx = abs(xj0 - xi1)
            if dx > max_gap_x:
                continue
            c = w_dx * dx + w_dy * max(0.0, dy) + w_color * float(np.linalg.norm(rgbi - rgbj))
            if c <= link_thr:
                edges.append((c, i, j))
    edges.sort(key=lambda e: e[0])
    nxt = [-1] * nf; prv = [-1] * nf
    for _, i, j in edges:
        if nxt[i] == -1 and prv[j] == -1:
            nxt[i] = j; prv[j] = i
    curves = []
    for i in range(nf):
        if prv[i] != -1:
            continue
        poly, tot_len, cur = [], 0.0, i
        while cur != -1:
            yj0, xj0, _, _, fpoly, _, flen = frags[cur]
            if poly:
                last = poly[-1]
                dy, dx = yj0 - last[1], abs(xj0 - last[0])
                if dy > bridge_dy or dx > 6.0:
                    poly.append(None)
                else:
                    tot_len += math.hypot(dx, dy)
            poly.extend(fpoly); tot_len += flen; cur = nxt[cur]
        if tot_len >= min_len_local:
            curves.append(poly)
    return curves


def pack_curves_to_limit(window_curves: list, max_curves: int = 300) -> list:
    slots = []
    for win_idx, clist in sorted(window_curves, key=lambda t: t[0]):
        if not clist:
            continue
        items = []
        for c in clist:
            sc = simplify_curve_with_nulls(c, eps=1.0)
            pts_only = [p for p in sc if p is not None]
            if len(pts_only) >= 2:
                items.append((pts_only[0][0], pts_only[0][1], pts_only[-1][0], pts_only[-1][1], _polyline_length(sc), sc))
        if not items:
            continue
        avail = [si for si, s in enumerate(slots) if s["last_win"] < win_idx]
        used_s, used_i = set(), set()
        if avail:
            pairs = []
            for ii, (sx0, sy0, sx1, sy1, slen, sc) in enumerate(items):
                for si in avail:
                    s = slots[si]
                    if s["last_win"] == win_idx - 1 and (sy0 - s["last_y"]) <= 40:
                        dx = abs(sx0 - s["last_x"])
                        if dx <= 30:
                            pairs.append((dx, si, ii))
            pairs.sort(key=lambda t: t[0])
            for dx, si, ii in pairs:
                if si in used_s or ii in used_i:
                    continue
                used_s.add(si); used_i.add(ii)
                sx0, sy0, sx1, sy1, slen, sc = items[ii]
                s = slots[si]
                if (sy0 - s["last_y"]) > 4 or dx > 8:
                    s["pts"].append(None)
                s["pts"].extend(sc); s["last_win"] = win_idx; s["last_x"] = sx1; s["last_y"] = sy1; s["len"] += slen
        free = [si for si in avail if si not in used_s]
        for ii, (sx0, sy0, sx1, sy1, slen, sc) in enumerate(items):
            if ii in used_i:
                continue
            if free:
                si = free.pop(0); s = slots[si]
                s["pts"].append(None); s["pts"].extend(sc)
                s["last_win"] = win_idx; s["last_x"] = sx1; s["last_y"] = sy1; s["len"] += slen
            else:
                slots.append({"last_win": win_idx, "last_x": sx1, "last_y": sy1, "pts": list(sc), "len": slen})
    if len(slots) > max_curves:
        slots.sort(key=lambda s: -s["len"])
        slots = slots[:max_curves]
    return [s["pts"] for s in slots]


# CFG_PLACEHOLDER
CFG = {
    "ckpts": ["eda_v1_r18_6ch.pt"],
    "tta_hflip": True,
    "mask_thr": 0.50,
    "min_prob": 0.58,
    "max_gap_y": 400,
    "max_gap_x": 90.0,
    "w_color": 0.20,
    "link_thr": 130.0,
    "min_len": 90.0,
    "morph_close_v": 0,
    "tile_batch": 8,
}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    mean3 = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std3 = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    mean6 = torch.cat([mean3, mean3], dim=1)
    std6 = torch.cat([std3, std3], dim=1)

    import pathlib
    pathlib.WindowsPath = pathlib.PosixPath
    if hasattr(pathlib, "_local"):
        pathlib._local.WindowsPath = pathlib._local.PosixPath

    models = []
    for cname in CFG["ckpts"]:
        cp = find_file(cname)
        blob = torch.load(cp, map_location=device, weights_only=False)
        a = blob["args"]
        m = CurveNet(
            backbone=a["backbone"],
            in_channels=int(a["in_channels"]),
            embed_dim=int(a["embed_dim"]),
            arch=a.get("arch", "unet"),
            slim_decoder=bool(a.get("slim_decoder", False)),
        ).to(device)
        m.load_state_dict(blob["model"])
        m.eval()
        models.append((m, a))
        print(f"Loaded {cname}: {a['backbone']} ch={a['in_channels']} ep={blob.get('epoch')} val_dice={blob.get('val_dice_thick',0):.4f}", flush=True)

    sample_path = find_file("sample_submission.csv")
    sample = pd.read_csv(sample_path, dtype=str)
    ids = sample["id"].tolist()

    # Index test TIFFs (only inside competition/test dirs)
    index = {}
    for d, dirs, files in os.walk("/kaggle/input"):
        if "test_images" not in d:
            continue
        for fn in files:
            if fn.lower().endswith(".tif"):
                index[Path(fn).stem] = Path(d) / fn
    print(f"Expected {len(ids)} test wells, indexed {len(index)} TIFFs", flush=True)

    def predict_well(img: np.ndarray) -> list:
        h_full, w_full = img.shape[:2]
        img6 = downsample_2x_min_mean(img)
        h2, w2 = img6.shape[:2]
        win_h, pad_y = 800, 64
        n_wins = math.ceil(h2 / win_h)
        pw = (32 - w2 % 32) % 32
        padded = np.pad(img6, ((pad_y, pad_y + win_h), (0, pw), (0, 0)), mode="edge")
        tile_h = win_h + 2 * pad_y
        bs = CFG["tile_batch"]
        if w2 + pw > 1400:
            bs = 2
        elif w2 + pw > 960:
            bs = min(bs, 4)

        wc = []
        with torch.no_grad():
            for s_idx in range(0, n_wins, bs):
                e_idx = min(s_idx + bs, n_wins)
                tiles = [padded[wi * win_h : wi * win_h + tile_h] for wi in range(s_idx, e_idx)]
                x6 = torch.from_numpy(np.stack(tiles, axis=0)).permute(0, 3, 1, 2).float() / 255.0
                x6 = x6.to(device, non_blocking=True)
                x6_n = (x6 - mean6) / std6
                p_acc = None
                for m, a in models:
                    xin = x6_n if int(a["in_channels"]) == 6 else (x6[:, 3:6] - mean3) / std3
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                        lt, _, _ = m(xin)
                        p = torch.sigmoid(lt)
                        if CFG["tta_hflip"]:
                            lt_f, _, _ = m(torch.flip(xin, dims=[3]))
                            p = 0.5 * (p + torch.flip(torch.sigmoid(lt_f), dims=[3]))
                    p_f = p.float()
                    p_acc = p_f if p_acc is None else (p_acc + p_f)
                probs = (p_acc / len(models))[:, 0].cpu().numpy()
                for bi, wi in enumerate(range(s_idx, e_idx)):
                    vh = min(win_h, h2 - wi * win_h)
                    prob_w = probs[bi, pad_y : pad_y + vh, :w2]
                    rgb_w = img6[wi * win_h : wi * win_h + vh, :w2, 0:3]
                    lc = extract_curves_window_cc_link(
                        prob_w, rgb_w,
                        mask_thr=CFG["mask_thr"],
                        min_prob=CFG["min_prob"],
                        max_gap_y=CFG["max_gap_y"],
                        max_gap_x=CFG["max_gap_x"],
                        w_color=CFG["w_color"],
                        link_thr=CFG["link_thr"],
                        min_len_local=CFG["min_len"] * 0.5,
                        morph_close_v=CFG["morph_close_v"],
                    )
                    y0_full = wi * 1600
                    fc_list = []
                    for c in lc:
                        fc_list.append([
                            None if pt is None else [
                                min(w_full - 1.0, max(0.0, pt[0] * 2.0 + 0.5)),
                                min(h_full - 1.0, max(0.0, y0_full + pt[1] * 2.0 + 0.5)),
                            ] for pt in c
                        ])
                    wc.append((wi, fc_list))
        return pack_curves_to_limit(wc, max_curves=300)

    tmp_csv = Path("/kaggle/working/submission.csv")
    out_zip = Path("/kaggle/working/submission.csv.zip")
    t0 = time.time()
    n_c_list = []
    empty = 0
    max_c, max_p = 0, 0

    def _load_opt(wid: str):
        p = index.get(wid)
        return load_rgb(p) if p is not None else None

    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        f.write("id,curves\n")
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_load_opt, wid) for wid in ids[:2]]
            for i, wid in enumerate(ids):
                img = futs.pop(0).result()
                if i + 2 < len(ids):
                    futs.append(ex.submit(_load_opt, ids[i + 2]))
                if img is None:
                    curves = []
                else:
                    try:
                        curves = predict_well(img)
                    except Exception as e:
                        print(f"  ERR {wid}: {e}", flush=True)
                        curves = []
                    del img
                nc = len(curves)
                if nc == 0:
                    empty += 1
                max_c = max(max_c, nc)
                n_c_list.append(nc)
                s = json.dumps(curves, separators=(",", ":"))
                f.write(f'{wid},"{s}"\n')
                if (i + 1) % 50 == 0 or (i + 1) == len(ids):
                    dt = time.time() - t0
                    rate = (i + 1) / max(dt, 1e-3)
                    eta = (len(ids) - (i + 1)) / max(rate, 1e-3)
                    print(f"  {i+1}/{len(ids)} ({dt:.0f}s, {rate:.2f} w/s, ETA {eta/60:.1f}m, med_c={np.median(n_c_list):.0f}, max_c={max_c})", flush=True)
                if (i + 1) % 100 == 0:
                    gc.collect()

    print(f"Zipping {tmp_csv} ({tmp_csv.stat().st_size/1e6:.1f} MB) -> {out_zip}...", flush=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(tmp_csv, arcname="submission.csv")
    tmp_csv.unlink(missing_ok=True)
    print(f"DONE in {(time.time()-t0)/60:.2f} min | zip={out_zip.stat().st_size/1e6:.2f} MB | empty={empty} | max_c={max_c}", flush=True)


if __name__ == "__main__":
    main()
