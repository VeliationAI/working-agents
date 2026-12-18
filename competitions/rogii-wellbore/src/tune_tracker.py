"""Fast grid search over tracker post-processing params using cached window probs on b12 dev wells."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
META = ROOT / "data" / "meta"
REPO_TRAIN = ROOT / "data" / "train"
LOCAL_TRAIN = Path(r"C:\Users\akhil\AppData\Local\rogii_data\train")

sys.path.insert(0, str(META))
sys.path.insert(0, str(ROOT))

from src.eval_and_infer import load_models, predict_window_batch
from src.prep_cache_eda import downsample_2x_min_mean, load_rgb
from src.tracker import extract_curves_window_tracker, pack_curves_to_limit


def main() -> None:
    import metric

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=str, required=True)
    ap.add_argument("--n-wells", type=int, default=15)
    ap.add_argument("--thin-blend", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models([Path(s.strip()) for s in args.ckpts.split(",") if s.strip()], device)

    tifs = sorted((LOCAL_TRAIN / "train_images_b12").glob("*.tif"))
    # Pick medium-sized wells for fast tuning (avoid giant 200k-row well during grid search)
    tifs_sorted = sorted(tifs, key=lambda p: p.stat().st_size)[: args.n_wells + 5]
    # Take evenly spaced from those 20
    chosen = tifs_sorted[:: max(1, len(tifs_sorted) // args.n_wells)][: args.n_wells]
    tif_map = {p.stem: p for p in chosen}

    sol = pd.read_csv(REPO_TRAIN / "train_curves_b12.csv", dtype={"id": str})
    sol = sol[sol["id"].isin(tif_map)].reset_index(drop=True)
    sol["Usage"] = "Public"

    print(f"Precomputing model predictions for {len(sol)} b12 tuning wells...", flush=True)
    cached = {}
    t0 = time.time()
    for _, row in sol.iterrows():
        wid = row["id"]
        img = load_rgb(tif_map[wid])
        h_full, w_full = img.shape[:2]
        img6 = downsample_2x_min_mean(img)
        h2, w2 = img6.shape[:2]
        win_h, pad_y = 800, 64
        n_wins = math.ceil(h2 / win_h)
        pw = (32 - w2 % 32) % 32
        padded = np.pad(img6, ((pad_y, pad_y + win_h), (0, pw), (0, 0)), mode="edge")
        tile_h = win_h + 2 * pad_y
        wins_data = []
        bs = 1 if (w2 + pw > 1200) else 4
        for s_idx in range(0, n_wins, bs):
            e_idx = min(s_idx + bs, n_wins)
            tiles = [padded[wi * win_h : wi * win_h + tile_h] for wi in range(s_idx, e_idx)]
            probs, embs = predict_window_batch(models, tiles, device, use_thin_blend=args.thin_blend, need_emb=True)
            for bi, wi in enumerate(range(s_idx, e_idx)):
                vh = min(win_h, h2 - wi * win_h)
                pw_arr = (probs[bi, pad_y : pad_y + vh, :w2] * 255).astype(np.uint8)
                rgb_arr = img6[wi * win_h : wi * win_h + vh, :w2, 0:3].copy()
                emb_arr = embs[bi, :, pad_y : pad_y + vh, :w2].astype(np.float16) if embs is not None else None
                wins_data.append((wi, pw_arr, rgb_arr, emb_arr))
        cached[wid] = (h_full, w_full, wins_data)
    print(f"Precomputed in {time.time()-t0:.1f}s", flush=True)

    configs = [
        {"mask_thr": 0.35, "min_prob": 0.40, "link_thr": 50.0, "max_gap_y": 100, "w_color": 0.35, "w_emb": 18.0, "min_len": 50.0},
        {"mask_thr": 0.42, "min_prob": 0.48, "link_thr": 55.0, "max_gap_y": 120, "w_color": 0.35, "w_emb": 18.0, "min_len": 52.0},
        {"mask_thr": 0.50, "min_prob": 0.55, "link_thr": 55.0, "max_gap_y": 120, "w_color": 0.35, "w_emb": 18.0, "min_len": 55.0},
        {"mask_thr": 0.55, "min_prob": 0.60, "link_thr": 60.0, "max_gap_y": 140, "w_color": 0.35, "w_emb": 18.0, "min_len": 60.0},
        {"mask_thr": 0.45, "min_prob": 0.52, "link_thr": 80.0, "max_gap_y": 200, "w_color": 0.30, "w_emb": 22.0, "min_len": 60.0},
        {"mask_thr": 0.45, "min_prob": 0.52, "link_thr": 110.0, "max_gap_y": 260, "w_color": 0.25, "w_emb": 25.0, "min_len": 65.0},
        {"mask_thr": 0.45, "min_prob": 0.52, "link_thr": 40.0, "max_gap_y": 80, "w_color": 0.50, "w_emb": 12.0, "min_len": 55.0},
        {"mask_thr": 0.45, "min_prob": 0.55, "link_thr": 90.0, "max_gap_y": 220, "w_color": 0.25, "w_emb": 0.0, "min_len": 60.0},
        {"mask_thr": 0.50, "min_prob": 0.58, "link_thr": 95.0, "max_gap_y": 220, "w_color": 0.30, "w_emb": 20.0, "min_len": 75.0},
        {"mask_thr": 0.50, "min_prob": 0.62, "link_thr": 100.0, "max_gap_y": 250, "w_color": 0.30, "w_emb": 20.0, "min_len": 100.0},
    ]

    for ci, cfg in enumerate(configs, 1):
        t1 = time.time()
        rows = []
        for wid, (h_full, w_full, wins_data) in cached.items():
            wc = []
            for wi, pw_u8, rgb_arr, emb_f16 in wins_data:
                prob_w = pw_u8.astype(np.float32) / 255.0
                emb_w = emb_f16.astype(np.float32) if (emb_f16 is not None and cfg["w_emb"] > 0) else None
                lc = extract_curves_window_tracker(
                    prob_w, rgb_arr, emb_w,
                    mask_thr=cfg["mask_thr"],
                    max_gap_y=cfg["max_gap_y"],
                    w_color=cfg["w_color"],
                    w_emb=cfg["w_emb"],
                    link_cost_thr=cfg["link_thr"],
                    min_len_local=cfg["min_len"] * 0.5,
                    min_mean_prob=cfg["min_prob"],
                )
                y0_full = wi * 1600
                fc_list = []
                for c in lc:
                    fc = [None if p is None else [min(w_full - 1.0, max(0.0, p[0] * 2.0 + 0.5)), min(h_full - 1.0, max(0.0, y0_full + p[1] * 2.0 + 0.5))] for p in c]
                    fc_list.append(fc)
                wc.append((wi, fc_list))
            packed = pack_curves_to_limit(wc, max_curves=300)
            rows.append({"id": wid, "curves": json.dumps(packed, separators=(",", ":"))})
        sub_df = pd.DataFrame(rows)
        det = metric.score_per_well(sol, sub_df, "id", details=True, chunk=1600, n_jobs=1)
        vals = [v for v in det.values() if v is not None]
        sc = np.mean([v[0] for v in vals])
        pa = np.mean([v[1] for v in vals])
        mi = np.mean([v[2] for v in vals])
        sp = np.mean([v[3] for v in vals])
        print(f"[{ci:02d}] PQ={sc:.5f} (P={pa:.2f} M={mi:.2f} S={sp:.2f}) {time.time()-t1:.1f}s | {cfg}", flush=True)


if __name__ == "__main__":
    main()
