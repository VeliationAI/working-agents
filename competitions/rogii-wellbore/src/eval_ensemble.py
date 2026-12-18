"""Evaluate eda_v2_r34_6ch alone and (eda_v1 + eda_v2) 50/50 ensemble on the exact 15 b12 wells."""
from __future__ import annotations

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

from src.cc_link import extract_curves_window_cc_link, pack_curves_to_limit
from src.eval_and_infer import load_models, predict_window_batch
from src.prep_cache_eda import downsample_2x_min_mean, load_rgb


def main() -> None:
    import metric

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    m2 = load_models([ROOT / "checkpoints/eda_v2_r34_6ch.pt"], device)

    tifs = sorted((LOCAL_TRAIN / "train_images_b12").glob("*.tif"))[:15]
    tif_map = {p.stem: p for p in tifs}
    sol = pd.read_csv(REPO_TRAIN / "train_curves_b12.csv", dtype={"id": str})
    sol = sol[sol["id"].isin(tif_map)].reset_index(drop=True)
    sol["Usage"] = "Public"

    c1 = Path(r"C:\Users\akhil\AppData\Local\rogii_data\val15_probs")
    c2 = Path(r"C:\Users\akhil\AppData\Local\rogii_data\val15_probs_v2")
    c2.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    meta = []
    for i, wid in enumerate(sol["id"].tolist()):
        out_p = c2 / f"{wid}.npz"
        if out_p.exists():
            d = np.load(out_p)
            meta.append((wid, int(d["h_full"]), int(d["w_full"])))
            continue
        img = load_rgb(tif_map[wid])
        h_full, w_full = img.shape[:2]
        img6 = downsample_2x_min_mean(img)
        del img
        h2, w2 = img6.shape[:2]
        win_h, pad_y = 800, 64
        n_wins = math.ceil(h2 / win_h)
        pw = (32 - w2 % 32) % 32
        padded = np.pad(img6, ((pad_y, pad_y + win_h), (0, pw), (0, 0)), mode="edge")
        tile_h = win_h + 2 * pad_y
        prob_full = np.empty((h2, w2), dtype=np.uint8)
        bs = 1 if (w2 + pw > 1200) else 4
        for s_idx in range(0, n_wins, bs):
            e_idx = min(s_idx + bs, n_wins)
            tiles = [padded[wi * win_h : wi * win_h + tile_h] for wi in range(s_idx, e_idx)]
            probs, _ = predict_window_batch(m2, tiles, device, need_emb=False)
            for bi, wi in enumerate(range(s_idx, e_idx)):
                vh = min(win_h, h2 - wi * win_h)
                prob_full[wi * win_h : wi * win_h + vh] = (probs[bi, pad_y : pad_y + vh, :w2] * 255.0).clip(0, 255).astype(np.uint8)
        np.savez(out_p, prob=prob_full, h_full=h_full, w_full=w_full)
        meta.append((wid, h_full, w_full))
        print(f"  cached v2 {i+1}/15 {wid} ({time.time()-t0:.1f}s)", flush=True)

    tests = [
        ("eda_v2_only_cfg6", 0.0, 1.0, {"mask_thr": 0.50, "min_prob": 0.60, "link_thr": 160, "max_gap_y": 500, "max_gap_x": 110, "w_color": 0.18, "min_len": 140, "morph_close_v": 3}),
        ("ens_50_50_cfg6",   0.5, 0.5, {"mask_thr": 0.50, "min_prob": 0.60, "link_thr": 160, "max_gap_y": 500, "max_gap_x": 110, "w_color": 0.18, "min_len": 140, "morph_close_v": 3}),
        ("ens_50_50_tight",  0.5, 0.5, {"mask_thr": 0.52, "min_prob": 0.62, "link_thr": 180, "max_gap_y": 550, "max_gap_x": 115, "w_color": 0.18, "min_len": 180, "morph_close_v": 3}),
        ("ens_50_50_thr55",  0.5, 0.5, {"mask_thr": 0.55, "min_prob": 0.65, "link_thr": 170, "max_gap_y": 520, "max_gap_x": 110, "w_color": 0.18, "min_len": 160, "morph_close_v": 3}),
    ]
    log_p = ROOT / "logs/ensemble_eval.log"
    for name, w1, w2, cfg in tests:
        t1 = time.time()
        rows = []
        for wid, h_full, w_full in meta:
            d1 = np.load(c1 / f"{wid}.npz")
            rf = d1["rgb"]
            if w1 == 0.0:
                pf = np.load(c2 / f"{wid}.npz")["prob"].astype(np.float32) * (1.0 / 255.0)
            else:
                p1 = d1["prob"].astype(np.float32) * (1.0 / 255.0)
                p2 = np.load(c2 / f"{wid}.npz")["prob"].astype(np.float32) * (1.0 / 255.0)
                pf = w1 * p1 + w2 * p2
            h2, ww2 = pf.shape
            n_wins = math.ceil(h2 / 800)
            wc = []
            for wi in range(n_wins):
                ya, yb = wi * 800, min(h2, (wi + 1) * 800)
                lc = extract_curves_window_cc_link(
                    pf[ya:yb], rf[ya:yb], None,
                    mask_thr=cfg["mask_thr"],
                    min_prob=cfg["min_prob"],
                    max_gap_y=cfg["max_gap_y"],
                    max_gap_x=cfg["max_gap_x"],
                    w_color=cfg["w_color"],
                    w_emb=0.0,
                    link_thr=cfg["link_thr"],
                    min_len_local=cfg["min_len"] * 0.5,
                    morph_close_v=cfg["morph_close_v"],
                )
                y0_full = wi * 1600
                fc_list = []
                for c in lc:
                    fc_list.append([None if p is None else [min(w_full - 1.0, max(0.0, p[0] * 2.0 + 0.5)), min(h_full - 1.0, max(0.0, y0_full + p[1] * 2.0 + 0.5))] for p in c])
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
        line = f"{name:18s} | PQ={sc:.5f} (P={pa:.2f} M={mi:.2f} S={sp:.2f}) {time.time()-t1:.1f}s"
        print(line, flush=True)
        with open(log_p, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")


if __name__ == "__main__":
    main()
