"""Evaluate exact ens-v2 config (min_len=200, thr=0.55, link=180, morph=3) + min_len=260 on 15 b12 wells."""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
sys.path.insert(0, str(ROOT / "data/meta"))
sys.path.insert(0, str(ROOT))
import metric
from src.cc_link import extract_curves_window_cc_link, pack_curves_to_limit

tifs = sorted((Path(r"C:\Users\akhil\AppData\Local\rogii_data\train\train_images_b12")).glob("*.tif"))[:15]
ids = [p.stem for p in tifs]
sol = pd.read_csv(ROOT / "data/train/train_curves_b12.csv", dtype={"id": str})
sol = sol[sol["id"].isin(ids)].reset_index(drop=True)
sol["Usage"] = "Public"
c1 = Path(r"C:\Users\akhil\AppData\Local\rogii_data\val15_probs")
c2 = Path(r"C:\Users\akhil\AppData\Local\rogii_data\val15_probs_v2")

for name, min_len in [("ens_50_50_ml200", 200.0), ("ens_50_50_ml260", 260.0)]:
    t0 = time.time()
    rows = []
    for wid in sol["id"].tolist():
        d1 = np.load(c1 / f"{wid}.npz")
        d2 = np.load(c2 / f"{wid}.npz")
        h_full, w_full = int(d1["h_full"]), int(d1["w_full"])
        pf = 0.5 * (d1["prob"].astype(np.float32) + d2["prob"].astype(np.float32)) * (1.0 / 255.0)
        rf = d1["rgb"]
        h2, _ = pf.shape
        wc = []
        for wi in range(math.ceil(h2 / 800)):
            ya, yb = wi * 800, min(h2, (wi + 1) * 800)
            lc = extract_curves_window_cc_link(
                pf[ya:yb], rf[ya:yb], None,
                mask_thr=0.55, min_prob=0.65, max_gap_y=550, max_gap_x=115.0,
                w_color=0.18, w_emb=0.0, link_thr=180.0, min_len_local=min_len * 0.5, morph_close_v=3,
            )
            y0_full = wi * 1600
            fc_list = [[None if p is None else [min(w_full - 1.0, max(0.0, p[0] * 2.0 + 0.5)), min(h_full - 1.0, max(0.0, y0_full + p[1] * 2.0 + 0.5))] for p in c] for c in lc]
            wc.append((wi, fc_list))
        rows.append({"id": wid, "curves": json.dumps(pack_curves_to_limit(wc, max_curves=300), separators=(",", ":"))})
    det = metric.score_per_well(sol, pd.DataFrame(rows), "id", details=True, chunk=1600, n_jobs=1)
    vals = [v for v in det.values() if v is not None]
    line = f"{name:18s} | PQ={np.mean([v[0] for v in vals]):.5f} (P={np.mean([v[1] for v in vals]):.2f} M={np.mean([v[2] for v in vals]):.2f} S={np.mean([v[3] for v in vals]):.2f}) {time.time()-t0:.1f}s"
    print(line, flush=True)
    with open(ROOT / "logs/ensemble_eval.log", "a", encoding="utf-8") as lf:
        lf.write(line + "\n")
