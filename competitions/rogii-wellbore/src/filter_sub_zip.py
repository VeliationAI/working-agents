"""Fast per-1600-row-window length post-filter for any ROGII submission.csv.zip, plus CV test."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")


def _seg_len(pts: list) -> float:
    tot = 0.0
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i - 1][0]
        dy = pts[i][1] - pts[i - 1][1]
        tot += math.hypot(dx, dy)
    return tot


def filter_well_curves_by_window_len(curves: list, min_len: float, chunk: int = 1600) -> list:
    """Drop contiguous null-separated segments belonging to a single 1600-row window whose
    total length inside that window is < min_len. Preserves curves that span multiple windows."""
    if min_len <= 0:
        return curves
    out_curves = []
    for c in curves:
        # Split on None into contiguous runs
        runs: list[list[list[int]]] = []
        cur: list[list[int]] = []
        for pt in c:
            if pt is None:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
            else:
                cur.append(pt)
        if len(cur) >= 2:
            runs.append(cur)
        if not runs:
            continue

        # Measure each run's length and which 1600-row windows it touches
        win_len: dict[int, float] = {}
        run_info = []
        for r in runs:
            w0 = int(r[0][1]) // chunk
            w1 = int(r[-1][1]) // chunk
            ln = _seg_len(r)
            run_info.append((r, w0, w1, ln))
            if w0 == w1:
                win_len[w0] = win_len.get(w0, 0.0) + ln
            else:
                # Spans multiple windows — accumulate into both endpoints
                win_len[w0] = win_len.get(w0, 0.0) + ln
                win_len[w1] = win_len.get(w1, 0.0) + ln

        kept_pts: list = []
        for r, w0, w1, ln in run_info:
            # Keep if the curve's total length in this window meets min_len
            eff = win_len.get(w0, ln) if w0 == w1 else max(win_len.get(w0, ln), win_len.get(w1, ln))
            if eff >= min_len:
                if kept_pts:
                    kept_pts.append(None)
                kept_pts.extend(r)
        if kept_pts:
            out_curves.append(kept_pts)
    return out_curves


def filter_zip(src_zip: Path, dst_zip: Path, min_len: float) -> dict:
    with zipfile.ZipFile(src_zip, "r") as zf:
        with zf.open("submission.csv") as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
    tmp_csv = dst_zip.with_suffix(".tmp.csv")
    empty = 0
    kept_c, orig_c = 0, 0
    with open(tmp_csv, "w", encoding="utf-8", newline="") as out:
        out.write("id,curves\n")
        for wid, s in zip(df["id"].tolist(), df["curves"].tolist()):
            curves = json.loads(s)
            orig_c += len(curves)
            fc = filter_well_curves_by_window_len(curves, min_len=min_len)
            kept_c += len(fc)
            if not fc:
                empty += 1
            out.write(f'{wid},"{json.dumps(fc, separators=(",", ":"))}"\n')
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(tmp_csv, arcname="submission.csv")
    tmp_csv.unlink(missing_ok=True)
    return {"orig_curves": orig_c, "kept_curves": kept_c, "empty": empty, "size_mb": round(dst_zip.stat().st_size / 1e6, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, help="Input submission.csv.zip")
    ap.add_argument("--dst", type=Path, help="Output submission.csv.zip")
    ap.add_argument("--min-len", type=float, default=300.0)
    ap.add_argument("--cv-sweep", action="store_true")
    ap.add_argument("--mls", type=str, default="200,320,420,550")
    args = ap.parse_args()

    if args.cv_sweep:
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

        # Extract once with exact ens-v2 params (min_len=200)
        t0 = time.time()
        base_curves = {}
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
                    w_color=0.18, w_emb=0.0, link_thr=180.0, min_len_local=100.0, morph_close_v=3,
                )
                y0_full = wi * 1600
                fc_list = [[None if p is None else [min(w_full - 1.0, max(0.0, p[0] * 2.0 + 0.5)), min(h_full - 1.0, max(0.0, y0_full + p[1] * 2.0 + 0.5))] for p in c] for c in lc]
                wc.append((wi, fc_list))
            base_curves[wid] = pack_curves_to_limit(wc, max_curves=300)
        print(f"Extracted base curves (ml=200) in {time.time()-t0:.1f}s", flush=True)

        for ml in [int(x) for x in args.mls.split(",") if x.strip()]:
            ts = time.time()
            rows = []
            for wid in sol["id"].tolist():
                fc = filter_well_curves_by_window_len(base_curves[wid], min_len=float(ml))
                rows.append({"id": wid, "curves": json.dumps(fc, separators=(",", ":"))})
            det = metric.score_per_well(sol, pd.DataFrame(rows), "id", details=True, chunk=1600, n_jobs=1)
            vals = [v for v in det.values() if v is not None]
            line = f"postfilter_ml{ml:<3d}   | PQ={np.mean([v[0] for v in vals]):.5f} (P={np.mean([v[1] for v in vals]):.2f} M={np.mean([v[2] for v in vals]):.2f} S={np.mean([v[3] for v in vals]):.2f}) {time.time()-ts:.1f}s"
            print(line, flush=True)
            with open(ROOT / "logs/ensemble_eval.log", "a", encoding="utf-8") as lf:
                lf.write(line + "\n")
    else:
        assert args.src and args.dst
        st = filter_zip(args.src, args.dst, args.min_len)
        print(f"Filtered {args.src.name} -> {args.dst.name} (min_len={args.min_len}): {st}")


if __name__ == "__main__":
    main()
