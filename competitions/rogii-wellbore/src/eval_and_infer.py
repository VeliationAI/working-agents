"""Window-aligned batched evaluation (exact Curve-PQ on b12) & test inference -> submission.csv.zip."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
META = ROOT / "data" / "meta"
REPO_TRAIN = ROOT / "data" / "train"
LOCAL_TRAIN = Path(r"C:\Users\akhil\AppData\Local\rogii_data\train")
LOCAL_TEST = Path(r"C:\Users\akhil\AppData\Local\rogii_data\test")
SUB_DIR = ROOT / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(META))
sys.path.insert(0, str(ROOT))

from src.cc_link import extract_curves_window_cc_link
from src.prep_cache_eda import downsample_2x_min_mean, load_rgb
from src.tracker import (
    extract_curves_window_naive_cc,
    extract_curves_window_tracker,
    pack_curves_to_limit,
)
from src.train_eda import CurveNet

MEAN3 = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
STD3 = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
MEAN6 = torch.cat([MEAN3, MEAN3], dim=1)
STD6 = torch.cat([STD3, STD3], dim=1)


def load_models(ckpt_paths: list[Path], device: torch.device) -> list[tuple[CurveNet, dict]]:
    models = []
    for p in ckpt_paths:
        blob = torch.load(p, map_location=device, weights_only=False)
        a = blob["args"]
        m = CurveNet(
            backbone=a["backbone"],
            in_channels=int(a["in_channels"]),
            embed_dim=int(a["embed_dim"]),
            encoder_weights=None,
            arch=a.get("arch", "unet"),
            slim_decoder=bool(a.get("slim_decoder", False)),
        ).to(device)
        m.load_state_dict(blob["model"])
        m.eval()
        models.append((m, a))
        print(f"Loaded {p.name}: backbone={a['backbone']} arch={a.get('arch','unet')} ch={a['in_channels']} emb={a['embed_dim']} ep={blob.get('epoch')} val_dice={blob.get('val_dice_thick', 0):.4f}", flush=True)
    return models


def _pad_to_mult32(arr: np.ndarray) -> tuple[np.ndarray, int, int]:
    """(H, W, C) -> padded to multiple of 32."""
    h, w = arr.shape[:2]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph == 0 and pw == 0:
        return arr, 0, 0
    out = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return out, ph, pw


@torch.no_grad()
def predict_window_batch(
    models: list[tuple[CurveNet, dict]],
    crops_6: list[np.ndarray],  # list of (h_pad, w_pad, 6) uint8
    device: torch.device,
    use_thin_blend: float = 0.0,
    tta_hflip: bool = False,
    need_emb: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run ensemble (and optional H-flip TTA) on a batch of equal-sized 6-ch half-res tiles."""
    x6 = torch.from_numpy(np.stack(crops_6, axis=0)).permute(0, 3, 1, 2).float() / 255.0
    x6 = x6.to(device, non_blocking=True)
    m6, s6 = MEAN6.to(device), STD6.to(device)
    m3, s3 = MEAN3.to(device), STD3.to(device)
    x6_n = (x6 - m6) / s6
    x3_n = (x6[:, 3:6] - m3) / s3

    prob_acc = None
    emb_list = []

    for model, cfg in models:
        xin = x6_n if int(cfg["in_channels"]) == 6 else x3_n
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            lt, ln, emb = model(xin)
            p = torch.sigmoid(lt)
            if use_thin_blend > 0:
                p = (1.0 - use_thin_blend) * p + use_thin_blend * torch.sigmoid(ln)

        if tta_hflip:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                lt_f, ln_f, _ = model(torch.flip(xin, dims=[3]))
                pf = torch.flip(torch.sigmoid(lt_f), dims=[3])
                if use_thin_blend > 0:
                    pf = (1.0 - use_thin_blend) * pf + use_thin_blend * torch.flip(torch.sigmoid(ln_f), dims=[3])
                p = 0.5 * (p + pf)

        p_f = p.float()
        prob_acc = p_f if prob_acc is None else (prob_acc + p_f)
        if need_emb and emb is not None:
            emb_list.append(emb.float())

    prob_np = (prob_acc / len(models))[:, 0].cpu().numpy()  # (B, H, W)
    emb_np = None
    if emb_list:
        emb_np = F.normalize(torch.cat(emb_list, dim=1), dim=1, eps=1e-6).half().cpu().numpy()  # (B, C_tot, H, W)
    return prob_np, emb_np


def predict_well_curves(
    img: np.ndarray,
    models: list[tuple[CurveNet, dict]],
    device: torch.device,
    args: argparse.Namespace,
) -> list:
    h_full, w_full = img.shape[:2]
    img6 = downsample_2x_min_mean(img)
    h2, w2 = img6.shape[:2]

    win_h = 800  # 1600 full-res rows
    pad_y = 64   # 128 full-res overlap context
    n_wins = math.ceil(h2 / win_h)

    # Pad top/bottom/right once
    pw = (32 - w2 % 32) % 32
    padded = np.pad(img6, ((pad_y, pad_y + win_h), (0, pw), (0, 0)), mode="edge")
    tile_h = win_h + 2 * pad_y  # 928 = 29 * 32

    need_emb = (args.post == "tracker") and (args.w_emb > 0) and any(int(c["embed_dim"]) > 0 for _, c in models)
    bs = args.tile_batch
    if w2 + pw > 1200:
        bs = 1
    elif w2 + pw > 864:
        bs = min(bs, 2)

    window_curves: list[tuple[int, list]] = []
    for s_idx in range(0, n_wins, bs):
        e_idx = min(s_idx + bs, n_wins)
        tiles = []
        valid_hs = []
        for wi in range(s_idx, e_idx):
            y0 = wi * win_h
            # In padded coords, y0 corresponds to y0 + pad_y
            tile = padded[y0 : y0 + tile_h]
            tiles.append(tile)
            valid_hs.append(min(win_h, h2 - y0))

        probs, embs = predict_window_batch(
            models, tiles, device,
            use_thin_blend=args.thin_blend,
            tta_hflip=args.tta_hflip,
            need_emb=need_emb,
        )

        for bi, wi in enumerate(range(s_idx, e_idx)):
            vh = valid_hs[bi]
            y0_full = wi * 1600
            prob_w = probs[bi, pad_y : pad_y + vh, :w2]
            if args.post == "naive_cc":
                local_c = extract_curves_window_naive_cc(
                    prob_w, mask_thr=args.mask_thr, min_len_local=args.min_len * 0.5,
                )
            elif args.post == "cc_link":
                rgb_w = img6[wi * win_h : wi * win_h + vh, :w2, 0:3]
                local_c = extract_curves_window_cc_link(
                    prob_w,
                    rgb_w,
                    None,
                    mask_thr=args.mask_thr,
                    min_prob=args.min_prob,
                    max_gap_y=args.max_gap_y,
                    max_gap_x=args.max_gap_x,
                    w_color=args.w_color,
                    w_emb=0.0,
                    link_thr=args.link_thr,
                    min_len_local=args.min_len * 0.5,
                    morph_close_v=args.morph_close_v,
                )
            else:
                rgb_w = img6[wi * win_h : wi * win_h + vh, :w2, 0:3]  # RGB_min preserves dark ink color
                emb_w = embs[bi, :, pad_y : pad_y + vh, :w2] if embs is not None else None
                local_c = extract_curves_window_tracker(
                    prob_w,
                    rgb_w,
                    emb_w,
                    mask_thr=args.mask_thr,
                    max_step_x=args.max_step_x,
                    max_gap_y=args.max_gap_y,
                    max_gap_x=args.max_gap_x,
                    w_color=args.w_color,
                    w_emb=args.w_emb,
                    w_dy=args.w_dy,
                    link_cost_thr=args.link_thr,
                    bridge_dy=args.bridge_dy,
                    min_len_local=args.min_len * 0.5,
                    min_mean_prob=args.min_prob,
                )

            # Scale back to full-res integer-ready coords (x*2 + 0.5, y*2 + 0.5) clamped to image bounds
            full_c = []
            for c in local_c:
                fc = []
                for p in c:
                    if p is None:
                        fc.append(None)
                    else:
                        fx = min(w_full - 1.0, max(0.0, p[0] * 2.0 + 0.5))
                        fy = min(h_full - 1.0, max(0.0, y0_full + p[1] * 2.0 + 0.5))
                        fc.append([fx, fy])
                full_c.append(fc)
            window_curves.append((wi, full_c))

    return pack_curves_to_limit(window_curves, max_curves=300, window_size=1600)


def run_validation(models: list[tuple[CurveNet, dict]], device: torch.device, args: argparse.Namespace) -> None:
    import metric

    b12_dir = LOCAL_TRAIN / "train_images_b12"
    tifs = sorted(b12_dir.glob("*.tif"))
    if args.val_limit > 0:
        tifs = tifs[: args.val_limit]
    tif_map = {p.stem: p for p in tifs}
    print(f"Validating on {len(tifs)} b12 wells (post={args.post}, thr={args.mask_thr}, tta={args.tta_hflip})...", flush=True)

    sol = pd.read_csv(REPO_TRAIN / "train_curves_b12.csv", dtype={"id": str})
    sol = sol[sol["id"].isin(tif_map)].reset_index(drop=True)
    sol["Usage"] = "Public"

    pred_rows = []
    t0 = time.time()
    n_curves_list = []
    ids = sol["id"].tolist()
    for i, wid in enumerate(ids):
        img = load_rgb(tif_map[wid])
        curves = predict_well_curves(img, models, device, args)
        del img
        n_curves_list.append(len(curves))
        pred_rows.append({"id": wid, "curves": json.dumps(curves, separators=(",", ":"))})
        if (i + 1) % 5 == 0 or (i + 1) == len(ids):
            print(f"  val infer {i+1}/{len(ids)} ({time.time()-t0:.1f}s, med_curves={np.median(n_curves_list):.0f})", flush=True)

    sub_df = pd.DataFrame(pred_rows)
    if args.save_val_pred:
        sub_df.to_csv(args.save_val_pred, index=False)

    t1 = time.time()
    print("Scoring with exact metric.py (chunk=1600)...", flush=True)
    det = metric.score_per_well(sol, sub_df, "id", details=True, chunk=1600, n_jobs=1)
    vals = [v for v in det.values() if v is not None]
    scores = [v[0] for v in vals]
    pairs = [v[1] for v in vals]
    missed = [v[2] for v in vals]
    spurious = [v[3] for v in vals]
    res_msg = (
        f"RESULT | n={len(vals)} | Curve-PQ = {np.mean(scores):.5f} (med={np.median(scores):.5f}) | "
        f"pairs={np.mean(pairs):.2f} missed={np.mean(missed):.2f} spurious={np.mean(spurious):.2f} | "
        f"score_sec={time.time()-t1:.1f}"
    )
    print(res_msg, flush=True)
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "a", encoding="utf-8") as lf:
            lf.write(res_msg + "\n")


def verify_submission_zip(zip_path: Path, sample_path: Path) -> None:
    sample = pd.read_csv(sample_path, dtype=str)
    expected_ids = sample["id"].tolist()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert names == ["submission.csv"], f"Unexpected zip members: {names}"
        with zf.open("submission.csv") as f:
            df = pd.read_csv(f, dtype=str)
    assert list(df.columns) == ["id", "curves"], f"Bad columns: {df.columns}"
    assert len(df) == len(expected_ids), f"Row count {len(df)} != {len(expected_ids)}"
    assert df["id"].tolist() == expected_ids, "ID order/set mismatch!"
    assert df["curves"].isna().sum() == 0, "NaN in curves!"

    max_c, max_p, empty_w, tot_c = 0, 0, 0, 0
    for wid, s in zip(df["id"], df["curves"]):
        arr = json.loads(s)
        assert isinstance(arr, list), f"{wid}: not list"
        nc = len(arr)
        assert nc <= 300, f"{wid}: {nc} > 300 curves"
        if nc == 0:
            empty_w += 1
        max_c = max(max_c, nc)
        tot_c += nc
        np_w = sum(sum(1 for pt in c if pt is not None) for c in arr)
        assert np_w <= 5_000_000, f"{wid}: {np_w} > 5M pts"
        max_p = max(max_p, np_w)
    print(
        f"VERIFIED OK: {zip_path.name} ({zip_path.stat().st_size/1e6:.2f} MB) | "
        f"rows={len(df)} | empty={empty_w} | mean_curves={tot_c/len(df):.1f} | max_curves={max_c} | max_pts={max_p}",
        flush=True,
    )


def run_test_inference(models: list[tuple[CurveNet, dict]], device: torch.device, args: argparse.Namespace) -> None:
    sample_path = META / "sample_submission.csv"
    sample = pd.read_csv(sample_path, dtype=str)
    ids = sample["id"].tolist()

    index = {p.stem: p for p in LOCAL_TEST.rglob("*.tif")}
    print(f"Test inference: {len(ids)} wells expected, {len(index)} TIFFs indexed in {LOCAL_TEST}", flush=True)
    missing = [i for i in ids if i not in index]
    if missing:
        print(f"WARN: {len(missing)} missing test TIFFs (e.g. {missing[:5]})")

    out_zip = Path(args.out)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = Path(r"C:\Users\akhil\AppData\Local\rogii_data") / (out_zip.stem if out_zip.stem.endswith(".csv") else out_zip.stem + ".csv")

    t0 = time.time()
    n_curves_list = []
    # Stream-write CSV rows one well at a time (keeps RAM low on 16 GB hosts)
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        f.write("id,curves\n")
        for i, wid in enumerate(ids):
            p = index.get(wid)
            if p is None:
                curves = []
            else:
                try:
                    img = load_rgb(p)
                    curves = predict_well_curves(img, models, device, args)
                    del img
                except Exception as e:
                    print(f"  ERR {wid}: {e}", flush=True)
                    curves = []
            n_curves_list.append(len(curves))
            s = json.dumps(curves, separators=(",", ":"))
            f.write(f'{wid},"{s}"\n')
            if (i + 1) % 25 == 0 or (i + 1) == len(ids):
                dt = time.time() - t0
                rate = (i + 1) / max(dt, 1e-3)
                eta = (len(ids) - (i + 1)) / max(rate, 1e-3)
                msg = f"  test {i+1}/{len(ids)} ({dt:.0f}s, {rate:.2f} wells/s, ETA {eta/60:.1f} min, med_c={np.median(n_curves_list):.0f})"
                print(msg, flush=True)
                if args.log_file:
                    lp = Path(args.log_file)
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    with open(lp, "a", encoding="utf-8") as lf:
                        lf.write(msg + "\n")

    print(f"Zipping {tmp_csv} ({tmp_csv.stat().st_size/1e6:.1f} MB) -> {out_zip}...", flush=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(tmp_csv, arcname="submission.csv")
    print(f"Total test inference + zip time: {(time.time()-t0)/60:.2f} min", flush=True)
    verify_submission_zip(out_zip, sample_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=str, required=True, help="Comma-separated checkpoint paths")
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--val-limit", type=int, default=50)
    ap.add_argument("--save-val-pred", type=str, default="")
    ap.add_argument("--infer-test", action="store_true")
    ap.add_argument("--out", type=str, default=str(SUB_DIR / "sub_eda_v1.csv.zip"))
    ap.add_argument("--post", type=str, default="cc_link", choices=["tracker", "naive_cc", "cc_link"])
    ap.add_argument("--morph-close-v", type=int, default=0)
    ap.add_argument("--tile-batch", type=int, default=4)
    ap.add_argument("--tta-hflip", action="store_true")
    ap.add_argument("--thin-blend", type=float, default=0.0)
    ap.add_argument("--mask-thr", type=float, default=0.42)
    ap.add_argument("--max-step-x", type=float, default=10.0)
    ap.add_argument("--max-gap-y", type=int, default=120)
    ap.add_argument("--max-gap-x", type=float, default=100.0)
    ap.add_argument("--w-color", type=float, default=0.35)
    ap.add_argument("--w-emb", type=float, default=18.0)
    ap.add_argument("--w-dy", type=float, default=0.25)
    ap.add_argument("--link-thr", type=float, default=55.0)
    ap.add_argument("--bridge-dy", type=int, default=3)
    ap.add_argument("--min-len", type=float, default=52.0)
    ap.add_argument("--min-prob", type=float, default=0.45)
    ap.add_argument("--log-file", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    ckpt_paths = [Path(s.strip()) for s in args.ckpts.split(",") if s.strip()]
    models = load_models(ckpt_paths, device)

    if args.val:
        run_validation(models, device, args)
    if args.infer_test:
        run_test_inference(models, device, args)


if __name__ == "__main__":
    main()
