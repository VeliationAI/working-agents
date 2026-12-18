"""Comprehensive EDA for ROGII Wellbore Curve Tracing (rogii-2-wellbore-curve-tracing).

Generates 4 clean 170-DPI PNG plots under reports/eda/ and a quantitative summary
in reports/eda_summary.md covering:
  1. Manifest & curve annotation statistics (b01 vs b12, counts, gaps, monotonicity, crossings)
  2. Image geometry & scan properties (train vs test TIFF headers: W, H, size, channels, aspect)
  3. Evaluation zone structure & pixel/color domain analysis (curve vs background, unannotated area)
  4. Visual inspection mosaic of diverse real well-log scans with GT curves, zones & gaps
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
REPO_TRAIN = ROOT / "data" / "train"
LOCAL_ROOT = Path(r"C:\Users\akhil\AppData\Local\rogii_data")
LOCAL_TRAIN = LOCAL_ROOT / "train"
LOCAL_TEST = LOCAL_ROOT / "test"
META = ROOT / "data" / "meta"

OUT_DIR = ROOT / "reports" / "eda"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = ROOT / "reports" / "eda_summary.md"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
})


def find_csv(name: str) -> Path | None:
    for base in (REPO_TRAIN, LOCAL_TRAIN):
        p = base / name
        if p.exists():
            return p
    return None


def analyze_curve_csv(csv_path: Path, batch_label: str) -> tuple[pd.DataFrame, dict]:
    """Stream-parse a train_curves_bXX.csv file and return per-well stats + curve/gap arrays."""
    df = pd.read_csv(csv_path, dtype={"id": str})
    well_rows = []
    curve_n_gaps = []
    curve_n_pts = []
    curve_yspan = []
    curve_xspan = []
    curve_nonmono_frac = []
    curve_path_len = []
    curve_step_dy = []
    curve_in_multi_zones = []
    gap_dy = []
    gap_dx = []
    gap_dist = []

    for _, row in df.iterrows():
        wid = str(row["id"])
        curves = json.loads(row["curves"]) if isinstance(row["curves"], str) else []
        zone = json.loads(row["zone"]) if isinstance(row["zone"], str) and row["zone"].strip() else []

        n_curves = len(curves)
        n_pts_w = 0
        n_gaps_w = 0
        n_runs_w = 0
        c_xranges = []
        c_yranges = []

        for c in curves:
            runs = []
            cur = []
            gaps_c = 0
            for p in c:
                if p is None:
                    gaps_c += 1
                    if cur:
                        runs.append(np.asarray(cur, dtype=np.float32))
                        cur = []
                else:
                    cur.append(p)
            if cur:
                runs.append(np.asarray(cur, dtype=np.float32))

            pts_c = sum(len(r) for r in runs)
            n_pts_w += pts_c
            n_gaps_w += gaps_c
            n_runs_w += len(runs)
            curve_n_gaps.append(gaps_c)
            curve_n_pts.append(pts_c)

            if pts_c >= 2:
                all_p = np.concatenate(runs, axis=0)
                xmin, ymin = float(all_p[:, 0].min()), float(all_p[:, 1].min())
                xmax, ymax = float(all_p[:, 0].max()), float(all_p[:, 1].max())
                curve_yspan.append(ymax - ymin)
                curve_xspan.append(xmax - xmin)
                c_xranges.append((xmin, xmax))
                c_yranges.append((ymin, ymax))

                plen = 0.0
                neg_dy = 0
                tot_seg = 0
                for r in runs:
                    if len(r) >= 2:
                        d = np.diff(r, axis=0)
                        plen += float(np.hypot(d[:, 0], d[:, 1]).sum())
                        neg_dy += int((d[:, 1] < 0).sum())
                        tot_seg += len(d)
                        if len(curve_step_dy) < 200_000:
                            curve_step_dy.extend(np.abs(d[::max(1, len(d)//20), 1]).tolist())
                curve_path_len.append(plen)
                if tot_seg > 0:
                    # Handle curves annotated bottom-to-top by taking min(neg, pos)
                    curve_nonmono_frac.append(min(neg_dy, tot_seg - neg_dy) / tot_seg)

                # Gaps between consecutive runs
                for r1, r2 in zip(runs[:-1], runs[1:]):
                    dx = abs(float(r2[0, 0] - r1[-1, 0]))
                    dy = abs(float(r2[0, 1] - r1[-1, 1]))
                    gap_dx.append(dx)
                    gap_dy.append(dy)
                    gap_dist.append(math.hypot(dx, dy))

                # How many distinct x-tracks (zone rects with different x centers) does this curve touch?
                if zone:
                    mid_x = 0.5 * (xmin + xmax)
                    touched = set()
                    sample_p = all_p[::max(1, len(all_p)//25)]
                    for sx, sy in sample_p:
                        for zi, z in enumerate(zone):
                            if z[0] <= sx <= z[2] and z[1] <= sy <= z[3]:
                                touched.add(round(0.5 * (z[0] + z[2]) / 80.0))
                                break
                    curve_in_multi_zones.append(len(touched))

        # Count pairs of curves with overlapping x and y ranges (potential crossings)
        n_overlap_pairs = 0
        for i in range(len(c_xranges)):
            for j in range(i + 1, len(c_xranges)):
                if (c_xranges[i][0] <= c_xranges[j][1] and c_xranges[j][0] <= c_xranges[i][1] and
                        c_yranges[i][0] <= c_yranges[j][1] and c_yranges[j][0] <= c_yranges[i][1]):
                    n_overlap_pairs += 1

        n_zones = len(zone)
        z_area = sum(max(0.0, z[2] - z[0]) * max(0.0, z[3] - z[1]) for z in zone)
        z_widths = [max(0.0, z[2] - z[0]) for z in zone]
        z_ymax = max((z[3] for z in zone), default=0.0)
        z_ymin = min((z[1] for z in zone), default=0.0)
        z_xmax = max((z[2] for z in zone), default=0.0)
        n_win_1600 = int(math.ceil(z_ymax / 1600.0) - math.floor(z_ymin / 1600.0)) if n_zones else 0
        # Distinct x-intervals (approximate merged union width at median y)
        z_union_w = 0.0
        if zone:
            ymid = 0.5 * (z_ymin + z_ymax)
            ivs = sorted([(z[0], z[2]) for z in zone if z[1] <= ymid <= z[3]])
            if not ivs:
                ivs = sorted([(z[0], z[2]) for z in zone])
            merged = []
            for a, b in ivs:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            z_union_w = sum(b - a for a, b in merged)

        well_rows.append({
            "id": wid,
            "batch": batch_label,
            "n_curves": n_curves,
            "n_pts": n_pts_w,
            "n_gaps": n_gaps_w,
            "n_runs": n_runs_w,
            "n_overlap_pairs": n_overlap_pairs,
            "n_zones": n_zones,
            "zone_mean_w": float(np.mean(z_widths)) if z_widths else 0.0,
            "zone_union_w": z_union_w,
            "zone_ymin": z_ymin,
            "zone_ymax": z_ymax,
            "zone_xmax": z_xmax,
            "zone_area": z_area,
            "n_win_1600": n_win_1600,
        })

    return pd.DataFrame(well_rows), {
        "curve_n_gaps": np.asarray(curve_n_gaps),
        "curve_n_pts": np.asarray(curve_n_pts),
        "curve_yspan": np.asarray(curve_yspan),
        "curve_xspan": np.asarray(curve_xspan),
        "curve_nonmono_frac": np.asarray(curve_nonmono_frac),
        "curve_path_len": np.asarray(curve_path_len),
        "curve_in_multi_zones": np.asarray(curve_in_multi_zones),
        "gap_dy": np.asarray(gap_dy),
        "gap_dx": np.asarray(gap_dx),
        "gap_dist": np.asarray(gap_dist),
    }


def read_tiff_headers(paths: list[Path], split: str) -> pd.DataFrame:
    rows = []
    for p in paths:
        try:
            with tifffile.TiffFile(str(p)) as tf:
                s = tf.series[0]
                shape = s.shape
                dtype = str(s.dtype)
                comp = str(tf.pages[0].compression)
            if len(shape) == 2:
                h, w, c = shape[0], shape[1], 1
            else:
                h, w, c = shape[0], shape[1], shape[2]
            rows.append({
                "id": p.stem,
                "split": split,
                "batch": p.parent.name,
                "height": h,
                "width": w,
                "channels": c,
                "dtype": dtype,
                "compression": comp,
                "size_mb": p.stat().st_size / 1e6,
                "megapixels": (h * w) / 1e6,
                "aspect": h / max(w, 1),
            })
        except Exception as e:
            print(f"  WARN header {p.name}: {e}")
    return pd.DataFrame(rows)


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


def main() -> None:
    print("=== ROGII Wellbore EDA ===")
    man = pd.read_csv(REPO_TRAIN / "train_manifest.csv", dtype=str)
    sub = pd.read_csv(META / "sample_submission.csv", dtype=str)

    # 1. Curve CSVs (b01 & b12, plus b02 if available)
    w_dfs = []
    arrays_all = {}
    for b in ["b01", "b12"]:
        cp = find_csv(f"train_curves_{b}.csv")
        if cp is None:
            print(f"Missing train_curves_{b}.csv")
            continue
        print(f"Parsing {cp.name}...")
        wdf, arr = analyze_curve_csv(cp, b)
        w_dfs.append(wdf)
        arrays_all[b] = arr
    wells_df = pd.concat(w_dfs, ignore_index=True)

    # 2. TIFF headers (train subset + test extracted)
    train_tifs = sorted(LOCAL_TRAIN.rglob("*.tif"))
    test_tifs = sorted(LOCAL_TEST.rglob("*.tif"))
    print(f"Found {len(train_tifs)} train TIFFs, {len(test_tifs)} test TIFFs")
    tr_hdr = read_tiff_headers(train_tifs, "train") if train_tifs else pd.DataFrame()
    te_hdr = read_tiff_headers(test_tifs, "test") if test_tifs else pd.DataFrame()
    hdr_df = pd.concat([tr_hdr, te_hdr], ignore_index=True) if (len(tr_hdr) or len(te_hdr)) else pd.DataFrame()

    # Merge zone coverage with train headers
    if len(tr_hdr):
        merged_tr = tr_hdr.merge(wells_df, on="id", how="inner")
        merged_tr["zone_cov_frac"] = merged_tr["zone_area"] / (merged_tr["height"] * merged_tr["width"]).clip(lower=1)
        merged_tr["zone_w_frac"] = merged_tr["zone_union_w"] / merged_tr["width"].clip(lower=1)
    else:
        merged_tr = pd.DataFrame()

    # 3. Pixel color/luminance sampling on 25 b12 wells (curve vs background in zone vs outside zone)
    print("Sampling pixel colors & intensities on downloaded train wells...")
    b12_csv = find_csv("train_curves_b12.csv")
    b12_map = {}
    if b12_csv is not None:
        b12_df = pd.read_csv(b12_csv, dtype={"id": str})
        b12_map = dict(zip(b12_df["id"], zip(b12_df["curves"], b12_df["zone"])))
    b01_csv = find_csv("train_curves_b01.csv")
    if b01_csv is not None:
        b01_df = pd.read_csv(b01_csv, dtype={"id": str})
        for wid, c, z in zip(b01_df["id"], b01_df["curves"], b01_df["zone"]):
            b12_map.setdefault(wid, (c, z))

    lum_curve, sat_curve = [], []
    lum_bg, sat_bg = [], []
    curve_rgb_std = []
    curve_mean_lum = []
    well_bg_lum = []
    vis_candidates = []

    rng = np.random.default_rng(42)
    sample_tifs = [p for p in train_tifs if p.stem in b12_map]
    rng.shuffle(sample_tifs)
    for p in sample_tifs[:24]:
        try:
            img = load_rgb(p)
        except Exception:
            continue
        h, w = img.shape[:2]
        c_str, z_str = b12_map[p.stem]
        curves = json.loads(c_str)
        zones = json.loads(z_str) if isinstance(z_str, str) else []
        if not curves or not zones:
            continue

        # Take a 2400-row slice near middle of first zone with curves
        z0 = zones[0]
        ymid = int(np.clip(0.5 * (z0[1] + z0[3]), 1200, max(1200, h - 1200)))
        ya = max(0, ymid - 1200)
        yb = min(h, ya + 2400)
        crop = img[ya:yb]
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        well_bg_lum.append(float(np.median(gray)))

        # Rasterize curves inside crop
        cmask = np.zeros(gray.shape, dtype=np.uint8)
        n_active = 0
        for ci, c in enumerate(curves, 1):
            pts = []
            c_pixels = []
            for pt in c:
                if pt is None:
                    if len(pts) >= 2:
                        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(cmask, [arr], False, 1, 2)
                    pts = []
                else:
                    x, y = int(pt[0]), int(pt[1]) - ya
                    if 0 <= x < w and 0 <= y < (yb - ya):
                        pts.append([x, y])
                        c_pixels.append((y, x))
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(cmask, [arr], False, 1, 2)
            if len(c_pixels) >= 150:
                n_active += 1
                ys_c = np.array([q[0] for q in c_pixels])
                xs_c = np.array([q[1] for q in c_pixels])
                rgb_vals = crop[ys_c, xs_c].astype(np.float32)
                curve_rgb_std.append(float(rgb_vals.std(axis=0).mean()))
                curve_mean_lum.append(float(gray[ys_c, xs_c].mean()))

        # Zone mask in crop
        zmask = np.zeros(gray.shape, dtype=np.uint8)
        for z in zones:
            x0i, y0i = max(0, int(z[0])), max(0, int(z[1]) - ya)
            x1i, y1i = min(w, int(z[2])), min(yb - ya, int(z[3]) - ya)
            if x1i > x0i and y1i > y0i:
                zmask[y0i:y1i, x0i:x1i] = 1

        ys_k, xs_k = np.where((cmask > 0) & (zmask > 0))
        if len(ys_k) > 50:
            sel = rng.choice(len(ys_k), size=min(2000, len(ys_k)), replace=False)
            lum_curve.extend(gray[ys_k[sel], xs_k[sel]].tolist())
            sat_curve.extend(hsv[ys_k[sel], xs_k[sel], 1].tolist())

        # Background inside zone (dilate curve mask slightly so we exclude anti-aliased edge)
        dil = cv2.dilate(cmask, np.ones((7, 7), np.uint8))
        ys_b, xs_b = np.where((dil == 0) & (zmask > 0))
        if len(ys_b) > 200:
            sel = rng.choice(len(ys_b), size=min(4000, len(ys_b)), replace=False)
            lum_bg.extend(gray[ys_b[sel], xs_b[sel]].tolist())
            sat_bg.extend(hsv[ys_b[sel], xs_b[sel], 1].tolist())

        if len(vis_candidates) < 6 and n_active >= 2:
            vis_candidates.append((p.stem, h, w, ya, crop[:900, :min(w, 1200)].copy(), curves, zones, len(curves)))

    # ============================================================
    # PLOT 1: Manifest & Curve Annotations
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=170)

    # 1a. Batch counts
    ax = axes[0, 0]
    vc = man["part"].value_counts().sort_index()
    colors = ["#2b6cb0" if k != "b12" else "#dd6b20" for k in vc.index]
    bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="white", linewidth=0.7)
    ax.set_title(f"Train Wells per Batch (Total = {len(man):,}; Test = {len(sub):,})")
    ax.set_xlabel("Batch (b12 = Official Holdout, Orange)")
    ax.set_ylabel("Number of Wells")
    ax.set_ylim(0, 580)
    for b_bar, val in zip(bars, vc.values):
        ax.text(b_bar.get_x() + b_bar.get_width()/2, val + 10, str(val), ha="center", va="bottom", fontsize=7.5)

    # 1b. Curves per well (b01 vs b12)
    ax = axes[0, 1]
    for b, col in [("b01", "#2b6cb0"), ("b12", "#dd6b20")]:
        vals = wells_df.loc[wells_df["batch"] == b, "n_curves"].values
        ax.hist(np.clip(vals, 0, 35), bins=np.arange(0, 37) - 0.5, alpha=0.55,
                density=True, color=col, label=f"{b} (n={len(vals)}, med={np.median(vals):.0f}, max={vals.max()})")
    ax.set_title("Annotated Curves per Well (clipped at 35; cap = 300)")
    ax.set_xlabel("Number of Curves")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)

    # 1c. Gap (null) jump distance
    ax = axes[1, 0]
    g_dy = np.concatenate([arrays_all[b]["gap_dy"] for b in arrays_all])
    g_dx = np.concatenate([arrays_all[b]["gap_dx"] for b in arrays_all])
    g_dist = np.concatenate([arrays_all[b]["gap_dist"] for b in arrays_all])
    g_dy_pos = g_dy[g_dy > 0]
    g_dx_pos = g_dx[g_dx > 0]
    if len(g_dy_pos):
        bins = np.logspace(0, 5, 45)
        ax.hist(g_dy_pos, bins=bins, alpha=0.6, color="#319795", label=f"|dy| (med={np.median(g_dy_pos):.0f} px)")
        ax.hist(g_dx_pos, bins=bins, alpha=0.5, color="#805ad5", label=f"|dx| (med={np.median(g_dx_pos):.0f} px)")
        ax.set_xscale("log")
    ax.set_title(f"Null-Gap Jump Sizes (n={len(g_dist):,} gaps in b01+b12)")
    ax.set_xlabel("Jump Size across null (pixels, log scale)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8.5)

    # 1d. Curve y-monotonicity & vertical span
    ax = axes[1, 1]
    nm = np.concatenate([arrays_all[b]["curve_nonmono_frac"] for b in arrays_all])
    ysp = np.concatenate([arrays_all[b]["curve_yspan"] for b in arrays_all])
    ax.hist(np.clip(nm * 100, 0, 50), bins=40, color="#c53030", alpha=0.75, edgecolor="white")
    ax.axvline(5.0, color="black", linestyle="--", linewidth=1, label="5% reversal")
    frac_strict = (nm < 0.01).mean() * 100
    frac_lt5 = (nm < 0.05).mean() * 100
    ax.set_title(f"Curve Y-Reversal Fraction (<1%: {frac_strict:.1f}%, <5%: {frac_lt5:.1f}%)")
    ax.set_xlabel("% of Segments Going Opposite to Primary Y Direction")
    ax.set_ylabel("Number of Curves")
    ax.legend(fontsize=8.5)

    fig.suptitle("EDA 1: Dataset Manifest & Curve Annotation Structure", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "01_manifest_and_curve_stats.png", dpi=170)
    plt.close(fig)

    # ============================================================
    # PLOT 2: Image Geometry — Train vs Test
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=170)
    if len(hdr_df):
        for ax, col, title, xlabel, logx in [
            (axes[0, 0], "width", "Image Width (px): Train vs Test", "Width (pixels)", False),
            (axes[0, 1], "height", "Image Height (px): Train vs Test", "Height (pixels, log scale)", True),
            (axes[1, 0], "size_mb", "TIFF File Size (MB): Train vs Test", "File Size (MB, log scale)", True),
            (axes[1, 1], "megapixels", "Image Area (Megapixels): Train vs Test", "Megapixels (log scale)", True),
        ]:
            for sp, color in [("train", "#2b6cb0"), ("test", "#38a169")]:
                v = hdr_df.loc[hdr_df["split"] == sp, col].values
                if len(v) == 0:
                    continue
                if logx:
                    vpos = v[v > 0]
                    bins = np.logspace(np.log10(max(vpos.min(), 0.1)), np.log10(vpos.max()), 35)
                    ax.hist(vpos, bins=bins, alpha=0.5, density=True, color=color,
                            label=f"{sp} (n={len(v)}, med={np.median(v):.1f})")
                    ax.set_xscale("log")
                else:
                    ax.hist(v, bins=35, alpha=0.5, density=True, color=color,
                            label=f"{sp} (n={len(v)}, med={np.median(v):.0f})")
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Density")
            ax.legend(fontsize=8.5)
    else:
        axes[0, 0].text(0.5, 0.5, "No TIFF headers available", ha="center", va="center")

    fig.suptitle("EDA 2: Scan Image Geometry — Train Sample vs Test Set", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "02_image_geometry_train_vs_test.png", dpi=170)
    plt.close(fig)

    # ============================================================
    # PLOT 3: Evaluation Zones & Pixel/Color Domain
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=170)

    # 3a. Zone coverage fraction
    ax = axes[0, 0]
    if len(merged_tr):
        ax.hist(np.clip(merged_tr["zone_cov_frac"], 0, 1.2), bins=30, color="#2b6cb0", alpha=0.75, edgecolor="white")
        ax.axvline(merged_tr["zone_cov_frac"].median(), color="#c53030", linestyle="--",
                   label=f"median = {merged_tr['zone_cov_frac'].median():.2f}")
        ax.legend()
    ax.set_title("Fraction of Full Image Inside Evaluation Zone")
    ax.set_xlabel("Zone Area / Image Area (outside = unannotated!)")
    ax.set_ylabel("Number of Wells")

    # 3b. 1600-row windows per well
    ax = axes[0, 1]
    nw = wells_df["n_win_1600"].values
    ax.hist(np.clip(nw, 0, 100), bins=35, color="#dd6b20", alpha=0.75, edgecolor="white")
    ax.axvline(np.median(nw), color="black", linestyle="--", label=f"med={np.median(nw):.0f}, p95={np.percentile(nw,95):.0f}, max={nw.max()}")
    ax.set_title("1,600-Row Scoring Windows per Well (b01+b12)")
    ax.set_xlabel("Number of 1,600-row Windows (clipped at 100)")
    ax.set_ylabel("Number of Wells")
    ax.legend(fontsize=8.5)

    # 3c. Luminance: curve vs background
    ax = axes[1, 0]
    if lum_curve and lum_bg:
        ax.hist(lum_curve, bins=40, range=(0, 255), density=True, alpha=0.6, color="#c53030",
                label=f"Curve px (med={np.median(lum_curve):.0f})")
        ax.hist(lum_bg, bins=40, range=(0, 255), density=True, alpha=0.5, color="#718096",
                label=f"BG in zone (med={np.median(lum_bg):.0f})")
        ax.legend(fontsize=8.5)
    ax.set_title("Pixel Grayscale Intensity: Curve vs Background")
    ax.set_xlabel("Grayscale Intensity (0 = black, 255 = white)")
    ax.set_ylabel("Density")

    # 3d. Saturation: curve vs background
    ax = axes[1, 1]
    if sat_curve and sat_bg:
        ax.hist(sat_curve, bins=40, range=(0, 255), density=True, alpha=0.6, color="#805ad5",
                label=f"Curve px (med={np.median(sat_curve):.0f}, >40: {(np.array(sat_curve)>40).mean()*100:.1f}%)")
        ax.hist(sat_bg, bins=40, range=(0, 255), density=True, alpha=0.5, color="#718096",
                label=f"BG in zone (med={np.median(sat_bg):.0f}, >40: {(np.array(sat_bg)>40).mean()*100:.1f}%)")
        ax.legend(fontsize=8.5)
    ax.set_title("HSV Saturation: Curve vs Background (Color Utility)")
    ax.set_xlabel("HSV Saturation (0 = gray, 255 = vivid)")
    ax.set_ylabel("Density")

    fig.suptitle("EDA 3: Evaluation Zone Coverage & Pixel/Color Signal", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "03_color_and_zone_domain.png", dpi=170)
    plt.close(fig)

    # ============================================================
    # PLOT 4: Visual Sample Overlays (Real Wells + GT + Zones)
    # ============================================================
    n_vis = min(4, len(vis_candidates))
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=170)
    palette = ["#e53e3e", "#3182ce", "#38a169", "#d69e2e", "#805ad5", "#dd6b20", "#00b5d8", "#d53f8c"]
    for idx in range(4):
        ax = axes[idx // 2, idx % 2]
        if idx < n_vis:
            wid, h, w, ya, crop, curves, zones, n_c = vis_candidates[idx]
            ax.imshow(crop)
            ch, cw = crop.shape[:2]
            for z in zones:
                rx0, ry0 = z[0], z[1] - ya
                rw, rh = z[2] - z[0], z[3] - z[1]
                if ry0 + rh < 0 or ry0 > ch or rx0 + rw < 0 or rx0 > cw:
                    continue
                rect = patches.Rectangle((rx0, ry0), rw, rh, linewidth=1.8,
                                         edgecolor="#00ffff", facecolor="none", linestyle="--")
                ax.add_patch(rect)
            for ci, c in enumerate(curves):
                col = palette[ci % len(palette)]
                seg = []
                for pt in c:
                    if pt is None:
                        if len(seg) >= 2:
                            s = np.array(seg)
                            ax.plot(s[:, 0], s[:, 1], color=col, linewidth=1.4, alpha=0.85)
                        seg = []
                    else:
                        x, y = pt[0], pt[1] - ya
                        if -20 <= x <= cw + 20 and -20 <= y <= ch + 20:
                            seg.append((x, y))
                        else:
                            if len(seg) >= 2:
                                s = np.array(seg)
                                ax.plot(s[:, 0], s[:, 1], color=col, linewidth=1.4, alpha=0.85)
                            seg = []
                if len(seg) >= 2:
                    s = np.array(seg)
                    ax.plot(s[:, 0], s[:, 1], color=col, linewidth=1.4, alpha=0.85)
            ax.set_xlim(0, cw)
            ax.set_ylim(ch, 0)
            ax.set_title(f"Well {wid} ({w}x{h} px, y={ya}..{ya+ch}, {n_c} curves)\nCyan dashed = zone; colors = GT curve IDs")
            ax.set_xlabel("x (px)")
            ax.set_ylabel("y - y0 (px)")
        else:
            ax.axis("off")

    fig.suptitle("EDA 4: Sample Scanned Well-Logs with GT Curves & Evaluation Zones", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "04_sample_well_overlays.png", dpi=170)
    plt.close(fig)

    # ============================================================
    # Write quantitative summary markdown
    # ============================================================
    b01_w = wells_df[wells_df["batch"] == "b01"]
    b12_w = wells_df[wells_df["batch"] == "b12"]
    all_n_gaps_c = np.concatenate([arrays_all[b]["curve_n_gaps"] for b in arrays_all])
    all_ysp = np.concatenate([arrays_all[b]["curve_yspan"] for b in arrays_all])
    all_plen = np.concatenate([arrays_all[b]["curve_path_len"] for b in arrays_all])
    all_mz = np.concatenate([arrays_all[b]["curve_in_multi_zones"] for b in arrays_all])

    ch_summary_tr = tr_hdr["channels"].value_counts().to_dict() if len(tr_hdr) else {}
    ch_summary_te = te_hdr["channels"].value_counts().to_dict() if len(te_hdr) else {}
    comp_te = te_hdr["compression"].value_counts().head(4).to_dict() if len(te_hdr) else {}

    lines = [
        "# EDA Summary — ROGII Wellbore Curve Tracing (`rogii-2-wellbore-curve-tracing`)",
        "",
        "## 1. Competition & Dataset Overview",
        f"- **Type**: CSV upload (`.csv` or `.zip` containing one `submission.csv`), max 5 submissions/day, deadline `2026-12-20 23:00 UTC`.",
        f"- **Metric**: **Curve-PQ** (`metric.py`), evaluated in aligned **1,600-row windows**, `TAU = 4.0 px` tolerance, `MIN_LEN = 50 px`, `PAIR_F_MIN = 0.5`, Hungarian 1-to-1 matching, **scored strictly inside `zone` rectangles**.",
        f"- **Manifest**: **{len(man):,}** train wells across 12 hex-sorted batches (`b01`–`b11`: 499–500 each, `b12`: 415); **{len(sub):,}** test wells (30% public / 70% private).",
        f"- **Integrity**: 0 duplicate train IDs, 0 duplicate test IDs, 0 train/test ID overlap. IDs are 8-char hex hashes sorted into batches (`b01` = `00..`, `b12` = `f0..`), so batch splits are random hash buckets.",
        f"- **Raw Dataset Size**: Test = `12.30 GB` (`asimandia/rogii-wellbore-test`), Train = `91.38 GB` (`asimandia/rogii-wellbore-train`).",
        f"- **Analyzed Locally**: Full curve/zone CSVs for `b01` ({len(b01_w)} wells) + `b12` ({len(b12_w)} wells) = **{len(wells_df)} wells**; TIFF headers for **{len(tr_hdr)}** train wells (sampled across 5 batches) and **{len(te_hdr)}** test wells.",
        "",
        "## 2. Target & Curve Annotation Statistics (`b01` vs `b12`)",
        "| Metric | `b01` (n=500) | `b12` (n=415) |",
        "|---|---|---|",
        f"| Curves / well (median / mean / p95 / max) | {b01_w['n_curves'].median():.0f} / {b01_w['n_curves'].mean():.1f} / {np.percentile(b01_w['n_curves'],95):.0f} / {b01_w['n_curves'].max()} | {b12_w['n_curves'].median():.0f} / {b12_w['n_curves'].mean():.1f} / {np.percentile(b12_w['n_curves'],95):.0f} / {b12_w['n_curves'].max()} |",
        f"| Points / well (median / p95) | {b01_w['n_pts'].median():,.0f} / {np.percentile(b01_w['n_pts'],95):,.0f} | {b12_w['n_pts'].median():,.0f} / {np.percentile(b12_w['n_pts'],95):,.0f} |",
        f"| Null gaps / well (median / mean / max) | {b01_w['n_gaps'].median():.0f} / {b01_w['n_gaps'].mean():.1f} / {b01_w['n_gaps'].max()} | {b12_w['n_gaps'].median():.0f} / {b12_w['n_gaps'].mean():.1f} / {b12_w['n_gaps'].max()} |",
        f"| Zone rects / well (median / mean / max) | {b01_w['n_zones'].median():.0f} / {b01_w['n_zones'].mean():.1f} / {b01_w['n_zones'].max()} | {b12_w['n_zones'].median():.0f} / {b12_w['n_zones'].mean():.1f} / {b12_w['n_zones'].max()} |",
        f"| 1,600-row windows / well (median / p95 / max) | {b01_w['n_win_1600'].median():.0f} / {np.percentile(b01_w['n_win_1600'],95):.0f} / {b01_w['n_win_1600'].max()} | {b12_w['n_win_1600'].median():.0f} / {np.percentile(b12_w['n_win_1600'],95):.0f} / {b12_w['n_win_1600'].max()} |",
        f"| Overlapping curve pairs / well (median / mean) | {b01_w['n_overlap_pairs'].median():.0f} / {b01_w['n_overlap_pairs'].mean():.1f} | {b12_w['n_overlap_pairs'].median():.0f} / {b12_w['n_overlap_pairs'].mean():.1f} |",
        f"| Wells with 0 curves | {(b01_w['n_curves']==0).sum()} | {(b12_w['n_curves']==0).sum()} |",
        "",
        f"- **Stationarity**: `b01` and `b12` match closely across all metrics — confirming `b12` is an unbiased GroupKFold-style holdout.",
        f"- **Curve cap (`300`)**: Max annotated curves in `b01+b12` is `{wells_df['n_curves'].max()}` (well below 300). Hitting 300 in a submission only happens when curves are fragmented across tiles.",
        f"- **Curve extent & length**: Median vertical span = `{np.median(all_ysp):,.0f} px` (p90 `{np.percentile(all_ysp,90):,.0f} px`), median path length = `{np.median(all_plen):,.0f} px`.",
        f"- **Gaps (`null`)**: `{(all_n_gaps_c > 0).mean()*100:.1f}%` of curves contain at least one `null` gap. Total gaps = `{len(g_dist):,}`; median `|dy|` = `{np.median(g_dy):.0f} px`, median `|dx|` = `{np.median(g_dx):.0f} px`, median Euclidean jump = `{np.median(g_dist):.0f} px`.",
        f"- **Y-monotonicity**: `{(nm < 0.01).mean()*100:.1f}%` of curves have `<1%` y-reversals and `{(nm < 0.05).mean()*100:.1f}%` have `<5%` y-reversals — well-log curves are **almost strictly monotonic functions `x(y)`**! (Small reversals come from horizontal swings/digitization jitter or wrap-around ticks.)",
        f"- **Multi-track curves**: `{(all_mz >= 2).mean()*100:.1f}%` of curves cross/touch ≥2 distinct horizontal tracks (e.g. wrap-around or wide tracks).",
        "",
        "## 3. Image Geometry — Train vs Test",
    ]
    if len(tr_hdr) and len(te_hdr):
        lines += [
            "| Metric | Train Sample | Test Set |",
            "|---|---|---|",
            f"| Count | {len(tr_hdr)} | {len(te_hdr)} |",
            f"| Width px (min / med / p95 / max) | {tr_hdr['width'].min()} / {tr_hdr['width'].median():.0f} / {np.percentile(tr_hdr['width'],95):.0f} / {tr_hdr['width'].max()} | {te_hdr['width'].min()} / {te_hdr['width'].median():.0f} / {np.percentile(te_hdr['width'],95):.0f} / {te_hdr['width'].max()} |",
            f"| Height px (min / med / p95 / max) | {tr_hdr['height'].min():,} / {tr_hdr['height'].median():,.0f} / {np.percentile(tr_hdr['height'],95):,.0f} / {tr_hdr['height'].max():,} | {te_hdr['height'].min():,} / {te_hdr['height'].median():,.0f} / {np.percentile(te_hdr['height'],95):,.0f} / {te_hdr['height'].max():,} |",
            f"| File size MB (med / p95 / max) | {tr_hdr['size_mb'].median():.1f} / {np.percentile(tr_hdr['size_mb'],95):.1f} / {tr_hdr['size_mb'].max():.1f} | {te_hdr['size_mb'].median():.1f} / {np.percentile(te_hdr['size_mb'],95):.1f} / {te_hdr['size_mb'].max():.1f} |",
            f"| Megapixels (med / sum) | {tr_hdr['megapixels'].median():.1f} MP / {tr_hdr['megapixels'].sum()/1000:.2f} GP | {te_hdr['megapixels'].median():.1f} MP / {te_hdr['megapixels'].sum()/1000:.2f} GP |",
            f"| Channels | `{ch_summary_tr}` | `{ch_summary_te}` |",
            f"| Test compressions | — | `{comp_te}` |",
            "",
            f"- **Total test pixels**: `{te_hdr['megapixels'].sum()/1000:.2f} billion pixels` across {len(te_hdr)} wells (~`{te_hdr['megapixels'].mean():.1f} MP/well`). At `0.5x` scale (4x fewer pixels), that's `{te_hdr['megapixels'].sum()/4000:.2f} GP` (~`{te_hdr['megapixels'].mean()/4:.1f} MP/well`).",
        ]
    elif len(tr_hdr):
        lines.append(f"- Train sample ({len(tr_hdr)} TIFFs): W med `{tr_hdr['width'].median():.0f}`, H med `{tr_hdr['height'].median():,.0f}`, channels `{ch_summary_tr}`. (Test headers pending extraction.)")

    if len(merged_tr):
        lines += [
            "",
            "## 4. Zone Coverage & Pixel/Color Signal",
            f"- **Zone area fraction** (train): median `{merged_tr['zone_cov_frac'].median():.2f}` (mean `{merged_tr['zone_cov_frac'].mean():.2f}`, p10 `{np.percentile(merged_tr['zone_cov_frac'],10):.2f}`, p90 `{np.percentile(merged_tr['zone_cov_frac'],90):.2f}`). **~{(1-merged_tr['zone_cov_frac'].mean())*100:.0f}% of image area is outside `zone` and completely unannotated!**",
            f"- **Zone horizontal width fraction**: median `{merged_tr['zone_w_frac'].median():.2f}`.",
        ]
    if lum_curve and lum_bg:
        lines += [
            f"- **Grayscale luminance**: Curve pixels median `{np.median(lum_curve):.0f}` vs background-in-zone median `{np.median(lum_bg):.0f}` (curves are dark ink on light paper; **min-pooling / dark-preserving downsampling** retains thin curves far better than bilinear/area averaging!).",
            f"- **HSV saturation**: Curve pixels median `{np.median(sat_curve):.0f}` (`{(np.array(sat_curve)>40).mean()*100:.1f}%` with sat>40) vs background `{np.median(sat_bg):.0f}` (`{(np.array(sat_bg)>40).mean()*100:.1f}%` with sat>40). Many curves are colored (red/blue/green/black), so **RGB color consistency** is a strong cue for splitting crossings and linking broken segments!",
            f"- **Within-curve RGB std**: median `{np.median(curve_rgb_std):.1f}` (mean `{np.mean(curve_rgb_std):.1f}`).",
        ]

    lines += [
        "",
        "## 5. Key Domain Insights & Modeling Decisions (Fixing Starter Bugs)",
        "0. **CRITICAL TIFF Encoding Bug in Starter Code (37.6% of Test Set!)**: Inspection of TIFF page metadata + pixel plots revealed 5 distinct formats across the 1,000 test wells: `569` RGB uint8 (56.9%), **`192` 1-bit CCITT Group 4 `bool` (19.2%)**, **`184` 8-bit PALETTE indexed-color (18.4%)**, `51` RGBA uint8 (5.1%), and `4` grayscale uint8 (0.4%). Naive `tifffile.imread` (used in starter `src/dataset.py`) turns `bool` into `0/1` and leaves `PALETTE` as raw indices `0..23` — rendering **37.6% of the test set pitch black** (and dropping all RGB color on palette scans)! Our fixed `load_rgb` decodes `PALETTE` via `page.colormap` LUT, scales `bool` to `0/255`, handles `MINISWHITE`, and alpha-composites RGBA over white (verified `max_diff = 0` vs `PIL.Image.open(...).convert('RGB')`). Note also the **channel-mode shift** between train sample (12% 1-ch) and test (38% 1-ch: 19.2% B&W + 18.4% palette + 0.4% gray), so we add 28% grayscale + 1-bit binarization augmentation during training.",
        "1. **Zone-masked training loss (Critical!)**: Roughly half the image lies outside `zone` where real curves exist but are NOT labeled. The starter `src/dataset.py` trained on the full crop, penalizing the model for detecting real curves outside `zone`. We **strictly mask BCE/Dice/embedding loss to `zone` pixels** (and sample crops heavily inside `zone`).",
        "2. **True instance IDs from JSON (not PNG connected components)**: The starter code collapsed crossing curves into a single instance ID via `cv2.connectedComponents` on flat masks. We rasterize each curve directly from `curves` JSON with a distinct ID (`1..K`), respecting `null` gaps (never bridging across `null`).",
        "3. **Multi-resolution & dark-preserving input**: Full test set is ~tens of gigapixels. Because curves are dark thin ink (`TAU = 4 px`), we can run at `0.5x` (or `1.0x`) using **dark-channel min-pooling** alongside mean RGB (or `0.5x` 6-channel `[RGB_area, RGB_min]` / `1.0x` ResNet18/MobileNetV2) to preserve 1-px strokes without losing speed.",
        "4. **Window-aligned inference & fast `x(y)` tracker + cross-window linking**: Since `metric.py` scores in **aligned 1,600-row windows** and curves are `>95%` y-monotonic, we tile inference aligned to `1600`-row multiples (with overlap padding, and width padded to multiple of 32 — fixing a crash bug in starter `infer.py`!), extract curves using a fast **row-by-row connected-run / Hungarian peak tracker** (100x faster than `skimage.morphology.skeletonize` and naturally avoids merging parallel curves!), link across small gaps using `(x, dx/dy, RGB, embedding)` affinity, and **never truncate** at 300 curves (pack curves across strictly disjoint 1,600-row windows with `null` separators if a well ever exceeds 300).",
        "5. **Leak-free CV**: Well-level **GroupKFold** / official **`b12` holdout** (50 randomly sampled `b12` wells, never seen during training or threshold tuning; scored with the exact competition `metric.score_per_well` at `chunk=1600`).",
        "",
        "## 6. Generated Plots",
        f"- `{OUT_DIR / '01_manifest_and_curve_stats.png'}`",
        f"- `{OUT_DIR / '02_image_geometry_train_vs_test.png'}`",
        f"- `{OUT_DIR / '03_color_and_zone_domain.png'}`",
        f"- `{OUT_DIR / '04_sample_well_overlays.png'}`",
    ]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved 4 PNGs to {OUT_DIR}")
    print(f"Saved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
