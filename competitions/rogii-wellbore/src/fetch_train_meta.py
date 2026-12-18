"""Download train_manifest.csv, train_curves_b12.csv, and inspect file structure + Kaggle kernels."""
from __future__ import annotations

import os
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
# Store large raw data in data/ (or local cache)
TRAIN_META = ROOT / "data" / "train"
TRAIN_META.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

TRAIN_DS = "asimandia/rogii-wellbore-train"
COMP = "rogii-2-wellbore-curve-tracing"

# Download train_manifest.csv and train_curves_b12.csv (337 MB) and train_curves_b01.csv (438 MB)
for fname in ["train_manifest.csv", "train_curves_b12.csv", "train_curves_b01.csv"]:
    dest = TRAIN_META / fname
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"Already exists: {fname} ({dest.stat().st_size/1e6:.1f} MB)")
        continue
    t0 = time.time()
    print(f"Downloading {fname}...")
    try:
        api.dataset_download_file(TRAIN_DS, fname, path=str(TRAIN_META), force=False, quiet=False)
        print(f"  done in {time.time()-t0:.1f}s")
    except Exception as e:
        print(f"  err: {e}")

# Check if train_manifest.csv is actually in TRAIN_DS or COMP
print("\nFiles in data/train:")
for p in sorted(TRAIN_META.iterdir()):
    print(f"  {p.name}: {p.stat().st_size/1e6:.2f} MB")

# Check top public kernels on competition (for baseline awareness)
try:
    ks = api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=10)
    if hasattr(ks, "kernels"):
        ks = ks.kernels
    print(f"\n=== TOP KERNELS ({len(ks)}) ===")
    for k in ks[:10]:
        print(" ", getattr(k, "ref", k), "|", getattr(k, "title", ""), "| votes:", getattr(k, "total_votes", getattr(k, "totalVotes", None)))
except Exception as e:
    print("kernels_list err:", e)
