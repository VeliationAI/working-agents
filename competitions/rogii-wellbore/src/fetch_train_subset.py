"""Download a diverse multi-batch subset of training curve CSVs and TIFFs to fast local disk."""
from __future__ import annotations

import concurrent.futures as cf
import random
import time
from pathlib import Path
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
REPO_TRAIN = ROOT / "data" / "train"
LOCAL_TRAIN = Path(r"C:\Users\akhil\AppData\Local\rogii_data\train")
LOCAL_TRAIN.mkdir(parents=True, exist_ok=True)

TRAIN_DS = "asimandia/rogii-wellbore-train"

api = KaggleApi()
api.authenticate()

# Download extra curve CSVs if missing
for b in ["b02", "b03", "b06"]:
    fname = f"train_curves_{b}.csv"
    if (REPO_TRAIN / fname).exists() or (LOCAL_TRAIN / fname).exists():
        print(f"Have {fname}")
        continue
    t0 = time.time()
    print(f"Downloading {fname}...", flush=True)
    api.dataset_download_file(TRAIN_DS, fname, path=str(LOCAL_TRAIN), force=False, quiet=True)
    print(f"  done in {time.time()-t0:.1f}s", flush=True)

man = pd.read_csv(REPO_TRAIN / "train_manifest.csv", dtype=str)
rng = random.Random(42)

# Sample wells per batch (fixed seed 42)
plan = {
    "b01": 45,
    "b02": 45,
    "b03": 45,
    "b06": 45,
    "b12": 50,
}

tasks: list[tuple[str, str, Path]] = []
for part, n in plan.items():
    ids = sorted(man.loc[man["part"] == part, "id"].tolist())
    chosen = rng.sample(ids, min(n, len(ids)))
    out_dir = LOCAL_TRAIN / f"train_images_{part}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for wid in chosen:
        dst = out_dir / f"{wid}.tif"
        if not dst.exists() or dst.stat().st_size == 0:
            tasks.append((f"train_images_{part}/{wid}.tif", wid, out_dir))

print(f"Need to download {len(tasks)} train TIFFs...", flush=True)

def _dl(item: tuple[str, str, Path]) -> tuple[str, int, str]:
    remote, wid, out_dir = item
    try:
        a = KaggleApi()
        a.authenticate()
        a.dataset_download_file(TRAIN_DS, remote, path=str(out_dir), force=False, quiet=True)
        # kagglesdk may save as out_dir/wid.tif or out_dir/train_images_bXX/wid.tif
        p1 = out_dir / f"{wid}.tif"
        p2 = out_dir / remote
        if not p1.exists() and p2.exists():
            p2.rename(p1)
        # Sometimes zipped as .tif.zip
        pz = out_dir / f"{wid}.tif.zip"
        if not p1.exists() and pz.exists():
            import zipfile
            with zipfile.ZipFile(pz) as zf:
                zf.extractall(out_dir)
            pz.unlink(missing_ok=True)
        sz = p1.stat().st_size if p1.exists() else 0
        return wid, sz, ""
    except Exception as e:
        return wid, 0, str(e)

t0 = time.time()
ok = 0
total_bytes = 0
errs = 0
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    for i, (wid, sz, err) in enumerate(ex.map(_dl, tasks), 1):
        if sz > 0:
            ok += 1
            total_bytes += sz
        else:
            errs += 1
            if errs <= 10:
                print(f"  ERR {wid}: {err}", flush=True)
        if i % 25 == 0 or i == len(tasks):
            dt = time.time() - t0
            print(f"  {i}/{len(tasks)} ok={ok} err={errs} {total_bytes/1e9:.2f} GB ({total_bytes/1e6/max(dt,1):.1f} MB/s)", flush=True)

print("Done train subset download.", flush=True)
