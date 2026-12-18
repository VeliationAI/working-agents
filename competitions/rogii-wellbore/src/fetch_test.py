"""Resume download of asimandia/rogii-wellbore-test.zip (unzip=False) then extract to fast local disk."""
from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

ZIP_DIR = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore\data\test")
OUT_DIR = Path(r"C:\Users\akhil\AppData\Local\rogii_data\test")
ZIP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

zip_path = ZIP_DIR / "rogii-wellbore-test.zip"
print(f"Start size of {zip_path}: {zip_path.stat().st_size if zip_path.exists() else 0} bytes", flush=True)

api = KaggleApi()
api.authenticate()

t0 = time.time()
print("Downloading/resuming asimandia/rogii-wellbore-test...", flush=True)
api.dataset_download_files("asimandia/rogii-wellbore-test", path=str(ZIP_DIR), unzip=False, quiet=True)
print(f"Download finished in {time.time()-t0:.1f}s; size={zip_path.stat().st_size if zip_path.exists() else 0}", flush=True)

if zip_path.exists() and zip_path.stat().st_size > 10_000_000_000:
    t1 = time.time()
    print(f"Extracting {zip_path} -> {OUT_DIR} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        print(f"  {len(members)} entries in zip", flush=True)
        for i, m in enumerate(members, 1):
            target = OUT_DIR / m.filename
            if target.exists() and target.stat().st_size == m.file_size:
                continue
            zf.extract(m, OUT_DIR)
            if i % 200 == 0:
                print(f"  extracted {i}/{len(members)} ({time.time()-t1:.0f}s)", flush=True)
    print(f"Extraction finished in {time.time()-t1:.1f}s", flush=True)
else:
    print("ERROR: zip_path missing or too small!", flush=True)
