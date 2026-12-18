"""Upload trained checkpoint(s) to a private Kaggle dataset for fast GPU inference."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
STAGE = Path(r"C:\Users\akhil\AppData\Local\rogii_data\kaggle_ds_stage")
if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)

for name in ["eda_v1_r18_6ch.pt", "eda_v2_r34_6ch.pt"]:
    src = ROOT / "checkpoints" / name
    assert src.exists(), f"Missing {src}"
    shutil.copy2(src, STAGE / name)
    print(f"Staged {name} ({src.stat().st_size/1e6:.1f} MB)")

meta = {
    "title": "ROGII Wellbore EDA Weights",
    "id": "akhilchintu987/rogii-eda-weights",
    "licenses": [{"name": "CC0-1.0"}],
}
(STAGE / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

api = KaggleApi()
api.authenticate()
try:
    api.dataset_create_new(folder=str(STAGE), public=False, quiet=False)
    print("Created dataset akhilchintu987/rogii-eda-weights!")
except Exception as e:
    print("Create returned:", e, "-> trying new version...")
    api.dataset_create_version(folder=str(STAGE), version_notes="Update weights", quiet=False, delete_old_versions=True)
    print("Updated dataset akhilchintu987/rogii-eda-weights!")
