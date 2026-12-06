"""Download ROGII public Kaggle datasets (requires kaggle.json)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .paths import ROOT, TEST, TRAIN, ensure_dirs

TRAIN_DS = "asimandia/rogii-wellbore-train"
TEST_DS = "asimandia/rogii-wellbore-test-and-tools"


def _kaggle_creds_ok() -> Path | None:
    path = Path.home() / ".kaggle" / "kaggle.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("username") and data.get("key"):
            return path
    except Exception:  # noqa: BLE001
        return None
    return None


def main() -> None:
    ensure_dirs()
    creds = _kaggle_creds_ok()
    if creds is None:
        print(
            "Missing Kaggle API credentials.\n"
            "1) Join https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing\n"
            "2) Account → Settings → API → Create New Token\n"
            f"3) Save the file as {Path.home() / '.kaggle' / 'kaggle.json'}\n"
            "4) Re-run: python -m src.download"
        )
        sys.exit(2)

    os.environ.setdefault("KAGGLE_CONFIG_DIR", str(creds.parent))
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print("Downloading train dataset (large) →", TRAIN)
    api.dataset_download_files(TRAIN_DS, path=str(TRAIN), unzip=True, quiet=False)
    print("Downloading test + tools →", TEST)
    api.dataset_download_files(TEST_DS, path=str(TEST), unzip=True, quiet=False)
    print("Done. Root:", ROOT)


if __name__ == "__main__":
    main()
