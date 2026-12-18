"""Download ROGII public Kaggle datasets (requires KGAT access_token)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .paths import ROOT, TEST, TRAIN, ensure_dirs

TRAIN_DS = "asimandia/rogii-wellbore-train"
TEST_DS = "asimandia/rogii-wellbore-test"


def _token_path() -> Path | None:
    for name in ("access_token", "access_token.txt", "kaggle.json"):
        path = Path.home() / ".kaggle" / name
        if path.exists() and path.stat().st_size > 0:
            return path
    if os.environ.get("KAGGLE_API_TOKEN"):
        return Path.home() / ".kaggle"  # env-only
    return None


def main() -> None:
    ensure_dirs()
    creds = _token_path()
    if creds is None:
        print(
            "Missing Kaggle API credentials.\n"
            "1) Join https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing\n"
            "2) Account → Settings → API → Generate New Token (KGAT_...)\n"
            f"3) Save as {Path.home() / '.kaggle' / 'access_token'} or set KAGGLE_API_TOKEN\n"
            "4) Re-run: python -m src.download"
        )
        sys.exit(2)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print("Downloading test + tools →", TEST)
    api.dataset_download_files(TEST_DS, path=str(TEST), unzip=True, quiet=False)
    print("Downloading train dataset (large) →", TRAIN)
    api.dataset_download_files(TRAIN_DS, path=str(TRAIN), unzip=True, quiet=False)
    print("Done. Root:", ROOT)


if __name__ == "__main__":
    main()
