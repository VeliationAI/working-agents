"""Download competition data via Kaggle API (requires invitation)."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from paths import COMPETITION, DATA, ROOT


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Install kaggle package first.", file=sys.stderr)
        return 1

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {COMPETITION} → {DATA}")
    try:
        api.competition_download_files(COMPETITION, path=str(DATA), quiet=False, force=True)
    except Exception as e:
        print(
            "\nDOWNLOAD FAILED.\n"
            f"  {type(e).__name__}: {e}\n"
            "This competition is invitation-only (NTU 2026 ML course).\n"
            "Error usually means: Permission 'competitions.participate' was denied.\n"
            "Invite/switch to the course-registered Kaggle account, then re-run.\n",
            file=sys.stderr,
        )
        return 2

    zips = list(DATA.glob("*.zip"))
    for zpath in zips:
        print(f"Extracting {zpath.name}")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(DATA)
    print("Done. Train images:", len(list((DATA / "train" / "images").glob("*"))) if (DATA / "train" / "images").exists() else 0)
    print(f"Project root: {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
