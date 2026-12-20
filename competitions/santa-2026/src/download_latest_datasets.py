"""Download the newest public Santa 2026 program datasets."""
from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
DEST_ROOT = ROOT / "tmp_lb" / "datasets"

DATASETS = [
    "ishankarnick/santa-2026-frontier-programs",
    "georgymamarin/santa-2026-two-program-lineages",
    "boruikang/santa-2026-leaderboard-and-baseline-intel",
    "zhurunda/santa-2026-verified-frontier-programs",
    "evgendvorkin/santa-2026-arithmetic-program-atlas",
    "alexchilton/santa-2026-rudolph-programs",
]


def main():
    api = KaggleApi()
    api.authenticate()
    for ref in DATASETS:
        dest = DEST_ROOT / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print("DL", ref)
        try:
            api.dataset_download_files(ref, path=str(dest), unzip=True, quiet=False)
            for p in sorted(dest.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".csv", ".json", ".txt", ".md"}:
                    print("  ", p.relative_to(dest), p.stat().st_size)
        except Exception as e:
            print("  ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
