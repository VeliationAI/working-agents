"""Re-download frontier datasets that updated after the first pull and rescore."""
from __future__ import annotations

import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import load_puzzles, score_submission

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tmp_lb" / "datasets"
DATASETS = [
    "ozertuu/santa-2026-sota-portfolio-programs",
    "goodpjw2008/santa-2026-dag-lns-programs",
    "ishankarnick/santa-2026-frontier-programs",
]


def main():
    api = KaggleApi()
    api.authenticate()
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    for ref in DATASETS:
        dest = DEST / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print("REFRESH", ref)
        api.dataset_download_files(ref, path=str(dest), unzip=True, quiet=False, force=True)
        for name in ("best_programs.csv", "our_programs.csv", "public_frontier.csv", "submission.csv"):
            path = dest / name
            if not path.exists():
                continue
            try:
                total, per = score_submission(puzzles, path)
                print(f"  {name}: VALID {total}")
            except Exception as e:
                print(f"  {name}: skip/invalid ({e})")


if __name__ == "__main__":
    main()
