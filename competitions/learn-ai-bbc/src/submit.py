"""Submit a CSV to the learn-ai-bbc competition via Kaggle API."""
from __future__ import annotations

import argparse
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = "learn-ai-bbc"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--file",
        type=Path,
        default=ROOT / "submissions" / "submission.csv",
    )
    p.add_argument(
        "--message",
        type=str,
        default="TF-IDF word+char blend_top3 (SVC/SGD)",
    )
    args = p.parse_args()
    api = KaggleApi()
    api.authenticate()
    result = api.competition_submit(str(args.file), args.message, COMP)
    print("submit result:", result)
    print("file:", args.file)


if __name__ == "__main__":
    main()
