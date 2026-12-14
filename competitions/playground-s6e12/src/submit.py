"""Submit latest submission.csv to playground-series-s6e12."""

from __future__ import annotations

import argparse
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = "playground-series-s6e12"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=ROOT / "submissions" / "submission.csv")
    p.add_argument("--message", type=str, default="S6E12 LGB+XGB+Cat OOF blend")
    args = p.parse_args()
    api = KaggleApi()
    api.authenticate()
    api.competition_submit(str(args.file), args.message, COMP)
    print("submitted", args.file)


if __name__ == "__main__":
    main()
