"""Submit submission.csv.zip to the ROGII Kaggle competition."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .paths import SUBMISSIONS


COMP = "rogii-2-wellbore-curve-tracing"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file",
        type=Path,
        default=SUBMISSIONS / "submission.csv.zip",
    )
    parser.add_argument("--message", type=str, default="U-Net + embeddings")
    args = parser.parse_args()

    has_creds = any(
        (Path.home() / ".kaggle" / n).exists()
        for n in ("access_token", "access_token.txt", "kaggle.json")
    ) or bool(os.environ.get("KAGGLE_API_TOKEN"))
    if not has_creds:
        print("Missing Kaggle credentials (~/.kaggle/access_token or kaggle.json) — cannot submit.")
        sys.exit(2)
    if not args.file.exists():
        print(f"Missing {args.file}. Run: python -m src.infer")
        sys.exit(2)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.competition_submit(
        file_name=str(args.file),
        message=args.message,
        competition=COMP,
    )
    print("Submitted", args.file)


if __name__ == "__main__":
    main()
