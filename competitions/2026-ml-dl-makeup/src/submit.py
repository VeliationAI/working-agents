"""Submit submission.csv to Kaggle (requires participate permission)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import COMPETITION, ROOT, SUBMISSIONS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=SUBMISSIONS / "submission.csv")
    ap.add_argument("--message", default="")
    args = ap.parse_args()

    if not args.file.exists():
        print(f"Missing {args.file}. Run predict.py first.", file=sys.stderr)
        return 2

    msg = args.message or f"makeup segformer {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("kaggle package required", file=sys.stderr)
        return 1

    api = KaggleApi()
    api.authenticate()
    print(f"Submitting {args.file} → {COMPETITION}")
    try:
        result = api.competition_submit(str(args.file), msg, COMPETITION)
        print(result)
    except Exception as e:
        print(
            f"SUBMIT FAILED: {type(e).__name__}: {e}\n"
            "Need competitions.participate (invitation). "
            "Update STATUS.md after a successful submit.",
            file=sys.stderr,
        )
        return 2

    # Append to STATUS
    status = ROOT / "STATUS.md"
    line = (
        f"\n## Submission log\n\n"
        f"- `{args.file.name}` — {msg} — {datetime.now(timezone.utc).isoformat()}\n"
        f"- API result: `{result}`\n"
    )
    with status.open("a", encoding="utf-8") as f:
        f.write(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
