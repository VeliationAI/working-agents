"""Submit a verified Santa 2026 CSV if a daily slot is available."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import load_puzzles, score_submission

COMP = "santa-2026"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUB = ROOT / "submissions" / "submission.csv"
MAX_DAILY = 100


def submissions_today(api: KaggleApi) -> tuple[int, list]:
    ss = api.competition_submissions(COMP)
    today = datetime.now(timezone.utc).date()
    count = 0
    rows = []
    for s in ss:
        date_s = str(getattr(s, "date", ""))
        rows.append(s)
        if date_s.startswith(str(today)):
            count += 1
    return count, rows


def main() -> int:
    sub_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SUB
    message = sys.argv[2] if len(sys.argv) > 2 else "verified public merge"
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    total, per = score_submission(puzzles, sub_path)
    print(f"local_valid total={total} puzzles={len(per)} file={sub_path}")

    api = KaggleApi()
    api.authenticate()
    today_cnt, existing = submissions_today(api)
    print(f"submissions_today_utc={today_cnt} existing_total={len(existing)} quota={MAX_DAILY}")
    if today_cnt >= MAX_DAILY:
        print("NO_SLOT")
        return 2

    result = api.competition_submit(str(sub_path), message, COMP, quiet=False)
    print("SUBMIT_RESULT", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
