"""Poll the latest Santa 2026 submission until it scores or fails."""
from __future__ import annotations

import time
from datetime import datetime, timezone

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "santa-2026"


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    deadline = time.time() + 600
    last = None
    while time.time() < deadline:
        ss = api.competition_submissions(COMP)
        if not ss:
            print("no submissions yet")
            time.sleep(15)
            continue
        s = ss[0]
        last = s
        status = str(getattr(s, "status", ""))
        print(
            f"{datetime.now(timezone.utc).isoformat()} ref={getattr(s, 'ref', None)} "
            f"status={status} pub={getattr(s, 'public_score', None)} "
            f"err={getattr(s, 'error_description', None)} desc={getattr(s, 'description', None)}"
        )
        if status.lower() in {"complete", "completed", "error", "failed"} or getattr(s, "public_score", None):
            if status.lower() not in {"pending", "submitted"}:
                break
        time.sleep(20)

    print("\n=== LEADERBOARD SNAPSHOT ===")
    rows = api.competition_leaderboard_view(COMP)
    for i, r in enumerate(rows[:5], 1):
        print(f"  #{i} {getattr(r, 'team_name', None)} {getattr(r, 'score', None)}")

    try:
        api.competition_leaderboard_download(COMP, path=".", quiet=True)
    except Exception as e:
        print("lb download skip", e)

    if last is not None:
        print(
            "FINAL",
            getattr(last, "ref", None),
            getattr(last, "status", None),
            getattr(last, "public_score", None),
        )


if __name__ == "__main__":
    main()
