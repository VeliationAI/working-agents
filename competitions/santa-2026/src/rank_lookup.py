"""Look up our live Santa 2026 rank and nearby scores."""
from __future__ import annotations

import csv
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "santa-2026"
ROOT = Path(__file__).resolve().parents[1]
LB = ROOT / "tmp_lb"


def main():
    api = KaggleApi()
    api.authenticate()
    LB.mkdir(parents=True, exist_ok=True)
    api.competition_leaderboard_download(COMP, path=str(LB), quiet=False)
    zpath = next(LB.glob("santa-2026*.zip"))
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(LB)
    csv_path = max(LB.glob("*publicleaderboard*.csv"), key=lambda p: p.stat().st_mtime)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print("lb_file", csv_path.name, "teams", len(rows))
    ours = [
        r
        for r in rows
        if "akhilchintu987" in (r.get("TeamMemberUserNames") or "").lower()
        or (r.get("TeamName") or "").lower() == "akhilchintu987"
    ]
    print("ours", ours)
    scores = [int(float(r["Score"])) for r in rows]
    target = 124190
    better = sum(1 for s in scores if s < target)
    equal = sum(1 for s in scores if s == target)
    worse = sum(1 for s in scores if s > target)
    print(f"score {target}: better={better} equal={equal} worse={worse} implied_rank_if_tied={better+1}")
    for q in (1, 10, 50, 100, 200, 400, 500, 600, 800, 1000):
        if q <= len(rows):
            print(f"  rank {q}: {rows[q-1]['TeamName']} {rows[q-1]['Score']}")

    print("\n=== SUBMISSIONS ===")
    for s in api.competition_submissions(COMP)[:5]:
        print(
            getattr(s, "ref", None),
            getattr(s, "date", None),
            getattr(s, "status", None),
            getattr(s, "public_score", None),
            getattr(s, "description", None),
        )

    print("\n=== COMP ===")
    resp = api.competitions_list(search=COMP)
    comps = getattr(resp, "competitions", resp)
    for c in comps:
        if "santa-2026" in str(getattr(c, "ref", "")):
            print(
                "deadline", c.deadline,
                "teams", c.team_count,
                "entered", getattr(c, "user_has_entered", None),
                "rank", getattr(c, "user_rank", None),
                "daily", c.max_daily_submissions,
            )


if __name__ == "__main__":
    main()
