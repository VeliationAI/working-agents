"""Refresh leaderboard rank and submission status after the first submit."""
from __future__ import annotations

import csv
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "the-pokemon-company-ptcg-ai-battle-challenge-playground"
ROOT = Path(__file__).resolve().parents[1]
LB_DIR = ROOT / "tmp_lb"
USER = "akhilchintu987"


def main() -> None:
    api = KaggleApi()
    api.authenticate()

    print("=== SUBMISSIONS ===")
    ss = api.competition_submissions(COMP)
    rows = getattr(ss, "submissions", None) or ss
    for s in rows:
        print(
            f"ref={getattr(s, 'ref', None)} date={getattr(s, 'date', None)} "
            f"status={getattr(s, 'status', None)} pub={getattr(s, 'public_score', None)} "
            f"file={getattr(s, 'file_name', None)} desc={getattr(s, 'description', None)} "
            f"err={getattr(s, 'error_description', None)}"
        )

    print("\n=== COMPETITION ===")
    resp = api.competitions_list(search=COMP)
    comps = getattr(resp, "competitions", None) or resp
    for c in comps:
        ref = str(getattr(c, "ref", ""))
        if COMP in ref:
            print(
                "teams",
                getattr(c, "team_count", None) or getattr(c, "teamCount", None),
                "entered",
                getattr(c, "user_has_entered", None) or getattr(c, "userHasEntered", None),
                "rank",
                getattr(c, "user_rank", None) or getattr(c, "userRank", None),
                "deadline",
                getattr(c, "deadline", None),
            )

    print("\n=== LEADERBOARD ===")
    LB_DIR.mkdir(parents=True, exist_ok=True)
    api.competition_leaderboard_download(COMP, path=str(LB_DIR), quiet=False)
    zips = list(LB_DIR.glob("*.zip"))
    zpath = max(zips, key=lambda p: p.stat().st_mtime)
    with zipfile.ZipFile(zpath) as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        text = zf.read(name).decode("utf-8")
    table = list(csv.DictReader(text.splitlines()))
    print("file", zpath.name, "rows", len(table))
    print("top1", table[0])
    ours = []
    for r in table:
        blob = " ".join(str(v) for v in r.values()).lower()
        if USER.lower() in blob or "akhil" in blob:
            ours.append(r)
    print("ours", ours)
    # score==600 neighborhood
    around = [r for r in table if str(r.get("Score", "")).startswith("600")]
    print("n_score_600", len(around))
    if around:
        print("first_600", around[0])
        print("last_600", around[-1])


if __name__ == "__main__":
    main()
