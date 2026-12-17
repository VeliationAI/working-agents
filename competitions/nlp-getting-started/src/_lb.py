"""Print public LB bar + recent submissions for nlp-getting-started."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = "nlp-getting-started"
TMP = ROOT / "tmp_lb"


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    TMP.mkdir(parents=True, exist_ok=True)
    api.competition_leaderboard_download(COMP, str(TMP))
    for z in TMP.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(TMP)
    csvs = sorted(TMP.glob("*publicleaderboard*.csv"))
    df = pd.read_csv(csvs[-1])
    s = pd.to_numeric(df["Score"], errors="coerce")
    print("teams", len(df))
    print("top1", float(s.max()))
    print("top honest-ish (<0.90)", float(s[s < 0.90].max()) if (s < 0.90).any() else None)
    print("n_perfect", int((s >= 0.9999).sum()))
    print(df.head(20).to_string())
    print("--- recent submissions ---")
    try:
        subs = api.competition_submissions(COMP)
        items = getattr(subs, "submissions", None) or subs
        for srow in list(items)[:10]:
            print(
                getattr(srow, "date", ""),
                getattr(srow, "publicScore", None) or getattr(srow, "public_score", None),
                getattr(srow, "description", ""),
                getattr(srow, "status", ""),
            )
    except Exception as e:
        print("subs err", e)


if __name__ == "__main__":
    main()
