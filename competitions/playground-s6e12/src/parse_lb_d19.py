"""Parse leaderboard zip, inspect existing oof_banks, and check KaggleApi kernel output methods."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
LB_ZIP = ROOT / "models" / "lb" / "playground-series-s6e12.zip"
RAW_JSON = ROOT / "models" / "recon_d19_raw.json"


def parse_lb() -> dict:
    with zipfile.ZipFile(LB_ZIP, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        print("LB CSV inside zip:", csv_name)
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)
    print("LB columns:", list(df.columns))
    print(df.head(3).to_string(index=False))

    score_col = [c for c in df.columns if "score" in c.lower()][0]
    team_col = [c for c in df.columns if "team" in c.lower() and "name" in c.lower()][0]
    date_col = [c for c in df.columns if "date" in c.lower()][0] if any("date" in c.lower() for c in df.columns) else None
    rank_col = [c for c in df.columns if "rank" in c.lower()][0] if any("rank" in c.lower() for c in df.columns) else None

    df["_score"] = pd.to_numeric(df[score_col], errors="coerce")
    if rank_col:
        df["_rank"] = pd.to_numeric(df[rank_col], errors="coerce")
    else:
        df["_rank"] = range(1, len(df) + 1)

    # Sort descending by score, then rank ascending
    sort_cols = ["_score", "_rank"]
    sort_asc = [False, True]
    df = df.sort_values(sort_cols, ascending=sort_asc).reset_index(drop=True)
    df["computed_rank"] = range(1, len(df) + 1)

    total = len(df)
    me = df[df[team_col].astype(str).str.contains("Akhil|Vydyula", case=False, na=False)]
    print(f"\nTotal teams: {total}")
    for thresh in [0.83907, 0.83910, 0.83913, 0.83914, 0.83918, 0.83920, 0.83925, 0.83928]:
        gt = int((df["_score"] > thresh + 1e-9).sum())
        eq = int(((df["_score"] - thresh).abs() <= 1e-9).sum())
        print(f"  > {thresh:.5f}: {gt:4d} | == {thresh:.5f}: {eq:3d}")

    print("\nMe:")
    cols = ["computed_rank", team_col, score_col] + ([date_col] if date_col else [])
    if rank_col and rank_col != "computed_rank":
        cols = [rank_col] + cols
    print(me[cols].to_string(index=False))

    print("\nTop 25:")
    print(df.head(25)[cols].to_string(index=False))

    out = {
        "total_teams": total,
        "csv_name": csv_name,
        "columns": list(df.columns),
        "me": me[cols].to_dict(orient="records"),
        "top25": df.head(25)[cols].to_dict(orient="records"),
        "counts": {
            f"{t:.5f}": {
                "gt": int((df["_score"] > t + 1e-9).sum()),
                "eq": int(((df["_score"] - t).abs() <= 1e-9).sum()),
            }
            for t in [0.83907, 0.83910, 0.83913, 0.83914, 0.83918, 0.83920, 0.83925, 0.83928]
        },
        "rank_1": df.iloc[0][cols].to_dict(),
        "rank_10": df.iloc[9][cols].to_dict(),
        "rank_11": df.iloc[10][cols].to_dict(),
        "rank_20": df.iloc[19][cols].to_dict(),
    }
    return out


def main() -> None:
    lb = parse_lb()
    raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    raw["leaderboard"] = lb
    RAW_JSON.write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")

    print("\n--- Checking dateCreated top 15 ---")
    for i, k in enumerate(raw["kernels_dateCreated"][:15], 1):
        print(f"{i:2d}. v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']} | {k['title'][:65]}")

    print("\n--- Checking KaggleApi kernel methods ---")
    api = KaggleApi()
    api.authenticate()
    print([m for m in dir(api) if "kernel" in m.lower() and not m.startswith("_")])

    # Test listing outputs of top kernel
    ref = "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918"
    if hasattr(api, "kernels_output_list"):
        try:
            r = api.kernels_output_list(*ref.split("/"))
            print("kernels_output_list:", type(r), r)
        except Exception as e:
            print("kernels_output_list err:", e)
    # Also check kernel_status or kernels_pull
    try:
        st = api.kernels_status(ref)
        print("kernels_status:", st)
    except Exception as e:
        print("kernels_status err:", e)

    # Check data/oof_banks
    oof_dir = ROOT / "data" / "oof_banks"
    if oof_dir.exists():
        print("\n--- data/oof_banks ---")
        for p in sorted(oof_dir.iterdir()):
            print(f"  {p.name} ({'dir' if p.is_dir() else p.stat().st_size})")


if __name__ == "__main__":
    main()
