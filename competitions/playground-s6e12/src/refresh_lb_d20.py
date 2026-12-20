"""Refresh live leaderboard, our submissions, and running kernels."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = "playground-series-s6e12"


def _unwrap(obj: Any, *attrs: str) -> list[Any]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    for a in attrs:
        v = getattr(obj, a, None)
        if v is not None:
            return list(v)
    return list(obj) if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, dict)) else []


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    now = datetime.now(timezone.utc).isoformat()
    lb_dir = ROOT / "models" / "lb"
    lb_dir.mkdir(parents=True, exist_ok=True)
    api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
    with zipfile.ZipFile(lb_dir / f"{COMP}.zip") as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)
    df["Score_f"] = pd.to_numeric(df["Score"], errors="coerce")
    df = df.sort_values(["Score_f", "Rank"], ascending=[False, True]).reset_index(drop=True)
    me = df[df["TeamName"].astype(str).str.contains("Akhil|Vydyula", case=False, na=False)].iloc[0]
    print("utc", now)
    print("teams", len(df))
    print("rank1", df.iloc[0]["TeamName"], float(df.iloc[0]["Score_f"]), df.iloc[0]["LastSubmissionDate"], int(df.iloc[0]["SubmissionCount"]))
    print("me", int(me["Rank"]), me["TeamName"], float(me["Score_f"]), me["LastSubmissionDate"], int(me["SubmissionCount"]))
    print("gap", float(df.iloc[0]["Score_f"]) - float(me["Score_f"]))
    print("gt_us", int((df["Score_f"] > float(me["Score_f"]) + 1e-9).sum()), "eq_us", int(((df["Score_f"] - float(me["Score_f"])).abs() <= 1e-9).sum()))
    print("ge_084", int((df["Score_f"] >= 0.84 - 1e-9).sum()))
    for _, r in df.head(15).iterrows():
        print(f"#{int(r['Rank']):2d} {float(r['Score_f']):.5f} {r['TeamName']} subs={int(r['SubmissionCount'])} {r['LastSubmissionDate']}")

    subs = _unwrap(api.competition_submissions(COMP), "submissions", "items")
    print("--- submissions ---")
    today = []
    for s in subs[:8]:
        date = str(getattr(s, "date", ""))
        score = str(getattr(s, "public_score", None) or getattr(s, "publicScore", ""))
        fname = str(getattr(s, "file_name", None) or getattr(s, "fileName", ""))
        ref = str(getattr(s, "ref", ""))
        print(ref, date[:19], score, fname)
        if date.startswith("2026-12-20"):
            today.append(ref)
    print("today_utc_count", len(today))

    for ref in [
        "akhilchintu987/s6e12-gemma3-270m-lora-5f",
        "akhilchintu987/s6e12-google-ydf-oblique-5f",
    ]:
        try:
            st = api.kernels_status(ref)
            print(ref, getattr(st, "status", st), getattr(st, "failure_message", "") or getattr(st, "failureMessage", ""))
        except Exception as e:
            print(ref, "ERR", repr(e))

    payload = {
        "timestamp_utc": now,
        "teams": int(len(df)),
        "rank1_team": str(df.iloc[0]["TeamName"]),
        "rank1_score": float(df.iloc[0]["Score_f"]),
        "our_rank": int(me["Rank"]),
        "our_score": float(me["Score_f"]),
        "our_subs": int(me["SubmissionCount"]),
        "today_utc_count": len(today),
    }
    (ROOT / "models" / "recon_d20_lb_refresh.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
