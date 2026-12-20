"""Fix leaderboard + discussion fetch after recon_d20."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "playground-series-s6e12"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "recon_d20_lb.json"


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


def _to_dict(t: Any) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k in dir(t):
        if k.startswith("_"):
            continue
        try:
            v = getattr(t, k)
        except Exception:
            continue
        if callable(v):
            continue
        d[k] = str(v) if not isinstance(v, (int, float, bool, type(None), str)) else v
    return d


def main() -> None:
    api = KaggleApi()
    api.authenticate()

    lb_dir = ROOT / "models" / "lb"
    lb_dir.mkdir(parents=True, exist_ok=True)
    api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
    zip_path = lb_dir / f"{COMP}.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)
    print("LB columns:", list(df.columns))
    print(df.head(2).to_string())

    score_col = "Score" if "Score" in df.columns else [c for c in df.columns if "score" in c.lower()][0]
    team_col = "TeamName" if "TeamName" in df.columns else [c for c in df.columns if "team" in c.lower()][0]
    rank_col = "Rank" if "Rank" in df.columns else None
    date_col = None
    for c in df.columns:
        if "date" in c.lower() or "submit" in c.lower():
            date_col = c
            break

    df["Score_f"] = pd.to_numeric(df[score_col], errors="coerce")
    if rank_col:
        df = df.sort_values(["Score_f", rank_col], ascending=[False, True]).reset_index(drop=True)
    else:
        df = df.sort_values(["Score_f"], ascending=[False]).reset_index(drop=True)
        df["Rank"] = df.index + 1
        rank_col = "Rank"

    me = df[df[team_col].astype(str).str.contains("Akhil|Vydyula", case=False, na=False)]
    top30 = []
    for _, r in df.head(30).iterrows():
        top30.append(
            {
                "Rank": int(r[rank_col]),
                "TeamName": str(r[team_col]),
                "Score": float(r["Score_f"]),
                "Date": str(r[date_col]) if date_col else "",
            }
        )
    me_rows = []
    for _, r in me.iterrows():
        me_rows.append(
            {
                "Rank": int(r[rank_col]),
                "TeamName": str(r[team_col]),
                "Score": float(r["Score_f"]),
                "Date": str(r[date_col]) if date_col else "",
            }
        )

    score_1 = float(df.iloc[0]["Score_f"])
    our_score = float(me.iloc[0]["Score_f"]) if len(me) else None
    summary = {
        "total_teams": int(len(df)),
        "columns": list(df.columns),
        "top30": top30,
        "me": me_rows,
        "score_1": score_1,
        "our_score": our_score,
        "gap_to_1": (score_1 - our_score) if our_score is not None else None,
        "count_gt_0.83925": int((df["Score_f"] > 0.83925 + 1e-9).sum()),
        "count_eq_0.83925": int(((df["Score_f"] - 0.83925).abs() <= 1e-9).sum()),
        "count_ge_0.84000": int((df["Score_f"] >= 0.84000 - 1e-9).sum()),
        "count_ge_0.84100": int((df["Score_f"] >= 0.84100 - 1e-9).sum()),
        "count_gt_our": int((df["Score_f"] > (our_score or 0) + 1e-9).sum()) if our_score is not None else None,
    }

    print("\n--- LEADERBOARD ---")
    print(f"teams={summary['total_teams']} #1={score_1} me={me_rows} gap={summary['gap_to_1']}")
    print(
        f">0.83925={summary['count_gt_0.83925']} =0.83925={summary['count_eq_0.83925']} "
        f">=0.84={summary['count_ge_0.84000']} >=0.841={summary['count_ge_0.84100']}"
    )
    for r in top30:
        print(f"  #{r['Rank']:2d} | {r['Score']:.5f} | {r['TeamName']} | {r['Date'][:19]}")

    # Discussions with correct API signature
    topics_wanted = [769820, 769367, 769787, 769344, 770388, 764069, 769179, 767071]
    msgs = {}
    for tid in topics_wanted:
        try:
            mres = api.competition_list_topic_messages(COMP, tid)
            items = _unwrap(mres, "messages", "comments", "items")
            md = [_to_dict(m) for m in items]
            msgs[str(tid)] = {"n": len(md), "messages": md}
            print(f"\n=== TOPIC {tid} n={len(md)} ===")
            for m in md[:12]:
                author = m.get("author_name") or m.get("authorName") or m.get("userName") or m.get("author") or ""
                body = m.get("content") or m.get("message") or m.get("raw_markdown") or m.get("body") or ""
                print(f"  [{author}] {str(body)[:400].replace(chr(10), ' ')}")
        except Exception as e:
            msgs[str(tid)] = {"error": repr(e)}
            print(f"TOPIC {tid} ERR {e!r}")

    # Also try listing topics with default to catch anything newer
    try:
        res = api.competition_list_topics(COMP)
        items = _unwrap(res, "topics", "items")
        print(f"\nDefault topics: {len(items)}")
        for it in items[:25]:
            d = _to_dict(it)
            print(
                f"  id={d.get('id')} c={d.get('comment_count') or d.get('commentCount')} "
                f"v={d.get('votes') or d.get('voteCount')} {d.get('title')}"
            )
    except Exception as e:
        print("list topics default failed", repr(e))

    # Public kernels of 0.84 teams if any
    for user in ["proofbytrustmebro", "imdonut", "uradkr", "chenghangliu", "anesmeftah"]:
        try:
            ks = api.kernels_list(user=user, page_size=10)
            items = _unwrap(ks, "kernels", "items")
            print(f"\nKernels for {user}: {len(items)}")
            for k in items:
                print(" ", getattr(k, "ref", None), getattr(k, "title", None), getattr(k, "last_run_time", None))
        except Exception as e:
            print(f"kernels {user} err {e!r}")

    payload = {"leaderboard": summary, "topic_messages": msgs}
    OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
