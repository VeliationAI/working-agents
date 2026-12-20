"""Live Kaggle recon for playground-series-s6e12 (2026-12-20 UTC)."""

from __future__ import annotations

import datetime as dt
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "playground-series-s6e12"
ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "models" / "recon_d20_raw.json"
OUR_KERNELS = [
    "akhilchintu987/s6e12-gemma3-270m-lora-5f",
    "akhilchintu987/s6e12-google-ydf-oblique-5f",
    "akhilchintu987/s6e12-part4-gentf-bag-083925",
    "akhilchintu987/s6e12-gentf-fieldllr",
    "akhilchintu987/s6e12-oof-bank-audit",
    "akhilchintu987/s6e12-eda-forensic-hunt",
    "akhilchintu987/s6e12-all-approaches-playbook",
]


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


def _to_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    return str(v)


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


def kernel_to_dict(k: Any) -> dict[str, Any]:
    ref = _to_str(getattr(k, "ref", ""))
    slug = ref.split("/")[-1] if "/" in ref else ref
    return {
        "ref": ref,
        "slug": slug,
        "title": _to_str(getattr(k, "title", "")),
        "author": _to_str(getattr(k, "author", "")),
        "lastRunTime": _to_str(getattr(k, "last_run_time", None) or getattr(k, "lastRunTime", "")),
        "totalVotes": int(getattr(k, "total_votes", None) or getattr(k, "totalVotes", 0) or 0),
        "bestPublicScore": _to_str(
            getattr(k, "best_public_score", None)
            or getattr(k, "bestPublicScore", None)
            or getattr(k, "score", "")
        ),
        "language": _to_str(getattr(k, "language", "")),
        "kernelType": _to_str(getattr(k, "kernel_type", None) or getattr(k, "kernelType", "")),
    }


def dataset_to_dict(d: Any) -> dict[str, Any]:
    return {
        "ref": _to_str(getattr(d, "ref", "")),
        "title": _to_str(getattr(d, "title", "")),
        "creatorName": _to_str(getattr(d, "creator_name", None) or getattr(d, "creatorName", "")),
        "lastUpdated": _to_str(getattr(d, "last_updated", None) or getattr(d, "lastUpdated", "")),
        "voteCount": int(getattr(d, "vote_count", None) or getattr(d, "voteCount", 0) or 0),
        "downloadCount": int(getattr(d, "download_count", None) or getattr(d, "downloadCount", 0) or 0),
        "totalBytes": int(getattr(d, "total_bytes", None) or getattr(d, "totalBytes", 0) or 0),
    }


def sub_to_dict(s: Any) -> dict[str, Any]:
    return {
        "ref": _to_str(getattr(s, "ref", "")),
        "fileName": _to_str(getattr(s, "file_name", None) or getattr(s, "fileName", "")),
        "date": _to_str(getattr(s, "date", "")),
        "description": _to_str(getattr(s, "description", "")),
        "status": _to_str(getattr(s, "status", "")),
        "publicScore": _to_str(getattr(s, "public_score", None) or getattr(s, "publicScore", "")),
        "privateScore": _to_str(getattr(s, "private_score", None) or getattr(s, "privateScore", "")),
    }


def fetch_kernels(api: KaggleApi, sort_by: str, page_size: int, page: int = 1) -> list[dict[str, Any]]:
    res = api.kernels_list(competition=COMP, sort_by=sort_by, page_size=page_size, page=page)
    return [kernel_to_dict(k) for k in _unwrap(res, "kernels", "items")]


def fetch_datasets(api: KaggleApi, search: str, page_size: int = 20) -> list[dict[str, Any]]:
    res = api.dataset_list(search=search, sort_by="updated", page=1)
    items = _unwrap(res, "datasets", "items")[:page_size]
    return [dataset_to_dict(d) for d in items]


def fetch_leaderboard(api: KaggleApi) -> dict[str, Any]:
    import pandas as pd

    lb_dir = ROOT / "models" / "lb"
    lb_dir.mkdir(parents=True, exist_ok=True)
    api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
    zip_path = lb_dir / f"{COMP}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f)
    else:
        view = api.competition_leaderboard_view(COMP)
        items = _unwrap(view, "submissions", "items")
        rows = []
        for i, it in enumerate(items, 1):
            rows.append(
                {
                    "Rank": getattr(it, "rank", i),
                    "TeamName": _to_str(getattr(it, "team_name", None) or getattr(it, "teamName", "")),
                    "Score": float(getattr(it, "score", 0.0) or 0.0),
                    "SubmissionDate": _to_str(getattr(it, "submission_date", None) or getattr(it, "submissionDate", "")),
                }
            )
        df = pd.DataFrame(rows)

    df["Score_f"] = pd.to_numeric(df["Score"], errors="coerce")
    df = df.sort_values(["Score_f", "Rank"], ascending=[False, True]).reset_index(drop=True)
    total_teams = len(df)
    top30 = df.head(30)[["Rank", "TeamName", "Score", "SubmissionDate"]].to_dict(orient="records")
    me = df[df["TeamName"].astype(str).str.contains("Akhil|Vydyula", case=False, na=False)]
    me_rows = me[["Rank", "TeamName", "Score", "SubmissionDate"]].to_dict(orient="records")
    score_1 = float(df.iloc[0]["Score_f"]) if len(df) else None
    our_score = float(me.iloc[0]["Score_f"]) if len(me) else None
    return {
        "total_teams": total_teams,
        "top30": top30,
        "me": me_rows,
        "rank_1": top30[0] if top30 else None,
        "rank_10": top30[9] if len(top30) >= 10 else None,
        "score_1": score_1,
        "our_score": our_score,
        "gap_to_1": (score_1 - our_score) if (score_1 is not None and our_score is not None) else None,
        "count_gt_0.83925": int((df["Score_f"] > 0.83925 + 1e-9).sum()),
        "count_eq_0.83925": int(((df["Score_f"] - 0.83925).abs() <= 1e-9).sum()),
        "count_ge_0.84000": int((df["Score_f"] >= 0.84000 - 1e-9).sum()),
        "count_ge_0.84100": int((df["Score_f"] >= 0.84100 - 1e-9).sum()),
        "count_gt_0.83907": int((df["Score_f"] > 0.83907 + 1e-9).sum()),
    }


def fetch_discussions(api: KaggleApi) -> dict[str, Any]:
    all_topics: dict[str, dict[str, Any]] = {}
    for sort_by in ["hotness", "votes", "recentComments", "published", "hot", "recent", "voteCount"]:
        try:
            res = api.competition_list_topics(COMP, sort_by=sort_by, page_size=30)
            items = _unwrap(res, "topics", "items")
            for it in items:
                d = _to_dict(it)
                tid = d.get("id") or d.get("topic_id") or d.get("topicId") or d.get("ref") or d.get("title")
                all_topics[str(tid)] = d
        except Exception:
            continue
    if not all_topics:
        try:
            res = api.competition_list_topics(COMP)
            for it in _unwrap(res, "topics", "items"):
                d = _to_dict(it)
                tid = d.get("id") or d.get("topic_id") or d.get("title")
                all_topics[str(tid)] = d
        except Exception as e:
            return {"error": repr(e), "topics": []}

    def _votes(t: dict[str, Any]) -> int:
        for k in ("votes", "vote_count", "voteCount", "totalVotes", "total_votes"):
            if t.get(k) is not None:
                try:
                    return int(t[k])
                except Exception:
                    pass
        return 0

    def _comments(t: dict[str, Any]) -> int:
        for k in ("comment_count", "commentCount", "total_comments", "totalComments"):
            if t.get(k) is not None:
                try:
                    return int(t[k])
                except Exception:
                    pass
        return 0

    topics_list = list(all_topics.values())
    topics_list.sort(key=_votes, reverse=True)
    kw = re.compile(
        r"0\.84|0\.839[2-9]|urad|leak|generat|synth|top|break|stuck|round|curvat|digit|0\.9|magic|secret|1st|place|winner|leader|proof|gentf|llm|gemma|0\.842",
        re.I,
    )
    picked = [t for t in topics_list if kw.search(str(t.get("title", "")))]
    msgs_out: dict[str, Any] = {}
    for t in picked[:16]:
        tid = t.get("id") or t.get("topic_id") or t.get("topicId")
        title = t.get("title", "")
        if not tid:
            continue
        try:
            mres = api.competition_list_topic_messages(int(tid))
            mitems = _unwrap(mres, "messages", "comments", "items")
            md = [_to_dict(m) for m in mitems]
            msgs_out[str(tid)] = {"title": title, "n": len(md), "messages": md[:20]}
        except Exception as e:
            msgs_out[str(tid)] = {"title": title, "error": repr(e)}
    return {
        "n_topics": len(topics_list),
        "topics": [
            {
                "id": t.get("id") or t.get("topic_id"),
                "title": t.get("title") or t.get("name"),
                "votes": _votes(t),
                "comments": _comments(t),
                "author": t.get("author") or t.get("creator_name") or t.get("userName") or t.get("author_user_name"),
                "lastComment": t.get("last_comment_date") or t.get("lastCommentDate") or t.get("updated"),
            }
            for t in topics_list[:40]
        ],
        "keyword_messages": msgs_out,
    }


def kernel_status(api: KaggleApi, ref: str) -> dict[str, Any]:
    out: dict[str, Any] = {"ref": ref}
    try:
        st = api.kernels_status(ref)
        out["status"] = _to_str(getattr(st, "status", None) or st)
        out["failureMessage"] = _to_str(getattr(st, "failure_message", None) or getattr(st, "failureMessage", ""))
    except Exception as e:
        out["status_error"] = repr(e)
    return out


def main() -> None:
    now_utc = dt.datetime.now(dt.timezone.utc)
    print(f"=== Kaggle Recon @ {now_utc.isoformat()} ===")

    api = KaggleApi()
    api.authenticate()

    k_score = fetch_kernels(api, "scoreDescending", 40)
    k_score_p2 = fetch_kernels(api, "scoreDescending", 30, page=2)
    k_run = fetch_kernels(api, "dateRun", 35)
    k_created = fetch_kernels(api, "dateCreated", 30)
    k_votes = fetch_kernels(api, "voteCount", 25)

    ds_s6e12 = fetch_datasets(api, "s6e12", 30)
    ds_comp = fetch_datasets(api, "playground-series-s6e12", 20)
    ds_attr = fetch_datasets(api, "employee_attrition_hr_2026", 15)
    ds_attr2 = fetch_datasets(api, "s6e12 oof", 25)
    ds_084 = fetch_datasets(api, "s6e12 0.84", 15)

    subs_raw = api.competition_submissions(COMP)
    subs = [sub_to_dict(s) for s in _unwrap(subs_raw, "submissions", "items")]

    try:
        lb = fetch_leaderboard(api)
    except Exception as e:
        print(f"Leaderboard download failed: {e!r}")
        lb = {"error": repr(e)}

    try:
        discussions = fetch_discussions(api)
    except Exception as e:
        discussions = {"error": repr(e)}

    our_kernels = [kernel_status(api, ref) for ref in OUR_KERNELS]

    payload = {
        "timestamp_utc": now_utc.isoformat(),
        "kernels_scoreDescending": k_score,
        "kernels_scoreDescending_p2": k_score_p2,
        "kernels_dateRun": k_run,
        "kernels_dateCreated": k_created,
        "kernels_voteCount": k_votes,
        "datasets_s6e12": ds_s6e12,
        "datasets_comp": ds_comp,
        "datasets_attrition_2026": ds_attr,
        "datasets_s6e12_oof": ds_attr2,
        "datasets_084": ds_084,
        "submissions": subs,
        "leaderboard": lb,
        "discussions": discussions,
        "our_kernels": our_kernels,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n--- TOP KERNELS (scoreDescending) ---")
    for i, k in enumerate(k_score, 1):
        print(f"{i:2d}. {k['bestPublicScore']:>10s} | v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']} | {k['title'][:70]}")

    print("\n--- RECENT KERNELS (dateRun) ---")
    for i, k in enumerate(k_run[:30], 1):
        print(f"{i:2d}. {k['bestPublicScore']:>10s} | v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']} | {k['title'][:60]}")

    print("\n--- NEWEST KERNELS (dateCreated) ---")
    for i, k in enumerate(k_created[:20], 1):
        print(f"{i:2d}. {k['bestPublicScore']:>10s} | v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']} | {k['title'][:60]}")

    print("\n--- DATASETS (s6e12, deduplicated by ref, sorted by lastUpdated desc) ---")
    ds_map = {}
    for lst in (ds_s6e12, ds_comp, ds_attr, ds_attr2, ds_084):
        for d in lst:
            ds_map[d["ref"]] = d
    for d in sorted(ds_map.values(), key=lambda x: x["lastUpdated"], reverse=True)[:40]:
        mb = d["totalBytes"] / (1024 * 1024)
        print(f"{d['lastUpdated'][:16]} | {mb:7.1f} MB | v={d['voteCount']:3d} | dl={d['downloadCount']:4d} | {d['ref']} | {d['title'][:55]}")

    print("\n--- RECENT SUBMISSIONS ---")
    for s in subs[:15]:
        print(f"{s['ref']} | {s['date'][:19]} | {s['publicScore']:>9s} | {s['status']:<10s} | {s['fileName']} | {s['description'][:60]}")

    print("\n--- OUR KERNELS ---")
    for k in our_kernels:
        print(k)

    print("\n--- DISCUSSIONS ---")
    if "error" not in discussions:
        print(f"topics: {discussions.get('n_topics')}")
        for i, t in enumerate(discussions.get("topics", [])[:25], 1):
            print(f"{i:2d}. id={t['id']} | v={t['votes']:3d} | c={t['comments']:3d} | {str(t['author'])[:20]:<20s} | {t['title']}")
        print("keyword message counts:")
        for tid, info in discussions.get("keyword_messages", {}).items():
            print(f"  {tid}: {info.get('title')} n={info.get('n')} err={info.get('error')}")
    else:
        print(discussions["error"])

    print("\n--- LEADERBOARD SUMMARY ---")
    if "error" not in lb:
        print(f"Total teams: {lb['total_teams']}")
        print(f"#1: {lb['rank_1']}")
        print(f"Me: {lb['me']}")
        print(f"gap_to_1: {lb['gap_to_1']}")
        print(
            f">0.83925: {lb['count_gt_0.83925']}, =0.83925: {lb['count_eq_0.83925']}, "
            f">=0.84000: {lb['count_ge_0.84000']}, >=0.84100: {lb['count_ge_0.84100']}"
        )
        for r in lb["top30"]:
            print(f"  #{int(r['Rank']):2d} | {r['Score']} | {r['TeamName']} | {str(r['SubmissionDate'])[:16]}")
    else:
        print(lb["error"])


if __name__ == "__main__":
    main()
