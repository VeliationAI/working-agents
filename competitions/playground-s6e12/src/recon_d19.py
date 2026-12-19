"""Live Kaggle recon for playground-series-s6e12 (2026-12-19 UTC wave)."""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "playground-series-s6e12"
ROOT = Path(__file__).resolve().parents[1]
EXISTING_NB_DIR = ROOT / "data" / "nb_out"
OUT_JSON = ROOT / "models" / "recon_d19_raw.json"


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
        "isPrivate": getattr(k, "is_private", None),
        "currentUrlSlug": _to_str(getattr(k, "current_url_slug", "")),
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
        "usabilityRating": getattr(d, "usability_rating", None) or getattr(d, "usabilityRating", None),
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


def fetch_kernels(api: KaggleApi, sort_by: str, page_size: int) -> list[dict[str, Any]]:
    res = api.kernels_list(
        competition=COMP,
        sort_by=sort_by,
        page_size=page_size,
        page=1,
    )
    items = _unwrap(res, "kernels", "items")
    return [kernel_to_dict(k) for k in items]


def fetch_datasets(api: KaggleApi, search: str, page_size: int = 20) -> list[dict[str, Any]]:
    res = api.dataset_list(search=search, sort_by="updated", page=1)
    items = _unwrap(res, "datasets", "items")[:page_size]
    return [dataset_to_dict(d) for d in items]


def fetch_leaderboard(api: KaggleApi) -> dict[str, Any]:
    import pandas as pd

    lb_dir = ROOT / "models" / "lb"
    lb_dir.mkdir(parents=True, exist_ok=True)
    # Download full leaderboard zip to compute exact rank & counts
    api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
    zip_path = lb_dir / f"{COMP}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            csv_name = csv_names[0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(f)
    else:
        # Fallback to competition_leaderboard_view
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
    top25 = df.head(25)[["Rank", "TeamName", "Score", "SubmissionDate"]].to_dict(orient="records")
    me = df[df["TeamName"].astype(str).str.contains("Akhil|Vydyula", case=False, na=False)]
    me_rows = me[["Rank", "TeamName", "Score", "SubmissionDate"]].to_dict(orient="records")
    gt_83907 = int((df["Score_f"] > 0.83907 + 1e-9).sum())
    eq_83907 = int(((df["Score_f"] - 0.83907).abs() <= 1e-9).sum())
    gt_83910 = int((df["Score_f"] > 0.83910 + 1e-9).sum())
    gt_83920 = int((df["Score_f"] > 0.83920 + 1e-9).sum())
    return {
        "total_teams": total_teams,
        "top25": top25,
        "me": me_rows,
        "count_gt_0.83907": gt_83907,
        "count_eq_0.83907": eq_83907,
        "count_gt_0.83910": gt_83910,
        "count_gt_0.83920": gt_83920,
        "rank_1": top25[0] if top25 else None,
        "rank_10": top25[9] if len(top25) >= 10 else None,
    }


def main() -> None:
    now_utc = dt.datetime.now(dt.timezone.utc)
    print(f"=== Kaggle Recon @ {now_utc.isoformat()} ===")

    api = KaggleApi()
    api.authenticate()

    existing_slugs = sorted(p.name for p in EXISTING_NB_DIR.iterdir() if p.is_dir()) if EXISTING_NB_DIR.exists() else []
    print(f"Existing nb_out slugs ({len(existing_slugs)}): {existing_slugs}")

    # Kernels
    k_score = fetch_kernels(api, "scoreDescending", 35)
    k_run = fetch_kernels(api, "dateRun", 30)
    k_created = fetch_kernels(api, "dateCreated", 25)
    k_votes = fetch_kernels(api, "voteCount", 25)

    # Also try page 2 of scoreDescending just in case
    res_p2 = api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=30, page=2)
    k_score_p2 = [kernel_to_dict(k) for k in _unwrap(res_p2, "kernels", "items")]

    # Datasets
    ds_s6e12 = fetch_datasets(api, "s6e12", 25)
    ds_comp = fetch_datasets(api, "playground-series-s6e12", 20)
    ds_attr = fetch_datasets(api, "employee_attrition_hr_2026", 15)
    ds_attr2 = fetch_datasets(api, "s6e12 oof", 20)

    # Submissions
    subs_raw = api.competition_submissions(COMP)
    subs = [sub_to_dict(s) for s in _unwrap(subs_raw, "submissions", "items")]

    # Leaderboard
    try:
        lb = fetch_leaderboard(api)
    except Exception as e:
        print(f"Leaderboard download failed: {e!r}")
        lb = {"error": repr(e)}

    payload = {
        "timestamp_utc": now_utc.isoformat(),
        "existing_slugs": existing_slugs,
        "kernels_scoreDescending": k_score,
        "kernels_scoreDescending_p2": k_score_p2,
        "kernels_dateRun": k_run,
        "kernels_dateCreated": k_created,
        "kernels_voteCount": k_votes,
        "datasets_s6e12": ds_s6e12,
        "datasets_comp": ds_comp,
        "datasets_attrition_2026": ds_attr,
        "datasets_s6e12_oof": ds_attr2,
        "submissions": subs,
        "leaderboard": lb,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Pretty print summary
    print("\n--- TOP KERNELS (scoreDescending) ---")
    for i, k in enumerate(k_score, 1):
        mark = " [HAVE]" if k["slug"] in existing_slugs else " [NEW]"
        print(f"{i:2d}. {k['bestPublicScore']:>10s} | v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']}{mark} | {k['title'][:70]}")

    print("\n--- RECENT KERNELS (dateRun) ---")
    for i, k in enumerate(k_run[:25], 1):
        mark = " [HAVE]" if k["slug"] in existing_slugs else " [NEW]"
        print(f"{i:2d}. {k['bestPublicScore']:>10s} | v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']}{mark} | {k['title'][:60]}")

    print("\n--- TOP VOTED KERNELS ---")
    for i, k in enumerate(k_votes[:20], 1):
        mark = " [HAVE]" if k["slug"] in existing_slugs else " [NEW]"
        print(f"{i:2d}. {k['bestPublicScore']:>10s} | v={k['totalVotes']:3d} | {k['lastRunTime'][:16]} | {k['ref']}{mark} | {k['title'][:60]}")

    print("\n--- DATASETS (s6e12, deduplicated by ref, sorted by lastUpdated desc) ---")
    ds_map = {}
    for lst in (ds_s6e12, ds_comp, ds_attr, ds_attr2):
        for d in lst:
            ds_map[d["ref"]] = d
    for d in sorted(ds_map.values(), key=lambda x: x["lastUpdated"], reverse=True)[:35]:
        mb = d["totalBytes"] / (1024 * 1024)
        print(f"{d['lastUpdated'][:16]} | {mb:7.1f} MB | v={d['voteCount']:3d} | dl={d['downloadCount']:4d} | {d['ref']} | {d['title'][:55]}")

    print("\n--- RECENT SUBMISSIONS ---")
    for s in subs[:12]:
        print(f"{s['ref']} | {s['date'][:19]} | {s['publicScore']:>9s} | {s['status']:<10s} | {s['fileName']} | {s['description'][:50]}")

    print("\n--- LEADERBOARD SUMMARY ---")
    if "error" not in lb:
        print(f"Total teams: {lb['total_teams']}")
        print(f"Strictly > 0.83907: {lb['count_gt_0.83907']}, Equal 0.83907: {lb['count_eq_0.83907']}, > 0.83910: {lb['count_gt_0.83910']}, > 0.83920: {lb['count_gt_0.83920']}")
        print(f"Me: {lb['me']}")
        for r in lb["top25"]:
            print(f"  #{int(r['Rank']):2d} | {r['Score']} | {r['TeamName']} | {str(r['SubmissionDate'])[:16]}")
    else:
        print(lb["error"])


if __name__ == "__main__":
    main()
