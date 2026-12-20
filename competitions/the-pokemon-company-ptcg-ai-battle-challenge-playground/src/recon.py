"""Live recon for the Pokémon TCG AI Battle Challenge Playground."""
from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "the-pokemon-company-ptcg-ai-battle-challenge-playground"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp_lb" / "recon.json"
USER = "akhilchintu987"


def obj_dict(obj):
    d = {}
    for a in dir(obj):
        if a.startswith("_"):
            continue
        try:
            v = getattr(obj, a)
        except Exception:
            continue
        if callable(v):
            continue
        d[a] = str(v)
    return d


def unwrap(resp, *names):
    if resp is None:
        return []
    for n in names:
        if hasattr(resp, n):
            val = getattr(resp, n)
            if val is not None:
                return val
    return resp


def main():
    api = KaggleApi()
    api.authenticate()
    report = {"utc": datetime.now(timezone.utc).isoformat(), "comp": COMP}

    print("=== SEARCH COMPETITIONS ===")
    found = []
    for search in (COMP, "pokemon ptcg", "ptcg", "pokemon"):
        resp = api.competitions_list(search=search)
        comps = unwrap(resp, "competitions", "items") or []
        comps = list(comps)
        print(f"search={search!r} n={len(comps)}")
        for c in comps:
            d = obj_dict(c)
            ref = d.get("ref", "")
            print(
                f"  ref={ref} title={d.get('title')} deadline={d.get('deadline')} "
                f"metric={d.get('evaluation_metric') or d.get('evaluationMetric')} "
                f"kernels_only={d.get('is_kernels_submissions_only') or d.get('isKernelsSubmissionsOnly')} "
                f"max_daily={d.get('max_daily_submissions') or d.get('maxDailySubmissions')} "
                f"teams={d.get('team_count') or d.get('teamCount')} "
                f"entered={d.get('user_has_entered') or d.get('userHasEntered')} "
                f"category={d.get('category')} reward={d.get('reward')}"
            )
            blob = (str(ref) + " " + str(d.get("title", ""))).lower()
            if COMP in str(ref) or "ptcg" in blob or "pokemon" in blob:
                found.append(d)
    report["found"] = found

    print("\n=== COMPETITION FILES ===")
    files_out = []
    try:
        token = None
        for _ in range(20):
            kwargs = {"page_size": 200}
            if token:
                kwargs["page_token"] = token
            r = api.competition_list_files(COMP, **kwargs)
            fs = unwrap(r, "files") or []
            for f in fs:
                item = {
                    "name": str(getattr(f, "name", f)),
                    "bytes": int(getattr(f, "total_bytes", 0) or getattr(f, "totalBytes", 0) or 0),
                    "desc": str(getattr(f, "description", "") or ""),
                }
                files_out.append(item)
                print(f"  {item['name']} ({item['bytes']} bytes) {item['desc']}")
            token = getattr(r, "next_page_token", None) or getattr(r, "nextPageToken", None)
            if not token or not fs:
                break
        print(f"total files: {len(files_out)}")
    except Exception as e:
        print("FILES_ERR", type(e).__name__, e)
        report["files_err"] = f"{type(e).__name__}: {e}"
    report["files"] = files_out

    print("\n=== MY SUBMISSIONS ===")
    subs_out = []
    today = datetime.now(timezone.utc).date()
    today_cnt = 0
    try:
        ss = api.competition_submissions(COMP)
        ss = unwrap(ss, "submissions") or []
        print(f"count={len(ss)}")
        for s in ss:
            d = obj_dict(s)
            subs_out.append(d)
            date_s = str(getattr(s, "date", ""))
            if date_s.startswith(str(today)):
                today_cnt += 1
            print(
                f"  ref={getattr(s, 'ref', None)} date={getattr(s, 'date', None)} "
                f"status={getattr(s, 'status', None)} pub={getattr(s, 'public_score', None)} "
                f"priv={getattr(s, 'private_score', None)} file={getattr(s, 'file_name', None)} "
                f"desc={getattr(s, 'description', None)} err={getattr(s, 'error_description', None)}"
            )
        print(f"submissions today UTC {today}: {today_cnt}")
    except Exception as e:
        print("SUBS_ERR", type(e).__name__, e)
        report["subs_err"] = f"{type(e).__name__}: {e}"
    report["submissions"] = subs_out
    report["submissions_today_utc"] = today_cnt

    print("\n=== LEADERBOARD TOP ===")
    lb_out = []
    try:
        rows = api.competition_leaderboard_view(COMP)
        rows = unwrap(rows, "submissions") or []
        print(f"returned {len(rows)} rows")
        for i, r in enumerate(rows[:30], 1):
            item = {
                "rank": i,
                "team": str(getattr(r, "team_name", None) or getattr(r, "teamName", "?")),
                "score": str(getattr(r, "score", "?")),
                "date": str(getattr(r, "submission_date", None) or getattr(r, "submissionDate", "?")),
            }
            lb_out.append(item)
            print(f"  #{i} {item['team']} {item['score']} {item['date']}")
    except Exception as e:
        print("LB_ERR", type(e).__name__, e)
        report["lb_err"] = f"{type(e).__name__}: {e}"
    report["leaderboard_top"] = lb_out

    print("\n=== LEADERBOARD DOWNLOAD / OUR RANK ===")
    lb_dir = ROOT / "tmp_lb"
    lb_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=False)
        for p in sorted(lb_dir.glob("*")):
            print("  lb file:", p.name, p.stat().st_size)
            if p.suffix == ".zip":
                with zipfile.ZipFile(p, "r") as zf:
                    print("  zip members:", zf.namelist())
    except Exception as e:
        print("LB_DL_ERR", type(e).__name__, e)
        report["lb_dl_err"] = f"{type(e).__name__}: {e}"

    print("\n=== TOP PUBLIC KERNELS BY SCORE ===")
    kernels_score = []
    try:
        ks = api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=20)
        for k in ks:
            item = {
                "ref": str(getattr(k, "ref", k)),
                "title": str(getattr(k, "title", "?")),
                "score": str(getattr(k, "best_public_score", None) or getattr(k, "bestPublicScore", "?")),
                "votes": str(getattr(k, "total_votes", None) or getattr(k, "totalVotes", "?")),
                "last_run": str(getattr(k, "last_run_time", None) or getattr(k, "lastRunTime", "?")),
            }
            kernels_score.append(item)
            print(f"  {item}")
    except Exception as e:
        print("K_SCORE_ERR", type(e).__name__, e)
        report["k_score_err"] = f"{type(e).__name__}: {e}"
    report["kernels_score"] = kernels_score

    print("\n=== TOP PUBLIC KERNELS BY VOTES ===")
    kernels_votes = []
    try:
        ks = api.kernels_list(competition=COMP, sort_by="voteCount", page_size=20)
        for k in ks:
            item = {
                "ref": str(getattr(k, "ref", k)),
                "title": str(getattr(k, "title", "?")),
                "score": str(getattr(k, "best_public_score", None) or getattr(k, "bestPublicScore", "?")),
                "votes": str(getattr(k, "total_votes", None) or getattr(k, "totalVotes", "?")),
                "last_run": str(getattr(k, "last_run_time", None) or getattr(k, "lastRunTime", "?")),
            }
            kernels_votes.append(item)
            print(f"  {item}")
    except Exception as e:
        print("K_VOTE_ERR", type(e).__name__, e)
        report["k_vote_err"] = f"{type(e).__name__}: {e}"
    report["kernels_votes"] = kernels_votes

    print("\n=== MY KERNELS ===")
    try:
        ks = api.kernels_list(user=USER, competition=COMP, page_size=20)
        mine = []
        for k in ks:
            item = obj_dict(k)
            mine.append(item)
            print(
                f"  ref={getattr(k, 'ref', k)} title={getattr(k, 'title', '?')} "
                f"ver={getattr(k, 'current_version_number', None)}"
            )
        report["my_kernels"] = mine
    except Exception as e:
        print("MY_K_ERR", type(e).__name__, e)
        report["my_k_err"] = f"{type(e).__name__}: {e}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWROTE", OUT)


if __name__ == "__main__":
    main()
