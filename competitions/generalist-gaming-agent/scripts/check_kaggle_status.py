"""Check live Kaggle status for generalist-gaming-agent."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "generalist-gaming-agent"
KERNEL = "akhilchintu987/gga-private-top1-actor-coach"


def safe(label, fn):
    print(f"\n=== {label} ===")
    try:
        res = fn()
        return res
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return None


def main():
    api = KaggleApi()
    api.authenticate()

    def comp_info():
        comps = api.competitions_list(search=COMP)
        for c in comps:
            if getattr(c, "ref", "") == COMP or COMP in str(getattr(c, "ref", "")):
                for attr in (
                    "ref", "title", "deadline", "max_daily_submissions", "maxDailySubmissions",
                    "evaluation_metric", "evaluationMetric", "team_count", "teamCount",
                    "reward", "is_kernels_submissions_only", "isKernelsSubmissionsOnly",
                    "submissions_disabled", "category", "description",
                ):
                    if hasattr(c, attr):
                        print(f"  {attr}: {getattr(c, attr)}")
                return c
        print("  not found in search; returned:", [getattr(c, "ref", c) for c in comps[:5]])

    safe("COMPETITION INFO", comp_info)

    def comp_files():
        resp = api.competition_list_files(COMP)
        files = getattr(resp, "files", resp)
        for f in files:
            print(f"  {getattr(f, 'name', f)} | size={getattr(f, 'total_bytes', getattr(f, 'size', '?'))} | desc={getattr(f, 'description', '')}")

    safe("COMPETITION FILES", comp_files)

    def subs():
        ss = api.competition_submissions(COMP)
        print(f"  count={len(ss)}")
        for s in ss[:15]:
            d = {}
            for a in (
                "ref", "date", "status", "public_score", "publicScore",
                "private_score", "privateScore", "description", "file_name", "fileName",
                "error_description", "errorDescription", "is_selected", "isSelected",
                "url", "kernel_version_number", "source_type",
            ):
                if hasattr(s, a):
                    v = getattr(s, a)
                    if v is not None:
                        d[a] = str(v)
            print(" ", json.dumps(d))

    safe("SUBMISSIONS", subs)

    def lb():
        rows = api.competition_leaderboard_view(COMP)
        print(f"  returned {len(rows)} rows")
        for i, r in enumerate(rows[:10]):
            print(f"  #{i+1}: team={getattr(r, 'team_name', getattr(r, 'teamName', '?'))} score={getattr(r, 'score', '?')} date={getattr(r, 'submission_date', getattr(r, 'submissionDate', '?'))}")

    safe("TOP LEADERBOARD", lb)

    def kstatus():
        st = api.kernels_status(KERNEL)
        for a in dir(st):
            if not a.startswith("_") and not callable(getattr(st, a)):
                print(f"  {a}: {getattr(st, a)}")
        if isinstance(st, dict):
            print(" ", st)

    safe("KERNEL STATUS", kstatus)

    def klist():
        ks = api.kernels_list(user="akhilchintu987", competition=COMP, page_size=20)
        for k in ks:
            print(
                f"  ref={getattr(k, 'ref', k)} title={getattr(k, 'title', '?')} "
                f"ver={getattr(k, 'current_version_number', getattr(k, 'currentVersionNumber', '?'))} "
                f"lastRun={getattr(k, 'last_run_time', getattr(k, 'lastRunTime', '?'))}"
            )

    safe("MY KERNELS", klist)

    def kout():
        out_dir = Path(__file__).resolve().parents[1] / "kaggle" / "kernel_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        # List only via API
        resp = api.kernels_output(KERNEL, path=str(out_dir), force=False, quiet=False)
        print("  output resp:", resp)
        for p in sorted(out_dir.rglob("*")):
            print(f"  file: {p.name} ({p.stat().st_size} bytes)")

    safe("KERNEL OUTPUT", kout)

    def top_kernels():
        ks = api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=10)
        for k in ks:
            print(
                f"  ref={getattr(k, 'ref', k)} votes={getattr(k, 'total_votes', getattr(k, 'totalVotes', '?'))} "
                f"score={getattr(k, 'best_public_score', getattr(k, 'bestPublicScore', '?'))} "
                f"title={getattr(k, 'title', '?')}"
            )

    safe("TOP PUBLIC KERNELS", top_kernels)


if __name__ == "__main__":
    main()
