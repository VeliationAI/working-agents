"""Submit a zip to rogii-2-wellbore-curve-tracing via KaggleApi, poll until scored, and report LB/rank."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "rogii-2-wellbore-curve-tracing"


def _get_subs(api: KaggleApi) -> list:
    res = api.competition_submissions(COMP)
    return list(res.submissions) if hasattr(res, "submissions") else list(res)


def _attr(obj, *names, default=None):
    for n in names:
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--message", type=str, required=True)
    ap.add_argument("--poll-timeout", type=int, default=900)
    args = ap.parse_args()

    if not args.file.exists():
        raise SystemExit(f"Missing file: {args.file}")

    api = KaggleApi()
    api.authenticate()
    before_refs = {_attr(s, "ref") for s in _get_subs(api)}
    print(f"Submitting {args.file.name} ({args.file.stat().st_size/1e6:.2f} MB): {args.message}", flush=True)
    api.competition_submit(file_name=str(args.file), message=args.message, competition=COMP, quiet=False)

    t0 = time.time()
    target_ref = None
    while time.time() - t0 < args.poll_timeout:
        time.sleep(10)
        subs = _get_subs(api)
        cand = None
        for s in subs:
            ref = _attr(s, "ref")
            if ref not in before_refs:
                cand = s
                target_ref = ref
                break
        if cand is None and target_ref is not None:
            for s in subs:
                if _attr(s, "ref") == target_ref:
                    cand = s
                    break
        if cand is None and subs:
            cand = subs[0]
        if cand is None:
            print(f"  [{time.time()-t0:.0f}s] waiting for submission entry...", flush=True)
            continue
        status = str(_attr(cand, "status", default="")).upper()
        pub = _attr(cand, "public_score", "publicScore", default="")
        err = _attr(cand, "error_description", "errorDescription", default="")
        ref = _attr(cand, "ref")
        print(f"  [{time.time()-t0:.0f}s] ref={ref} status={status} public={pub} err={err}", flush=True)
        if "COMPLETE" in status or "ERROR" in status or "FAILED" in status:
            # Also try fetching team count
            try:
                comps = api.competitions_list(search=COMP)
                comps = comps.competitions if hasattr(comps, "competitions") else comps
                tc = None
                for c in comps:
                    if COMP in str(_attr(c, "ref", default="")):
                        tc = _attr(c, "team_count", "teamCount")
                print(f"FINAL | ref={ref} | status={status} | public_score={pub} | team_count={tc} | err={err}", flush=True)
            except Exception:
                pass
            return
    print("TIMEOUT waiting for submission to score.", flush=True)


if __name__ == "__main__":
    main()
