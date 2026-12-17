"""Submit a CSV to nlp-getting-started via Kaggle API."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
COMP = "nlp-getting-started"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=ROOT / "submissions" / "submission.csv")
    p.add_argument("--message", type=str, default="tfidf+bert ensemble")
    args = p.parse_args()

    api = KaggleApi()
    api.authenticate()
    print(f"submitting {args.file} …", flush=True)
    api.competition_submit(str(args.file), args.message, COMP)
    print("submitted; polling score…", flush=True)

    # Poll recent submissions for public score
    for _ in range(30):
        time.sleep(5)
        try:
            subs = api.competition_submissions(COMP)
        except Exception as e:
            print("poll err", e, flush=True)
            continue
        # new API may return object with .submissions
        items = getattr(subs, "submissions", None) or getattr(subs, "ref", None) or subs
        if not isinstance(items, (list, tuple)):
            try:
                items = list(items)
            except TypeError:
                print("unexpected subs type", type(subs), flush=True)
                break
        if not items:
            continue
        s = items[0]
        status = getattr(s, "status", None) or getattr(s, "submissionStatus", "")
        score = getattr(s, "publicScore", None) or getattr(s, "public_score", None)
        desc = getattr(s, "description", None) or getattr(s, "fileName", "")
        sid = getattr(s, "ref", None) or getattr(s, "submissionId", None)
        print(f"status={status} score={score} desc={desc} ref={sid}", flush=True)
        if status and any(k in str(status).lower() for k in ("complete", "done", "finished")) and score not in (
            None,
            "",
            "None",
        ):
            print(f"PUBLIC_SCORE={score}", flush=True)
            print(f"SUBMISSION_REF={sid}", flush=True)
            return
        if str(status).lower() in {"error", "failed"}:
            print("submission failed", flush=True)
            return
    print("timed out waiting for score (check Kaggle UI)", flush=True)


if __name__ == "__main__":
    main()
