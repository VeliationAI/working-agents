"""Poll latest S6E12 submission until a public score appears."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "playground-series-s6e12"


def _unwrap(obj, *attrs):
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
    for i in range(40):
        subs = _unwrap(api.competition_submissions(COMP), "submissions", "items")
        s = subs[0]
        ref = str(getattr(s, "ref", ""))
        date = str(getattr(s, "date", ""))
        status = str(getattr(s, "status", ""))
        score = str(getattr(s, "public_score", None) or getattr(s, "publicScore", "") or "")
        fname = str(getattr(s, "file_name", None) or getattr(s, "fileName", ""))
        print(datetime.now(timezone.utc).isoformat(), i, ref, date[:19], status, score, fname, flush=True)
        if score and score not in {"None", "none"} and "COMPLETE" in status.upper():
            return
        if "ERROR" in status.upper() or "FAIL" in status.upper():
            return
        time.sleep(15)
    raise SystemExit("submission still pending")


if __name__ == "__main__":
    main()
