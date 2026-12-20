"""Poll D20 S6E12 notebooks until the short jobs finish."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from kaggle.api.kaggle_api_extended import KaggleApi

REFS = [
    "akhilchintu987/s6e12-public-083936-verified-replay",
    "akhilchintu987/s6e12-honest-oof-audit-d20",
    "akhilchintu987/s6e12-google-ydf-oblique-5f",
]


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    done = set()
    for i in range(40):
        print(datetime.now(timezone.utc).isoformat(), "poll", i, flush=True)
        for ref in REFS:
            st = api.kernels_status(ref)
            status = str(getattr(st, "status", st))
            fail = str(getattr(st, "failure_message", "") or getattr(st, "failureMessage", "") or "")
            print(" ", ref, status, fail, flush=True)
            if any(x in status.upper() for x in ("COMPLETE", "ERROR", "CANCEL")):
                done.add(ref)
        short = {
            "akhilchintu987/s6e12-public-083936-verified-replay",
            "akhilchintu987/s6e12-honest-oof-audit-d20",
        }
        if short <= done:
            return
        time.sleep(20)
    raise SystemExit("short notebooks still running")


if __name__ == "__main__":
    main()
