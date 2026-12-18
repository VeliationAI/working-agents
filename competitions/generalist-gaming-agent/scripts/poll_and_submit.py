"""Check status of akhilchintu987/gga-private-top1-actor-coach and optionally submit when COMPLETE."""
from __future__ import annotations

import argparse
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "generalist-gaming-agent"
KERNEL = "akhilchintu987/gga-private-top1-actor-coach"


def get_status(api: KaggleApi) -> tuple[str, str]:
    st = api.kernels_status(KERNEL)
    return str(getattr(st, "status", st)), str(getattr(st, "failure_message", "") or getattr(st, "failureMessage", "") or "")


def submit_latest(api: KaggleApi, message: str, version: int | None = None) -> None:
    kwargs = dict(
        file_name="submission.parquet",
        message=message,
        competition=COMP,
        kernel=KERNEL,
    )
    if version is not None:
        kwargs["kernel_version"] = version
    resp = api.competition_submit_code(**kwargs)
    print("submit_resp:", resp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-s", type=int, default=0, help="Max seconds to poll (0 = single check)")
    ap.add_argument("--poll-s", type=int, default=20, help="Poll interval seconds")
    ap.add_argument("--submit", action="store_true", help="Submit submission.parquet when COMPLETE")
    ap.add_argument("--version", type=int, default=None, help="Explicit kernel version number")
    ap.add_argument("--message", default="GGA v3: protocol/parser/memory/schedule fixes (50/50 cmd, 100% fuzz, 100% LEARNED)")
    args = ap.parse_args()

    api = KaggleApi()
    api.authenticate()

    t0 = time.time()
    while True:
        status, err = get_status(api)
        elapsed = time.time() - t0
        print(f"[{elapsed:5.0f}s] status={status} err={err!r}", flush=True)
        if "COMPLETE" in status.upper():
            if args.submit:
                submit_latest(api, args.message, args.version)
            return
        if "ERROR" in status.upper() or "CANCEL" in status.upper():
            sys.exit(1)
        if elapsed >= args.wait_s:
            return
        time.sleep(min(args.poll_s, max(1, int(args.wait_s - elapsed))))


if __name__ == "__main__":
    main()
