"""Submit the verified 1175 public agent archive if a daily slot remains."""
from __future__ import annotations

import hashlib
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "the-pokemon-company-ptcg-ai-battle-challenge-playground"
ROOT = Path(__file__).resolve().parents[1]
SRC = (
    ROOT
    / "refs"
    / "outputs"
    / "matterhorn3838__pokemon-challenge-updated-dsubmission-1175-2-lb"
    / "submission.tar.gz"
)
DEST = ROOT / "submissions" / "submission.tar.gz"
EXPECTED_SHA = "65205e1085a0dbcc4b3ee92fc7ba6fc63379c13330ad51a5fb0ff3002f89543d"
MAX_DAILY = 5
MESSAGE = "Hydrapple PIMC 93s public 1175 lineage; local self-play OK"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unwrap(resp, *names):
    for n in names:
        if hasattr(resp, n):
            val = getattr(resp, n)
            if val is not None:
                return val
    return resp


def submissions(api: KaggleApi):
    ss = api.competition_submissions(COMP)
    return list(unwrap(ss, "submissions") or [])


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")
    digest = sha256(SRC)
    print("archive", SRC, "size", SRC.stat().st_size, "sha256", digest)
    if digest != EXPECTED_SHA:
        raise SystemExit("SHA mismatch; refusing to submit")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC, DEST)

    api = KaggleApi()
    api.authenticate()
    today = datetime.now(timezone.utc).date()
    existing = submissions(api)
    today_cnt = sum(1 for s in existing if str(getattr(s, "date", "")).startswith(str(today)))
    print(f"existing={len(existing)} today_utc={today_cnt} quota={MAX_DAILY}")
    if today_cnt >= MAX_DAILY:
        print("NO_SLOT")
        return 2

    before = {getattr(s, "ref", None) for s in existing}
    print("Submitting", DEST)
    result = api.competition_submit(str(DEST), MESSAGE, COMP, quiet=False)
    print("SUBMIT_RESULT", result)

    target = None
    t0 = time.time()
    while time.time() - t0 < 900:
        time.sleep(15)
        rows = submissions(api)
        cand = None
        for s in rows:
            ref = getattr(s, "ref", None)
            if ref not in before:
                cand = s
                target = ref
                break
        if cand is None and target is not None:
            for s in rows:
                if getattr(s, "ref", None) == target:
                    cand = s
                    break
        if cand is None and rows:
            cand = rows[0]
        if cand is None:
            print(f"[{time.time()-t0:.0f}s] waiting for submission row")
            continue
        status = str(getattr(cand, "status", ""))
        pub = getattr(cand, "public_score", None) or getattr(cand, "publicScore", None)
        err = getattr(cand, "error_description", None) or getattr(cand, "errorDescription", None)
        ref = getattr(cand, "ref", None)
        print(
            f"[{time.time()-t0:.0f}s] ref={ref} status={status} public={pub} err={err} "
            f"file={getattr(cand, 'file_name', None)} desc={getattr(cand, 'description', None)}"
        )
        up = status.upper()
        if any(x in up for x in ("COMPLETE", "ERROR", "FAILED")):
            print("FINAL", ref, status, pub, err)
            return 0 if "COMPLETE" in up else 1
        # Simulation submissions often stay PENDING while validation/ladder starts.
        if pub not in (None, "", "None") and "PENDING" not in up:
            print("SCORED", ref, status, pub)
            return 0
    print("POLL_TIMEOUT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
