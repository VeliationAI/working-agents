"""Poll Kaggle inference kernels, download & verify submission.csv.zip, submit & poll LB."""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
COMP = "rogii-2-wellbore-curve-tracing"
SAMPLE_CSV = ROOT / "data" / "meta" / "sample_submission.csv"
SUB_DIR = ROOT / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = ROOT / "logs" / "submissions.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _attr(obj, *names, default=None):
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        return default
    for n in names:
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


def _get_status(api: KaggleApi, slug: str) -> tuple[str, str]:
    st = api.kernels_status(slug)
    status = str(_attr(st, "status", default="")).upper()
    # Strip enum prefixes like KernelWorkerStatus.RUNNING
    if "." in status:
        status = status.split(".")[-1]
    err = str(_attr(st, "failureMessage", "failure_message", default="") or "")
    return status, err


def verify_zip(zip_path: Path) -> dict:
    assert zip_path.exists(), f"Missing {zip_path}"
    sample = pd.read_csv(SAMPLE_CSV, dtype=str)
    exp_ids = sample["id"].tolist()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 1 and names[0] == "submission.csv", f"Bad zip members: {names}"
        with zf.open("submission.csv") as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["id", "curves"], f"Bad columns: {list(df.columns)}"
    assert len(df) == len(exp_ids), f"Row mismatch: {len(df)} != {len(exp_ids)}"
    assert df["id"].tolist() == exp_ids, "ID order/set mismatch vs sample_submission.csv"

    n_curves, n_pts = [], []
    empty = 0
    max_c = 0
    max_p = 0
    bad_nan = 0
    non_int = 0
    for s in df["curves"].tolist():
        if "NaN" in s or "Infinity" in s:
            bad_nan += 1
        curves = json.loads(s)
        assert isinstance(curves, list), "curves must be a list"
        nc = len(curves)
        if nc == 0:
            empty += 1
        max_c = max(max_c, nc)
        n_curves.append(nc)
        pts_well = 0
        for c in curves:
            for pt in c:
                if pt is not None:
                    pts_well += 1
                    if not (isinstance(pt[0], int) and isinstance(pt[1], int)):
                        non_int += 1
        max_p = max(max_p, pts_well)
        n_pts.append(pts_well)

    assert bad_nan == 0, f"Found {bad_nan} NaN/Inf strings"
    assert max_c <= 300, f"max_curves={max_c} > 300"
    assert max_p <= 5_000_000, f"max_pts={max_p} > 5M"
    assert non_int == 0, f"Found {non_int} non-int coordinates"
    assert empty < len(exp_ids), "All 1,000 wells are empty!"
    return {
        "rows": len(df),
        "empty": empty,
        "max_curves": max_c,
        "median_curves": float(pd.Series(n_curves).median()),
        "mean_curves": float(pd.Series(n_curves).mean()),
        "max_pts": max_p,
        "total_pts": int(sum(n_pts)),
        "size_mb": round(zip_path.stat().st_size / 1e6, 2),
    }


def _get_subs(api: KaggleApi) -> list:
    res = api.competition_submissions(COMP)
    return list(res.submissions) if hasattr(res, "submissions") else list(res)


def submit_and_poll(api: KaggleApi, zip_path: Path, message: str, timeout: int = 900) -> dict:
    before_refs = {str(_attr(s, "ref")) for s in _get_subs(api)}
    log(f"SUBMITTING {zip_path.name} ({zip_path.stat().st_size/1e6:.2f} MB): {message}")
    api.competition_submit(file_name=str(zip_path), message=message, competition=COMP, quiet=True)
    t0 = time.time()
    target_ref = None
    while time.time() - t0 < timeout:
        time.sleep(10)
        subs = _get_subs(api)
        cand = None
        for s in subs:
            ref = str(_attr(s, "ref"))
            if ref not in before_refs:
                cand = s
                target_ref = ref
                break
        if cand is None and target_ref is not None:
            for s in subs:
                if str(_attr(s, "ref")) == target_ref:
                    cand = s
                    break
        if cand is None:
            continue
        status = str(_attr(cand, "status", default="")).upper()
        if "." in status:
            status = status.split(".")[-1]
        pub = _attr(cand, "public_score", "publicScore", default="")
        err = _attr(cand, "error_description", "errorDescription", default="")
        ref = str(_attr(cand, "ref"))
        log(f"  SUB ref={ref} status={status} public={pub} err={err}")
        if status in ("COMPLETE", "ERROR", "FAILED") or "COMPLETE" in status or "ERROR" in status:
            return {"ref": ref, "status": status, "public_score": pub, "error": err}
    return {"ref": target_ref, "status": "TIMEOUT", "public_score": "", "error": ""}


def fetch_rank_and_teams(api: KaggleApi, score_str: str) -> tuple[str, str]:
    tc = "?"
    rank = "?"
    try:
        comps = api.competitions_list(search=COMP)
        comps = comps.competitions if hasattr(comps, "competitions") else comps
        for c in comps:
            if COMP in str(_attr(c, "ref", default="")):
                tc = str(_attr(c, "team_count", "teamCount", default="?"))
    except Exception:
        pass
    try:
        lb_dir = ROOT / "tmp_lb"
        lb_dir.mkdir(exist_ok=True)
        api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
        zips = list(lb_dir.glob("*.zip"))
        if zips:
            with zipfile.ZipFile(zips[0], "r") as zf:
                csvs = [n for n in zf.namelist() if n.endswith(".csv")]
                if csvs:
                    with zf.open(csvs[0]) as f:
                        lb = pd.read_csv(f)
                    if "Score" in lb.columns and score_str:
                        sc = float(score_str)
                        better = int((lb["Score"].astype(float) > sc).sum())
                        rank = str(better + 1)
                    if "TeamName" in lb.columns:
                        me = lb[lb["TeamName"].astype(str).str.contains("akhil", case=False, na=False)]
                        if len(me) > 0:
                            rank = str(me.iloc[0].get("Rank", rank))
                    tc = str(len(lb))
    except Exception as e:
        log(f"  (rank lookup note: {e})")
    return rank, tc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll-sec", type=int, default=45)
    ap.add_argument("--max-min", type=int, default=90)
    args = ap.parse_args()

    api = KaggleApi()
    api.authenticate()

    targets = [
        {
            "slug": "akhilchintu987/rogii-wellbore-eda-v1-inference",
            "out_name": "sub_eda_v1.csv.zip",
            "msg": "EDA-v1 ResNet18 6ch + HFlip TTA + CC-link (b12 CV 0.5233)",
            "done": False,
        },
        {
            "slug": "akhilchintu987/rogii-wellbore-ens-v2-inference",
            "out_name": "sub_ens_v2.csv.zip",
            "msg": "Ens-v2 50/50 ResNet18+ResNet34 6ch + CC-link ml200 (b12 CV 0.5623)",
            "done": False,
        },
    ]

    t_start = time.time()
    while time.time() - t_start < args.max_min * 60:
        for t in targets:
            if t["done"]:
                continue
            try:
                status, err = _get_status(api, t["slug"])
            except Exception as e:
                log(f"WARN status {t['slug']}: {e}")
                continue
            log(f"KERNEL {t['slug'].split('/')[-1]} -> {status}" + (f" ({err})" if err else ""))
            if status == "COMPLETE":
                dl_dir = ROOT / "tmp_dl" / t["slug"].split("/")[-1]
                dl_dir.mkdir(parents=True, exist_ok=True)
                log(f"  Downloading output of {t['slug']}...")
                api.kernels_output(t["slug"], path=str(dl_dir), force=True)
                src_zip = dl_dir / "submission.csv.zip"
                dst_zip = SUB_DIR / t["out_name"]
                if not src_zip.exists():
                    log(f"  ERROR: submission.csv.zip not found in {list(dl_dir.iterdir())}")
                    t["done"] = True
                    continue
                if dst_zip.exists():
                    dst_zip.unlink()
                src_zip.replace(dst_zip)
                stats = verify_zip(dst_zip)
                log(f"  VERIFIED {dst_zip.name}: {stats}")
                res = submit_and_poll(api, dst_zip, t["msg"])
                rank, tc = fetch_rank_and_teams(api, str(res.get("public_score", "")))
                log(f"  RESULT {t['out_name']}: ref={res['ref']} status={res['status']} LB={res['public_score']} rank={rank}/{tc}")
                t["done"] = True
            elif status in ("ERROR", "FAILED", "CANCELLED"):
                dl_dir = ROOT / "tmp_dl" / (t["slug"].split("/")[-1] + "_err")
                dl_dir.mkdir(parents=True, exist_ok=True)
                try:
                    api.kernels_output(t["slug"], path=str(dl_dir), force=True)
                    for lf in dl_dir.glob("*.log"):
                        txt = lf.read_text(encoding="utf-8", errors="replace")
                        log(f"  ERROR LOG TAIL ({lf.name}):\n" + txt[-2500:])
                except Exception as e:
                    log(f"  Could not fetch error log: {e}")
                t["done"] = True

        if all(t["done"] for t in targets):
            log("ALL TARGETS FINISHED.")
            return
        time.sleep(args.poll_sec)
    log("TIMEOUT reached in wait_and_submit.py")


if __name__ == "__main__":
    main()
