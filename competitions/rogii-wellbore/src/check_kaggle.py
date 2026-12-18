"""Inspect Kaggle competition metadata and dataset file lists for rogii-2-wellbore-curve-tracing."""
from __future__ import annotations

import os
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "rogii-2-wellbore-curve-tracing"
api = KaggleApi()
api.authenticate()
print("Authenticated successfully!")

# Competition metadata
try:
    comps = api.competitions_list(search=COMP)
    if hasattr(comps, "competitions"):
        comps = comps.competitions
    for c in comps:
        ref = getattr(c, "ref", str(c))
        if COMP in str(ref):
            print("\n=== COMPETITION ===")
            for attr in [
                "ref", "title", "category", "reward", "deadline",
                "evaluation_metric", "is_kernels_submissions_only",
                "max_daily_submissions", "team_count", "user_has_entered",
                "total_bytes",
            ]:
                if hasattr(c, attr):
                    print(f"  {attr}: {getattr(c, attr)}")
except Exception as e:
    print("competitions_list err:", e)

# Submissions
try:
    subs = api.competition_submissions(COMP)
    if hasattr(subs, "submissions"):
        subs = subs.submissions
    print(f"\n=== SUBMISSIONS ({len(subs)}) ===")
    for s in subs[:10]:
        print(" ", getattr(s, "ref", None), getattr(s, "date", None), getattr(s, "status", None),
              getattr(s, "public_score", None), getattr(s, "description", None))
except Exception as e:
    print("competition_submissions err:", e)

# Competition files
try:
    cf = api.competition_list_files(COMP)
    files = cf.files if hasattr(cf, "files") else cf
    total = sum(getattr(f, "total_bytes", 0) or getattr(f, "totalBytes", 0) or 0 for f in files)
    print(f"\n=== COMP FILES ({len(files)}, total {total/1e9:.2f} GB) ===")
    for f in files[:60]:
        sz = getattr(f, "total_bytes", None) or getattr(f, "totalBytes", None) or 0
        print(f"  {getattr(f, 'name', f)}  ({sz/1e6:.2f} MB)")
    if len(files) > 60:
        print(f"  ... ({len(files)-60} more)")
except Exception as e:
    print("competition_list_files err:", e)

# External test dataset
for ds in ["asimandia/rogii-wellbore-test", "asimandia/rogii-wellbore-train"]:
    try:
        df = api.dataset_list_files(ds)
        files = df.files if hasattr(df, "files") else df
        nxt = getattr(df, "next_page_token", None) or getattr(df, "nextPageToken", None)
        total = sum(getattr(f, "total_bytes", 0) or getattr(f, "totalBytes", 0) or 0 for f in files)
        print(f"\n=== DATASET {ds} (page1: {len(files)} files, {total/1e9:.2f} GB, next={nxt}) ===")
        for f in files[:30]:
            sz = getattr(f, "total_bytes", None) or getattr(f, "totalBytes", None) or 0
            print(f"  {getattr(f, 'name', f)}  ({sz/1e6:.2f} MB)")
        if len(files) > 30:
            print(f"  ... ({len(files)-30} more on page 1)")
    except Exception as e:
        print(f"dataset_list_files {ds} err:", e)
