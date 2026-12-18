"""Download small competition meta files (AGENTS.md, metric.py, sample_submission.csv) and check dataset sizes."""
from __future__ import annotations

from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
META = ROOT / "data" / "meta"
META.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

COMP = "rogii-2-wellbore-curve-tracing"
for fname in ["AGENTS.md", "metric.py", "metric_native.rs", "sample_submission.csv"]:
    print(f"Downloading {fname}...")
    api.competition_download_file(COMP, fname, path=str(META), force=True, quiet=False)

# Also check dataset metadata sizes
for ds in ["asimandia/rogii-wellbore-test", "asimandia/rogii-wellbore-train"]:
    try:
        owner, slug = ds.split("/")
        res = api.dataset_list(search=slug, user=owner)
        if hasattr(res, "datasets"):
            res = res.datasets
        for d in res:
            if slug in str(getattr(d, "ref", "")):
                print(f"\nDataset {ds}: total_bytes={getattr(d, 'total_bytes', None) or getattr(d, 'size', None)}")
    except Exception as e:
        print(f"dataset_list {ds} err:", e)

# Check leaderboard top 10 and bottom/total
try:
    lb = api.competition_leaderboard_view(COMP)
    if hasattr(lb, "submissions"):
        lb = lb.submissions
    print(f"\n=== LEADERBOARD TOP 10 (returned {len(lb)}) ===")
    for i, row in enumerate(lb[:10], 1):
        print(f"  #{i}: {getattr(row, 'team_name', None) or getattr(row, 'teamName', None)} = {getattr(row, 'score', None)}")
except Exception as e:
    print("lb err:", e)

print("\nDownloaded files in", META)
for p in sorted(META.iterdir()):
    print(f"  {p.name}: {p.stat().st_size} bytes")
