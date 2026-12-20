"""Download Santa 2026 data and inspect files, sample submission, and leaderboard."""
from __future__ import annotations

import csv
import zipfile
from collections import Counter
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LB = ROOT / "tmp_lb"
COMP = "santa-2026"


def peek_csv(path: Path, n: int = 5):
    print(f"\n=== {path.name} size={path.stat().st_size} ===")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = []
        header = next(reader)
        print("header:", header)
        for i, row in enumerate(reader):
            if i < n:
                print(" row", i, [c[:120] + ("..." if len(c) > 120 else "") for c in row])
            rows.append(row)
        print("n_rows", len(rows), "n_cols", len(header))
        if rows:
            lens = [len(r[1]) if len(r) > 1 else 0 for r in rows]
            print("col1 lens min/max/mean", min(lens), max(lens), sum(lens) / len(lens))
            print("first ids", [r[0] for r in rows[:8]], "last ids", [r[0] for r in rows[-3:]])
    return header, rows


def main():
    api = KaggleApi()
    api.authenticate()
    DATA.mkdir(parents=True, exist_ok=True)
    print("Downloading competition files...")
    api.competition_download_files(COMP, path=str(DATA), quiet=False, force=False)
    for p in sorted(DATA.iterdir()):
        print(" data:", p.name, p.stat().st_size)

    zips = list(DATA.glob("*.zip"))
    for z in zips:
        print("extracting", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(DATA)

    for name in ("practice_puzzles.csv", "puzzles.csv", "sample_submission.csv"):
        p = DATA / name
        if p.exists():
            peek_csv(p, n=8)
        else:
            print("MISSING", p)

    # Leaderboard zip
    lb_zip = next(LB.glob("*.zip"), None)
    if lb_zip:
        with zipfile.ZipFile(lb_zip) as zf:
            print("\nLB zip names", zf.namelist())
            zf.extractall(LB)
    csvs = list(LB.glob("*.csv"))
    for p in csvs:
        print("\n=== FULL LB", p.name, "===")
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        print("cols", reader.fieldnames, "n", len(rows))
        print("top5", rows[:5])
        print("bottom3", rows[-3:])
        scores = []
        for r in rows:
            try:
                scores.append(float(r.get("Score") or r.get("score") or 0))
            except Exception:
                pass
        if scores:
            print("score min/max", min(scores), max(scores))
            for q in (10, 50, 100, 200, 500, 1000, 2000, 5000):
                if q <= len(scores):
                    print(f"  rank {q} score {scores[q-1]}")
        ours = [r for r in rows if "akhil" in str(r).lower() or "chintu" in str(r).lower()]
        print("our rows", ours[:5], "count", len(ours))


if __name__ == "__main__":
    main()
