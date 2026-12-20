"""Download competition files and print remaining recon details."""
from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "the-pokemon-company-ptcg-ai-battle-challenge-playground"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LB_ZIP = ROOT / "tmp_lb" / f"{COMP}.zip"
USER = "akhilchintu987"


def obj_dict(obj):
    d = {}
    for a in dir(obj):
        if a.startswith("_"):
            continue
        try:
            v = getattr(obj, a)
        except Exception:
            continue
        if callable(v):
            continue
        d[a] = str(v)
    return d


def main():
    api = KaggleApi()
    api.authenticate()
    DATA.mkdir(parents=True, exist_ok=True)

    print("=== FULL COMPETITION OBJECT ===")
    resp = api.competitions_list(search=COMP)
    comps = getattr(resp, "competitions", None) or getattr(resp, "items", None) or resp
    for c in comps:
        d = obj_dict(c)
        if COMP in str(d.get("ref", "")):
            print(json.dumps(d, indent=2, ensure_ascii=False))

    print("\n=== DOWNLOAD ALL FILES ===")
    try:
        api.competition_download_files(COMP, path=str(DATA), quiet=False)
        print("download_files OK")
    except Exception as e:
        print("DOWNLOAD_ERR", type(e).__name__, e)

    zips = list(DATA.glob("*.zip"))
    print("zips:", [p.name for p in zips])
    for z in zips:
        extract_dir = DATA / z.stem
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(extract_dir)
            print(f"extracted {z.name} -> {extract_dir} n={len(zf.namelist())}")

    print("\n=== DATA TREE (top) ===")
    for p in sorted(DATA.rglob("*")):
        if p.is_file():
            rel = p.relative_to(DATA)
            if len(rel.parts) <= 4:
                print(f"  {rel} ({p.stat().st_size})")

    print("\n=== OUR RANK ON FULL LB ===")
    if LB_ZIP.exists():
        with zipfile.ZipFile(LB_ZIP, "r") as zf:
            name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(name) as f:
                text = f.read().decode("utf-8")
        rows = list(csv.DictReader(text.splitlines()))
        print("lb rows", len(rows), "cols", rows[0].keys() if rows else None)
        ours = []
        for i, r in enumerate(rows, 1):
            blob = " ".join(str(v) for v in r.values()).lower()
            if USER.lower() in blob or "akhil" in blob:
                ours.append((i, r))
        print("ours matches", len(ours))
        for i, r in ours[:10]:
            print(" ", i, r)
        print("top 5:")
        for i, r in enumerate(rows[:5], 1):
            print(" ", i, r)
        print("bottom 3:")
        for r in rows[-3:]:
            print(" ", r)
        scores = []
        for r in rows:
            try:
                scores.append(float(r.get("Score") or r.get("score") or 0))
            except Exception:
                pass
        if scores:
            print("n_scored", len(scores), "max", max(scores), "median", sorted(scores)[len(scores)//2], "min", min(scores))

    print("\n=== MORE KERNELS (hotness / date) ===")
    for sort_by in ("hotness", "dateCreated", "dateRun"):
        print(f"-- {sort_by} --")
        try:
            ks = api.kernels_list(competition=COMP, sort_by=sort_by, page_size=15)
            for k in ks:
                print(
                    f"  {getattr(k, 'ref', k)} | {getattr(k, 'title', '?')} | "
                    f"votes={getattr(k, 'total_votes', None)} last={getattr(k, 'last_run_time', None)}"
                )
        except Exception as e:
            print("  ERR", type(e).__name__, e)

    print("\n=== DATASETS SEARCH ===")
    try:
        ds = api.dataset_list(search="ptcg", page=1)
        items = getattr(ds, "datasets", None) or getattr(ds, "items", None) or ds
        for d in list(items)[:15]:
            print(
                f"  {getattr(d, 'ref', d)} | {getattr(d, 'title', '?')} | "
                f"votes={getattr(d, 'vote_count', None)} bytes={getattr(d, 'total_bytes', None)}"
            )
    except Exception as e:
        print("DS_ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
