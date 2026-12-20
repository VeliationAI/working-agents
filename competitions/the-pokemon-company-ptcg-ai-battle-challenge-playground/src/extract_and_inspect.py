"""Extract competition zip with Windows long-path handling and inspect sample agent."""
from __future__ import annotations

import csv
import os
import zipfile
from pathlib import Path

COMP = "the-pokemon-company-ptcg-ai-battle-challenge-playground"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZIP_PATH = DATA / f"{COMP}.zip"
EXTRACT = DATA / "comp"
LB_ZIP = ROOT / "tmp_lb" / f"{COMP}.zip"
USER = "akhilchintu987"


def win_long(path: Path) -> str:
    p = str(path.resolve())
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = dest / info.filename
            if info.is_dir() or info.filename.endswith("/"):
                os.makedirs(win_long(target), exist_ok=True)
                continue
            os.makedirs(win_long(target.parent), exist_ok=True)
            with zf.open(info, "r") as src, open(win_long(target), "wb") as out:
                out.write(src.read())
        print(f"extracted {len(zf.namelist())} members to {dest}")


def main() -> None:
    if not ZIP_PATH.exists():
        raise SystemExit(f"missing {ZIP_PATH}")
    extract_zip(ZIP_PATH, EXTRACT)

    print("\n=== SAMPLE AGENT FILES ===")
    sample_roots = list(EXTRACT.rglob("main.py"))
    for p in sample_roots:
        print("main.py at", p)
        print(p.read_text(encoding="utf-8", errors="replace"))
        deck = p.parent / "deck.csv"
        if deck.exists():
            print("--- deck.csv ---")
            print(deck.read_text(encoding="utf-8", errors="replace"))

    print("\n=== CG PYTHON ===")
    for name in ("api.py", "game.py", "sim.py", "utils.py", "__init__.py"):
        hits = list(EXTRACT.rglob(name))
        for h in hits:
            if "cg" in h.parts:
                print(f"\n----- {h.relative_to(EXTRACT)} -----")
                print(h.read_text(encoding="utf-8", errors="replace"))

    print("\n=== ENGINE README ===")
    for h in EXTRACT.rglob("README.md"):
        print(f"\n----- {h.relative_to(EXTRACT)} -----")
        print(h.read_text(encoding="utf-8", errors="replace")[:4000])

    print("\n=== CARD CSV HEADERS ===")
    for csv_name in ("EN_Card_Data_R2_full.csv", "JP_Card_Data_R2_full.csv"):
        hits = list(EXTRACT.rglob(csv_name))
        for h in hits:
            with h.open(encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f)
                header = next(reader)
                rows = list(reader)
            print(csv_name, "cols", header, "nrows", len(rows))
            print(" first row", rows[0][:12] if rows else None)

    print("\n=== OUR RANK ON FULL LB ===")
    if LB_ZIP.exists():
        with zipfile.ZipFile(LB_ZIP, "r") as zf:
            name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            text = zf.read(name).decode("utf-8")
        rows = list(csv.DictReader(text.splitlines()))
        print("lb rows", len(rows), "cols", list(rows[0].keys()) if rows else None)
        ours = []
        for i, r in enumerate(rows, 1):
            blob = " ".join(str(v) for v in r.values()).lower()
            if USER.lower() in blob or "akhil" in blob:
                ours.append((i, r))
        print("ours matches", len(ours))
        for i, r in ours[:10]:
            print(" ", i, r)
        print("top 10:")
        for i, r in enumerate(rows[:10], 1):
            print(" ", i, r)
        scores = []
        for r in rows:
            try:
                scores.append(float(r.get("Score") or r.get("score") or 0))
            except Exception:
                pass
        if scores:
            ss = sorted(scores)
            print(
                "n_scored",
                len(scores),
                "max",
                max(scores),
                "p90",
                ss[int(0.9 * (len(ss) - 1))],
                "median",
                ss[len(ss) // 2],
                "min",
                min(scores),
            )


if __name__ == "__main__":
    main()
