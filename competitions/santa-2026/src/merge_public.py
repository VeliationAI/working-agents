"""Merge the shortest verified public Elf Calculator programs per puzzle."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import load_puzzles, replay, score_submission

ROOT = Path(__file__).resolve().parents[1]
PUZZLES = ROOT / "data" / "puzzles.csv"
OUT = ROOT / "submissions" / "submission.csv"
REPORT = ROOT / "reports" / "merge_report.json"

CANDIDATE_GLOBS = [
    ROOT / "tmp_lb" / "kernel_outputs",
    ROOT / "tmp_lb" / "datasets",
]


def iter_program_files() -> list[Path]:
    files = []
    for base in CANDIDATE_GLOBS:
        if not base.exists():
            continue
        for p in base.rglob("*.csv"):
            name = p.name.lower()
            if (
                name in {
                    "submission.csv",
                    "submission_live_merge.csv",
                    "best_programs.csv",
                    "our_programs.csv",
                    "public_frontier.csv",
                    "rudolph_programs.csv",
                    "bank.csv",
                }
                or "program" in name
                or name.startswith("frontier_")
                or name.startswith("submission")
            ):
                files.append(p)
    return sorted(set(files))


def read_programs(path: Path) -> list[tuple[str, str]]:
    csv.field_size_limit(1 << 30)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        fields = {h.lower(): h for h in reader.fieldnames}
        id_key = fields.get("id")
        prog_key = fields.get("program") or fields.get("best_program")
        if not id_key or not prog_key:
            return []
        out = []
        for row in reader:
            pid = row.get(id_key)
            prog = row.get(prog_key)
            if pid and prog:
                out.append((pid, prog))
        return out


def main() -> None:
    puzzles = load_puzzles(PUZZLES)
    best: dict[str, tuple[int, str, str]] = {}
    source_stats = []

    files = iter_program_files()
    print(f"candidate files: {len(files)}")
    for path in files:
        programs = read_programs(path)
        unique_ids = {pid for pid, _ in programs}
        if not unique_ids:
            print(f"  skip {path.relative_to(ROOT)} ids=0 rows={len(programs)}")
            continue
        valid = 0
        failed = 0
        improved = 0
        per_best: dict[str, int] = {}
        for pid, raw in programs:
            if pid not in puzzles:
                continue
            try:
                prog = json.loads(raw)
                cost = replay(puzzles[pid], prog)
            except Exception:
                failed += 1
                continue
            valid += 1
            prev_file = per_best.get(pid)
            if prev_file is None or cost < prev_file:
                per_best[pid] = cost
            prev = best.get(pid)
            if prev is None or cost < prev[0]:
                best[pid] = (cost, raw, str(path.relative_to(ROOT)))
                improved += 1
        rel = str(path.relative_to(ROOT))
        file_total = sum(per_best.values()) if len(per_best) == 1000 else None
        source_stats.append(
            {
                "path": rel,
                "rows": len(programs),
                "valid_ids": len(per_best),
                "failed_rows": failed,
                "total": file_total,
                "improved_puzzles": improved,
            }
        )
        score_s = file_total if file_total is not None else "partial"
        print(
            f"  {rel}: ids={len(per_best)}/1000 rows={len(programs)} "
            f"failed={failed} total={score_s} improved={improved}"
        )

    missing = [pid for pid in puzzles if pid not in best]
    if missing:
        raise SystemExit(f"merge incomplete, missing {len(missing)} puzzles e.g. {missing[:5]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "program"])
        writer.writeheader()
        for pid in puzzles:
            writer.writerow({"id": pid, "program": best[pid][1]})

    total, per = score_submission(puzzles, OUT)
    by_source = defaultdict(int)
    for pid, (cost, _raw, src) in best.items():
        by_source[src] += 1

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "total_instructions": total,
        "n_puzzles": len(per),
        "sources_used": dict(sorted(by_source.items(), key=lambda kv: (-kv[1], kv[0]))),
        "source_stats": source_stats,
        "submission": str(OUT.relative_to(ROOT)),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"MERGED total={total} wrote {OUT}")
    print("sources used:")
    for src, n in report["sources_used"].items():
        print(f"  {n:4d}  {src}")


if __name__ == "__main__":
    main()
