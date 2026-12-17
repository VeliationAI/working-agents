"""Maintain / print finals selection from STATUS.md submit ladder.

Usage:
  python scripts/finals_select.py
  python scripts/finals_select.py --mark v3 v7
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

STATUS = Path(__file__).resolve().parents[1] / "STATUS.md"


def parse_ladder(text: str) -> list[dict]:
    rows = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Ver |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            if re.match(r"^\|\s*-+", line):
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 6:
                rows.append(
                    {
                        "ver": parts[0],
                        "date": parts[1],
                        "public": parts[2],
                        "proxy": parts[3],
                        "notes": parts[4],
                        "finalist": parts[5],
                    }
                )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mark", nargs="*", help="Versions to mark as finalist candidates")
    args = ap.parse_args()
    text = STATUS.read_text(encoding="utf-8")
    rows = parse_ladder(text)
    print("Submit ladder:")
    for r in rows:
        print(f"  {r['ver']}: public={r['public']} proxy={r['proxy']} finalist={r['finalist']} — {r['notes']}")

    if args.mark:
        if len(args.mark) > 2:
            raise SystemExit("Competition allows at most 2 selected final submissions")
        new_lines = []
        marks = set(args.mark)
        for line in text.splitlines():
            if line.startswith("| v") or line.startswith("| Ver"):
                parts = [p.strip() for p in line.strip("|").split("|")]
                if parts and parts[0] in marks:
                    parts[-1] = "YES"
                    line = "| " + " | ".join(parts) + " |"
                elif parts and parts[0].startswith("v") and parts[0] not in marks:
                    # clear other YES when re-marking
                    if parts[-1].upper() == "YES":
                        parts[-1] = ""
                        line = "| " + " | ".join(parts) + " |"
            new_lines.append(line)
        STATUS.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        print("Marked finalists:", ", ".join(args.mark))
    else:
        print("\nPrivate-first rule: prefer highest solver-off proxy among healthy runs.")
        print("Use: python scripts/finals_select.py --mark vX vY")


if __name__ == "__main__":
    main()
