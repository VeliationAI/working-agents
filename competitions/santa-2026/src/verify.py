"""Exact Santa 2026 Elf Calculator referee and submission scorer."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

MAX_INS = 4096
MAX_BYTES = 131072
N_REGS_DEFAULT = 48
OPS = {"+", "-", "*", "/"}


def load_puzzles(path: Path) -> dict[str, dict]:
    puzzles = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = {
                "id": row["id"],
                "starting_values": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "value_limit": int(row["value_limit"]),
                "registers": int(row["registers"]),
            }
    return puzzles


def replay(puzzle: dict, program) -> int:
    starts = puzzle["starting_values"]
    targets = puzzle["targets"]
    limit = puzzle["value_limit"]
    n_reg = puzzle.get("registers", N_REGS_DEFAULT)

    if not isinstance(program, list):
        raise ValueError("program must be a list")
    if len(program) > MAX_INS:
        raise ValueError(f"{len(program)} instructions > {MAX_INS}")

    registers = [None] * n_reg
    for k, v in enumerate(starts):
        registers[k] = int(v)
    missing = set(targets) - set(starts)

    for step, ins in enumerate(program):
        if not (isinstance(ins, list) and len(ins) == 4):
            raise ValueError(f"step {step}: instruction must be [op, i, j, dest]")
        op, i, j, dest = ins
        if op not in OPS:
            raise ValueError(f"step {step}: unknown operator {op!r}")
        if not all(type(x) is int and 0 <= x < n_reg for x in (i, j, dest)):
            raise ValueError(f"step {step}: register index out of range")
        left, right = registers[i], registers[j]
        if left is None or right is None:
            raise ValueError(f"step {step}: reads an uninitialized register")
        if op == "+":
            value = left + right
        elif op == "-":
            value = left - right
        elif op == "*":
            value = left * right
        else:
            if right == 0 or left % right != 0:
                raise ValueError(f"step {step}: division {left}/{right} is not exact")
            value = left // right
        if not (1 <= value <= limit):
            raise ValueError(f"step {step}: value {value} outside 1..{limit}")
        registers[dest] = value
        missing.discard(value)

    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"targets never produced: {sample}")
    return len(program)


def score_submission(puzzles: dict[str, dict], sub_path: Path) -> tuple[int, dict[str, int]]:
    csv.field_size_limit(1 << 30)
    with sub_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "id" not in rows[0] or "program" not in rows[0]:
        raise ValueError("submission must have columns id,program")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in submission")
    if set(ids) != set(puzzles):
        missing = sorted(set(puzzles) - set(ids))[:5]
        extra = sorted(set(ids) - set(puzzles))[:5]
        raise ValueError(f"id mismatch missing={missing} extra={extra}")

    per = {}
    for row in rows:
        pid = row["id"]
        raw = row["program"]
        if len(raw.encode("utf-8")) > MAX_BYTES:
            raise ValueError(f"{pid}: program cell exceeds {MAX_BYTES} bytes")
        try:
            program = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"{pid}: invalid JSON ({e})") from e
        try:
            per[pid] = replay(puzzles[pid], program)
        except Exception as e:
            raise ValueError(f"{pid}: {e}") from e
    return sum(per.values()), per


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[1]
    puzzles_path = Path(argv[1]) if len(argv) > 1 else root / "data" / "puzzles.csv"
    sub_path = Path(argv[2]) if len(argv) > 2 else root / "submissions" / "submission.csv"
    puzzles = load_puzzles(puzzles_path)
    total, per = score_submission(puzzles, sub_path)
    print(f"VALID {sub_path}")
    print(f"puzzles={len(per)} total_instructions={total}")
    longest = sorted(per.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print("longest:", ", ".join(f"{k}:{v}" for k, v in longest))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv))
    except Exception as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        raise SystemExit(1)
