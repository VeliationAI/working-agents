"""Static checks for latency + coach-memory patches (no GPU required)."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL04 = (ROOT / "src" / "kaggle_cells" / "cell_04.py").read_text(encoding="utf-8")
CELL05 = (ROOT / "src" / "kaggle_cells" / "cell_05.py").read_text(encoding="utf-8")
DISPATCH = (ROOT / "sample_solvers" / "dispatch.py").read_text(encoding="utf-8")


def main() -> None:
    assert "ACT_SECONDS=0.0" in CELL04, "expected ACT_SECONDS=0.0 latency patch"
    assert "Coach-amnesia fix" in CELL05 and "prev_learned" in CELL05
    assert "GGA_ENABLE_SAMPLE_SOLVERS" in DISPATCH
    assert "ENABLE_SAMPLE_SOLVERS" in DISPATCH
    # Prefix-cache friendly: coach convo append-only message list
    assert "never rewritten between trims" in CELL04 or "CoachConvo" in CELL04
    # Stall / freeze signals present in harness
    assert "frozen" in CELL05 and "_looping" in CELL05
    print("OK: latency + stability patches present")
    # Rough token budget sanity
    m = re.search(r"ACT_MAX_TOKENS=(\d+)", CELL04)
    assert m and int(m.group(1)) <= 64
    print("OK: actor token budget <= 64")


if __name__ == "__main__":
    main()
