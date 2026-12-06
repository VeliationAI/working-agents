"""python -m src.<module> helpers."""

from __future__ import annotations

import runpy
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.<download|train|infer|submit>")
        raise SystemExit(1)
