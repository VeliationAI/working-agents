#!/usr/bin/env bash
# Solver-off private proxy on the 4 sample games (requires competition dataset + agent.py).
set -euo pipefail
export GGA_ENABLE_SAMPLE_SOLVERS=0
export GGA_HEADLESS=1
AGENT="${1:-/kaggle/working/agent.py}"
MINUTES="${2:-2}"
ROOT="${GGA_ROOT:-.}"
for game in off_line asteroid_capitalist blarglike cavebots; do
  echo "=== private proxy: $game (${MINUTES}m) ==="
  python -m gga.game --game "$game" --agent "$AGENT" --minutes "$MINUTES" || true
done
