# Finals selection (≤2 submissions)

Deadline: **March 1, 2027** (Kaggle: best private of up to two selected finals).

## Criteria (private-first)
1. Server healthy (no startup kill, low reject rate).
2. Highest **solver-off** sample proxy among healthy versions.
3. Tie-break: public score, then lower latency / fewer freezes.
4. Never pick a high-public / low-proxy “sample-solver inflated” run as sole finalist.

## Process
1. After each scored submit, fill Public + proxy columns in `STATUS.md`.
2. Near deadline, run:
   ```bash
   python competitions/generalist-gaming-agent/scripts/finals_select.py
   python competitions/generalist-gaming-agent/scripts/finals_select.py --mark vX vY
   ```
3. On Kaggle, select those two notebook versions as final submissions.

## Current candidates
- **v1** — baseline campaign push (score pending after Submit click)
