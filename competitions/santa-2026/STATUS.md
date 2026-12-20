# Santa 2026 — The Elf Calculator

*Last updated: 2026-12-20 01:52 UTC*

## Competition
- URL: https://www.kaggle.com/competitions/santa-2026
- Title: **Santa 2026 - The Elf Calculator**
- Task: synthesize arithmetic programs that build each puzzle's target integers from small starting values on a 48-register machine (`+`, `-`, `*`, exact `/`). Every intermediate value must stay in `1..value_limit`.
- Metric: **Santa 2026 Metric** = total instruction count across 1,000 scored puzzles. **Lower is better.**
- Submission format: CSV with columns `id,program`. `program` is a JSON list of `[op, i, j, dest]` instructions. Max 4,096 instructions and 128 KiB per program cell.
- Code competition: **No** (`isKernelsSubmissionsOnly=False`). Direct CSV upload is allowed.
- Deadline: **2027-01-28 23:59 UTC**
- Merger / new entrant deadline: **2027-01-21 23:59 UTC**
- Daily submission quota: **100**
- Prize: $50,000
- Teams: **6,723** (live API, 2026-12-20)
- Data downloaded: `practice_puzzles.csv` (200), `puzzles.csv` (1,000), `sample_submission.csv`

## Live Standing
- Account: `akhilchintu987` / team **Akhil Vydyula**
- Score: **`124190`**
- Rank: **#621 / 6,723**
- Submission: ref `60141670`, `2026-12-20 01:51:11 UTC`, status `COMPLETE`, description `verified public merge 124190`
- Daily quota used today (UTC): **1 / 100**
- #1: `119490` (wata) | #10: `121383` | #100: `123695` | #500: `124188` | #1000: `124199`
- Tie band: **100 teams at 124190**; 526 teams strictly better

## What we ran
This is an optimization competition, so the first board entry is a verified public-program merge rather than a from-scratch solver.

1. Recon via `KaggleApi`: competition metadata, files, submissions, leaderboard, public notebooks/datasets.
2. Downloaded competition data and the current public frontier notebooks/datasets.
3. Implemented an exact local referee in `src/verify.py` and replayed every candidate program.
4. Merged the shortest valid program per puzzle in `src/merge_public.py`.
5. Local replay of `submissions/submission.csv`: **1,000 / 1,000 valid, 124,190 instructions**.
6. Submitted only after the file validated and a daily slot was free.

Best public sources used in the merge:
- `goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-124-190` → verified **124,190**
- `georgymamarin/santa-2026-two-program-lineages` → verified **124,191**
- `ozertuu/santa-2026-open-frontier-lb-124-191` and several 124,191 public notebooks
- Older public portfolios (Rudolph, Evgen atlas, etc.) filled remaining ties

The merge matched the best verified public file (**124,190**). No local rewrite beat that total.

## Artifacts
| Path | Role |
|---|---|
| `src/verify.py` | Exact referee / submission validator |
| `src/merge_public.py` | Per-puzzle shortest-program merge |
| `src/submit.py` | Validate, check quota, submit CSV |
| `submissions/submission.csv` | Submitted file, local score 124190 |
| `reports/merge_report.json` | Source coverage for the merge |

Raw competition data, public notebook dumps, and leaderboard zips stay local under `data/`, `refs/`, and `tmp_lb/`.

## Next steps
1. Keep a rolling public merge: re-download the latest frontier datasets/notebooks and resubmit only when the verified total drops below **124190**.
2. Attack high-slack puzzles first (`scored_0580`, `scored_0939`, `scored_0373`, `scored_0993`) with cut-and-regrow / LNS using the public bank of alternate programs.
3. Add a local improver on top of the merged frontier (peephole rewrites, register reallocation, small destroy-repair) and accept a new submission only after exact replay.
4. Target the next public band: **≤124188** to clear the current #500 score, then push toward the low-124k / high-123k range.

Do not submit an unverified rewrite. Public score is a diagnostic; keep every accepted file replay-clean.
