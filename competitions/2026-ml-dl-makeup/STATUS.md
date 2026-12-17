# STATUS — 2026 ML&DL Make-up Competition

**Updated:** 2026-12-17

## Leaderboard bar (public)

| Rank | Team | Score |
|-----:|------|------:|
| 1 | r15521501 | **0.58917** |
| 2 | b13501004_jim | 0.58805 |
| 3 | r15521503_RyanH | 0.58454 |
| 4 | r14521513_YiChengChao | 0.58407 |
| 5 | b13704019_沒token了 | 0.58134 |

- Teams: ~40 · Submissions: ~94 · Public tiles: 57 / Private: 56
- Deadline: **2026-12-23 14:00 UTC**
- Metric: mean over tiles of mean IoU over {small, medium, large}
- Kernels-only: **no** (CSV submit OK)

## Our results

| Item | Value |
|------|-------|
| Best CV (mean IoU) | **blocked — no data access** |
| Best public LB | **not submitted** |
| Submission URL | — |
| Notebook URL | — |
| Gap to #1 | unknown until first valid submit |

## Blocker (hard)

```
HTTP 403 — Permission 'competitions.participate' was denied
```

Competition is **invitation-required** (NTU 2026 ML course students only).
Account authenticated in this environment is **not** invited, so:

- data download fails
- rules accept / participate fails
- submissions are impossible

**Unblock:** invite / switch to the course-registered Kaggle account, then:

```powershell
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/download.py
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/train.py --folds 5 --epochs 60
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/predict.py --tta --ensemble
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/submit.py
```

## Top-1 feasibility (honest)

- Public #1 ≈ **0.589** with a tight top-10 (~0.579–0.589). Room exists, but private LB decides.
- Strong path once data is available: SegFormer-B2 + crop training that preserves full-cell size labels + 8× TTA + fold ensemble; then SSL on 366 unlabeled SEMs.
- **Cannot claim #1 yet** — zero trained models / submits from this env.
- Eligibility risk: even with a working model, final course ranking may require the official student account + report.

## Next ablations (after access)

1. SegFormer-B2 vs Unet++/EffNet-B4 vs DeepLabV3+ (same CV).
2. Crop strategy: random 384 vs multi-scale vs full-image then tile.
3. Border-cell emphasis (oversample crops where cells touch crop edge).
4. Pseudo-label unlabeled with confidence filter; retrain.
5. Test-time morph / CC consistency (only if CV improves).
6. Ensemble diverse encoders; submit best CV + best public.
