# 2026 ML&DL Final Project Make-up Competition

Semantic segmentation of polymer-foam SEM images: predict per-pixel
`wall / small / medium / large` on 384×384 test tiles.

| | |
|---|---|
| Competition | [2026-ml-dl-final-project-make-up-competition](https://www.kaggle.com/competitions/2026-ml-dl-final-project-make-up-competition) |
| Metric | Mean tile mean-IoU over {small, medium, large} |
| Deadline | 2026-12-23 14:00 UTC |
| Submissions | 5/day (API shows 10); pick 2 for private LB |
| Access | **Invitation-only** (NTU 2026 ML course) |

## Class map

| Value | Class | Full-image cell area |
|------:|-------|----------------------|
| 0 | wall | — |
| 1 | small | &lt; 6000 px |
| 2 | medium | 6000–13999 px |
| 3 | large | ≥ 14000 px |
| 255 | ignore | excluded from loss/score |

Cell area is measured on the **original full image**, not the visible tile crop.
Border-cut cells must still be labeled by full size.

## Setup

```powershell
# from repo root
.\.venv\Scripts\python.exe -m pip install -r competitions/2026-ml-dl-makeup/requirements.txt
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/download.py
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/train.py --folds 5 --epochs 60
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/predict.py --tta --ensemble
.\.venv\Scripts\python.exe competitions/2026-ml-dl-makeup/src/submit.py
```

## Pipeline (strongest feasible)

1. **Supervised SegFormer-B2** (timm / SMP) trained on random 384 crops from full SEM labels, `ignore_index=255`.
2. **Heavy geometric + photometric augs** matching test (rotate/flip + CLAHE/noise).
3. **Loss:** CE + Dice (ignore 255), mild class weights for medium/large.
4. **5-fold image-level CV** reporting competition mean-IoU.
5. **TTA** (8× dihedral) at test time; optional fold ensemble.
6. **Semi-supervised:** pseudo-label `unlabeled/` with high-confidence masks (ablation).
7. Pack masks via official `make_submission.py` / `rle.py`.

## Access blocker

Authenticated Kaggle user cannot download or submit until invited:

`Permission 'competitions.participate' was denied`

Invite the course-registered Kaggle account (or switch credentials), then re-run `download.py` → train → submit.
