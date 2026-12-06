# ROGII Wellbore Curve Tracing

Kaggle: [rogii-2-wellbore-curve-tracing](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing)

Trace polylines on scanned well-log rasters. Metric: **Curve-PQ** (4 px tolerance, Hungarian matching, 1600-row windows).

## Status

| Step | State |
|------|-------|
| Solution code | Ready (U-Net + pixel embeddings + graph linking) |
| Kaggle API auth | **Blocked** — need `~/.kaggle/kaggle.json` |
| Data download (~112 GB) | Waiting on auth |
| Train / submit | Waiting on data |

## Setup (one-time)

1. Join the competition on Kaggle.
2. Create an API token: Account → Settings → API → Create New Token.
3. Save as `%USERPROFILE%\.kaggle\kaggle.json`.
4. Then run:

```powershell
cd competitions\rogii-wellbore
..\..\.venv\Scripts\pip install -r requirements.txt
python -m src.download
python -m src.train --batches 1,2,3,4,5 --val-batch 12
python -m src.infer --out submissions\submission.csv.zip
python -m src.submit
```

## Approach

1. **Segmentation + embeddings** — U-Net predicts a curve mask and a D-dim embedding per pixel (discriminative loss keeps same-curve pixels close, different curves apart).
2. **Instance clustering** — connected components on the mask, then embedding affinity splits crossings/merges.
3. **Polyline extraction** — skeletonize each instance, order vertices top→bottom, insert `null` gaps where the line breaks.
4. **Zone-aware inference** — predictions outside evaluation zones are ignored by the metric; we still predict full-width but drop ultra-short (<50 px) pieces.

Public reference: baseline ~0.44 local / embeddings notebook ~0.60 LB.

## Data layout (after download)

```
data/
  train/   # asimandia/rogii-wellbore-train
  test/    # asimandia/rogii-wellbore-test-and-tools  (metric.py, sample_submission.csv, images)
```
