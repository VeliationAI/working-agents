# Spaceship Titanic

Kaggle: [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)

Binary classification: predict `Transported`. Metric: **accuracy**.

## Best score (this repo)

| Version | OOF | Public LB | Notes |
|---------|-----|-----------|-------|
| **blend cat/lgb/xgb** | 0.81491 | **0.80780** | 5-fold FE52, OOF-tuned weights |
| fast CatBoost | **0.81916** | 0.80734 | 5-fold seed 42, string cats |
| majority fast+v2+blend | — | 0.80734 | binary vote |
| v2 seed-avg blend | 0.81905 | 0.80570 | 7-fold x 3 seeds |
| v1 blend | 0.81629 | 0.80149 | 5-fold LGB+XGB+Cat |

Public LB is noisy (~0.01 CV–LB gap here). Competitive public scores often sit ~0.81–0.816+; some #1 scores are perfect/leakage. Trust CV, submit sparingly.

## Approach

1. Cabin / PassengerId / Name decomposition + spend & group aggregates (CabinNum, spend shares, deck-relative features)
2. CatBoost-heavy CV; optional LGB+XGB blend with OOF-tuned weights + threshold
3. Do **not** use CatBoost `task_type=GPU` on RTX 4050 6GB — hard-crashes. Prefer CPU CatBoost; optional Torch MLP / XGB CUDA if VRAM free.
4. Sanitize numeric FE (`inf` → 0) — `CabinNumRel` previously broke XGBoost.

## Run

```powershell
cd competitions\spaceship-titanic
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()

# Fast CatBoost (checkpointed)
..\..\.venv\Scripts\python -m src.train_fast

# Cat+LGB+XGB blend (best public so far)
..\..\.venv\Scripts\python -m src.train_blend

# Earlier ensembles
..\..\.venv\Scripts\python -m src.train
..\..\.venv\Scripts\python -m src.train_v2

# Submit latest submissions/submission.csv
..\..\.venv\Scripts\python -m src.submit
```

Or run `run_fast.bat` for a logged CatBoost-only train.

## Layout

- `src/features.py` — shared FE (no target leakage)
- `src/train_fast.py` — checkpointed CatBoost CPU trainer
- `src/train_blend.py` — Cat+LGB+XGB OOF blend
- `src/train_v2.py` / `src/train_top.py` — heavier multi-seed stacks
- `data/` — competition CSVs
- `submissions/` — prediction CSVs
- `models/` — OOF metas / checkpoints
