# Spaceship Titanic

Kaggle: [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)

Binary classification: predict `Transported`. Metric: **accuracy**.

## Best score (this repo)

| Version | OOF | Public LB | Notes |
|---------|-----|-----------|-------|
| **fast CatBoost** | **0.81916** | **0.80734** | 5-fold, seed 42, 52 FE, string cats |
| v2 seed-avg blend | 0.81905 | 0.80570 | 7-fold x 3 seeds LGB+XGB+Cat |
| v1 blend | 0.81629 | 0.80149 | 5-fold LGB+XGB+Cat |

Public LB is noisy; competitive public scores often sit ~0.81-0.816+. Trust CV, then submit sparingly.

## Approach

1. Cabin / PassengerId / Name decomposition + spend and group aggregates (CabinNum, spend shares, deck-relative features)
2. CatBoost-heavy CV with OOF-tuned blend weights + threshold
3. Do **not** use CatBoost `task_type=GPU` on RTX 4050 6GB — it hard-crashes. Prefer CPU CatBoost; optional Torch MLP / XGB CUDA if VRAM is free.

## Run

```powershell
cd competitions\spaceship-titanic
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()

# Fast CatBoost (recommended; checkpoints under models/)
..\..\.venv\Scripts\python -m src.train_fast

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
- `src/train_v2.py` / `src/train_top.py` — heavier multi-model stacks
- `data/` — competition CSVs
- `submissions/` — prediction CSVs
- `models/` — OOF metas / checkpoints
