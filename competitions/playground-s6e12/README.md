# Playground Series S6E12 — Predicting Employee Attrition

Kaggle: [playground-series-s6e12](https://www.kaggle.com/competitions/playground-series-s6e12)

Predict attrition **probability** (`Yes`). Metric: **ROC AUC**.

## Approach

1. Light non-leaky FE (tenure/income/burnout interactions)
2. Shallow LightGBM + XGBoost + CatBoost (low LR / constrained leaves)
3. OOF AUC-tuned probability blend
4. Drop `id` (row index noise)

## Run

```powershell
cd competitions\playground-s6e12
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
$env:S6E12_THREADS = "6"
..\..\.venv\Scripts\python -u -m src.train
..\..\.venv\Scripts\python -m src.submit --message "v1 shallow LGB+XGB+Cat"
```
