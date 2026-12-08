# Spaceship Titanic

Kaggle: [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)

Binary classification: predict `Transported`. Metric: **accuracy**.

## Approach

1. Cabin / PassengerId / Name decomposition + spend & group aggregates
2. 5-fold CV ensemble: **LightGBM + XGBoost + CatBoost**
3. OOF-tuned blend weights + decision threshold

Competitive public LB for strong FE+GBDT is typically **~0.80–0.81**. Top public scores often overfit the public set; trust CV.

## Run

```powershell
cd competitions\spaceship-titanic
..\..\.venv\Scripts\python -m src.train
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
..\..\.venv\Scripts\python -m src.submit
```
