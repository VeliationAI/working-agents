# Spaceship Titanic

Kaggle: [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)

Binary classification: predict `Transported`. Metric: **accuracy**.

## Approach

1. Cabin / PassengerId / Name decomposition + spend & group aggregates (no target leakage)
2. Soft CryoSleep imputation (group consensus before spend heuristic)
3. Ensembles (all **CatBoost CPU** — GPU CatBoost OOM-kills on RTX 4050 laptop, exit `4294967295`):
   - **v1** (`src.train`): 5-fold LightGBM + XGBoost + CatBoost
   - **v2** (`src.train_v2`): 7-fold × 3-seed CatBoost-heavy blend + threshold
   - **v3** (`src.train_v3`): Optuna-tuned CatBoost CPU + LGBM + XGB, OOF logistic stack / blend + threshold
   - **top** (`src.train_top`): CPU GBDT + optional low-VRAM Torch MLP, fold-safe TE, OOF stack
4. OOF-tuned blend/stack weights + decision threshold

Public LB for strong FE+GBDT is typically **~0.80–0.81**. Extreme public scores (0.83–0.96) usually overfit the public set — trust CV.

## Scores (this repo)

| Run | OOF | Public LB | Δ vs v1 | Notes |
|-----|-----|-----------|---------|-------|
| v1 | ~0.816 | **0.80149** | — | 5-fold equalish blend |
| v2 | **0.81905** | **0.80570** | **+0.00421** | 7-fold × 3-seed (submitted) |
| light | _(overnight)_ | _(pending)_ | — | Safer Optuna CatBoost CPU, single-seed — see `NEXT_STEPS.md` |
| v3 | _(overnight)_ | _(pending)_ | — | Heavier Optuna + multi-seed stack — after light |
| top / push | — | — | — | Do **not** run in parallel; GPU paths kill trains (`4294967295`) |

Overnight single-process commands: **[`NEXT_STEPS.md`](NEXT_STEPS.md)**.

## Run

```powershell
cd competitions\spaceship-titanic
$py = "..\..\.venv\Scripts\python.exe"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()

# baseline
& $py -m src.train

# successful seed-averaged blend (LB 0.80570)
& $py -m src.train_v2

# safer overnight Optuna CatBoost CPU (single process)
& $py -m src.train_light

# heavier Optuna CatBoost CPU + OOF stack (one process; after light)
& $py -m src.train_v3
```


Submit a specific file:

```powershell
& $py -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.competition_submit('submissions/submission_v2.csv', 'v2 cat-heavy OOF0.819', 'spaceship-titanic')"
```
