# Spaceship Titanic

Kaggle: [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)

Binary classification: predict `Transported`. Metric: **accuracy**.

## Best scores (this repo)

| Run | OOF | Public LB | Notes |
|-----|-----|-----------|-------|
| **msblend** FE52 3-seed | 0.81617 | **0.80851** | Cat/LGB/XGB 0.7/0.2/0.1 — **best public** |
| ens4 vote | — | 0.80804 | blend+v3+msblend+priormix |
| blend cat/lgb/xgb FE52 | 0.81491 | 0.80780 | single-seed |
| **v3** soft-vote | 0.81859 | 0.80757 | Optuna LGBM-heavy |
| fast CatBoost FE52 | 0.81916 | 0.80734 | 5-fold seed 42 |
| FE65 CatBoost 3-seed | 0.81870 | 0.80570 | missingness FE hurt LB |
| group-fix | — | 0.77905 | do not use |

Public LB is noisy (~0.01 CV–LB gap). Honest scores sit **~0.80–0.816**; ~0.98 boards are usually leakage. Trust CV, submit sparingly.

Gap to typical top (~0.81–0.816): about **+0.002–0.007** from 0.80851.

## Approach

1. Cabin / PassengerId / Name decomposition + spend & group aggregates (no target leakage)
2. Soft CryoSleep imputation (group consensus before spend heuristic)
3. Ensembles — **always CatBoost `task_type=CPU`** (GPU CatBoost OOM-kills on RTX 4050, exit `4294967295`)
4. Optuna-tuned LightGBM (5-fold accuracy) + fixed strong CatBoost CPU + XGB
5. Soft-vote / Ridge / LogReg on OOF probs + threshold sweep

## Run

```powershell
cd competitions\spaceship-titanic
$py = "..\..\.venv\Scripts\python.exe"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
$env:OMP_NUM_THREADS = "4"
$env:SPACESHIP_THREADS = "4"
$env:CUDA_VISIBLE_DEVICES = ""

# best public so far
& $py -u -m src.train_msblend

# Optuna LGBM + CatBoost CPU soft-vote
& $py -u -m src.train_v3

# submit
& $py -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.competition_submit('submissions/submission_v3.csv', 'v3 soft-vote', 'spaceship-titanic')"
```

Fold checkpoints resume after kills: `models/v3_ckpt.npz`. Optuna LGBM study: `models/optuna/lgb_v3.db`.

## Layout

- `src/features.py` — shared FE
- `src/train_v3.py` / `src/ensemble_v3.py` — v3 CPU ensemble
- `src/train_v2.py` — successful 0.80570 baseline
- `data/` · `submissions/` · `models/`
