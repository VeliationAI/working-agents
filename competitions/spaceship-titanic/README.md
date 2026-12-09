# Spaceship Titanic

Kaggle: [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)

Binary classification: predict `Transported`. Metric: **accuracy**.

## Best scores (this repo)

| Run | OOF | Public LB | Notes |
|-----|-----|-----------|-------|
| blend cat/lgb/xgb FE52 | 0.81491 | **0.80780** | current best public |
| **v3** soft-vote (LGB Optuna + Cat CPU + XGB) | **0.81859** | **0.80757** | 5-fold × 3-seed, fine soft-vote |
| fast CatBoost | 0.81916 | 0.80734 | 5-fold seed 42 |
| **v2** seed-avg blend | 0.81905 | 0.80570 | 7-fold × 3-seed (prior trusted) |
| v1 blend | ~0.816 | 0.80149 | 5-fold LGB+XGB+Cat |

Public LB is noisy (~0.01 CV–LB gap). Strong FE+GBDT usually lands **~0.80–0.81**; boards near 0.83–0.98 are often public overfitting. Trust CV, submit 1–2 strong runs/day.

Gap to typical top-1 (~0.81–0.816+): about **+0.002–0.008** public from 0.8078 — often not recoverable with more GBDT tuning alone on this playground set.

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

# recommended: Optuna LGBM + CatBoost CPU + soft-vote (writes submissions/submission_v3.csv)
& $py -u -m src.train_v3

# prior strong seed-averaged blend (LB 0.80570)
& $py -m src.train_v2

# submit
& $py -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.competition_submit('submissions/submission_v3.csv', 'v3 soft-vote', 'spaceship-titanic')"
```

Fold checkpoints resume after kills: `models/v3_ckpt.npz`. Optuna LGBM study: `models/optuna/lgb_v3.db`.

## Layout

- `src/features.py` — shared FE
- `src/train_v3.py` / `src/ensemble_v3.py` — v3 CPU ensemble
- `src/train_v2.py` — successful 0.80570 baseline
- `data/` · `submissions/` · `models/`
