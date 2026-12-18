# Spaceship Titanic — STATUS

**Competition:** [spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)  
**Metric:** Accuracy (`Transported`, boolean `True`/`False`)  
**Deadline:** Getting Started (rolling)

**Best public LB:** **0.80851** (`submission_msblend.csv`, FE52 3-seed Cat/LGB/XGB `0.7/0.2/0.1`)  
**Best honest local CV:** **0.81928** SKF `acc@0.5` (`0.82009` tuned, AUC `0.90945`, LL `0.37155`) / **0.81652** SGKF `acc@0.5` (AUC `0.90821`, LL `0.37351`) — `eda_v2` (2×5-fold CatBoost+LGBM+XGB+LogReg)

## Runs

| Run | Split | `acc@0.5` | `acc_best` | AUC | LogLoss | Public LB | Ref / Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **msblend FE52 3-seed** | SKF | 0.81433 | 0.81502 (0.81617 3s) | 0.90608 | 0.37836 | **0.80851** | **Best public** (prior #498 / 2,377) |
| ens4 vote | — | — | — | — | — | 0.80804 | blend+v3+msblend+priormix |
| **EDA-v2 SGKF blend** (`submission_eda_v2.csv`) | SGKF (2×5) | **0.81652** | 0.81744 | **0.90821** | **0.37351** | **0.80780** | Ref `60077404`. Fixed Cabin/Cryo deterministic imputation; `thr=0.500`, pos rate `0.5209`, 149 diffs vs `msblend`. |
| EDA-v2 SKF blend (same model, 2×5) | SKF (2×5) | **0.81928** | **0.82009** | **0.90945** | **0.37155** | — | `+0.00495` `acc@0.5` & `-0.00681` LL vs `msblend` |
| EDA-v2 SKF+SGKF avg | both | 0.81824 | 0.81962 | 0.90928 | 0.37158 | — | |
| EDA-v2 SGKF + msblend (`0.747/0.253`) | mix | 0.81778 | 0.81893 | 0.90850 | 0.37299 | — | Saved `models/pred_eda_v2_msmix.npy` (ready next candidate) |
| blend cat/lgb/xgb FE52 | SKF | — | 0.81491 | — | — | 0.80780 | single-seed |
| v3 soft-vote | SKF | 0.81537 | 0.81790 (0.81859) | 0.90705 | 0.37346 | 0.80757 | Optuna LGBM-heavy |
| fast CatBoost FE52 | SKF | — | 0.81916 | — | — | 0.80734 | 5-fold seed 42 |

## EDA Findings (2026-12-18)

Artifacts: `reports/eda_summary.md` and `reports/eda/*.png` (3 plots).

- **Train/test split:** `0` shared `GGGG` groups between train (`8,693`) and test (`4,277`), confirming `StratifiedGroupKFold` grouped by `Group` matches the true test split.
- **100%-exact deterministic rules verified (`n=12,970`):**
  - `CryoSleep == True` → all 5 spends = 0 (`0/4,581` violations)
  - `TotalSpend > 0` → `CryoSleep == False` (`100.00%`, `7,339` rows)
  - `Age <= 12` → all 5 spends = 0 (`0/1,157`) and `VIP == False` (`0/1,157`)
  - `HomePlanet == Earth` → `VIP == False` (`0` violations)
  - `Deck ∈ {A,B,C,T}` → `Europa` (`2,561/2,561`); `Deck == G` → `Earth` (`3,700/3,700`)
  - `Group → HomePlanet` (`100.00%`), `Group → Side` (`100.00%`), `Surname → HomePlanet` (`100.00%`)
  - Note: `Group → Deck` is `67.46%` (identical to `Group → Cabin`), `Group → CryoSleep` is `40.67%`.
- **4 bugs fixed vs prior `src/features.py`:**
  1. Prior code replaced missing `Cabin` with `"Unknown/-1/Unknown"` *before* `_impute`, blocking all `Group` imputation for `Deck`/`Side`/`CabinNum`.
  2. Prior code filled `CryoSleep` from `Group` *before* enforcing `TotalSpend > 0 → False`.
  3. Missing `Age <= 12`, `Deck → HomePlanet`, and `Surname → HomePlanet` exact rules were added (`1,590` missing values recovered deterministically).
  4. Left unresolved `CryoSleep` (e.g., zero-spend children/adults) as `Unknown`/`NaN` for GBDTs instead of forcing `True`.

## Next Steps

1. Test `models/pred_eda_v2_msmix.npy` (74.7% `eda_v2` SGKF + 25.3% `msblend`, `acc@0.5=0.81778`, `LL=0.37299`) and/or a slightly centered threshold (`~0.51`, bringing test positive rate from `0.5209` closer to train `0.5036`).
2. Extend `train_eda_v2.py` to 5 seeds × 5 folds when CPU is idle (always `task_type=CPU`, thread-capped to 4, one training run at a time).
