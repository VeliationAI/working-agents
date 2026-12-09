# Spaceship Titanic — continue here

**Best public LB: `0.80851`** (`submission_msblend.csv` — FE52 Cat+LGB+XGB, 5-fold × 3-seed).  
Previous best: blend single-seed `0.80780`. Ensemble-of-subs `0.80804`.

## Reality check on “0.98”

Honest public scores for this playground sit around **~0.81–0.816**. Boards near **0.98/1.00** are usually leakage/overfit, not a reproducible modeling target. Goal here: **0.81+**.

## What worked

| Submission | Public | Notes |
|---|---:|---|
| **msblend 3-seed FE52** | **0.80851** | Cat 0.7 / LGB 0.2 / XGB 0.1, thr 0.495 |
| ens4 vote | 0.80804 | blend+v3+msblend+priormix |
| single-seed blend | 0.80780 | prior best |
| v3 soft-vote | 0.80757 | Optuna LGBM-heavy |
| FE65 CatBoost 3-seed | 0.80570 | missingness FE hurt LB |
| hard group-fix | 0.77905 | do not use |

## Machine rules (critical)

Parallel agents were killing each other’s trains (`exit -1` / `4294967295`). Competing scripts `resume_v3.ps1` / `run_v3_guarded.ps1` / `run_v3_chunks.ps1` were **renamed to `*.disabled`** because they killed `train_fast`.

- **One** `python -m src.train_*` at a time
- CatBoost `task_type=CPU` only
- Write `models/TRAIN_LOCK.txt` while training

## Next pushes toward 0.81

```powershell
cd c:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic
$env:CUDA_VISIBLE_DEVICES = ""
$env:SPACESHIP_MISS_FE = "0"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()

# A) More seeds on winning recipe (slow, checkpointed)
$env:SPACESHIP_SEEDS = "42,7,2024,1337,99"
..\..\.venv\Scripts\python -u -m src.train_msblend

# B) Pseudo-label (after a strong sub)
..\..\.venv\Scripts\python -u -m src.train_pseudo
```

Submit only if public looks competitive and you have daily quota left.

## Score check

```powershell
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
..\..\.venv\Scripts\python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate();
[print(s.to_dict().get('publicScore'), '|', s.to_dict().get('description')) for s in list(api.competition_submissions('spaceship-titanic'))[:10]]"
```
