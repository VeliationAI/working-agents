# Spaceship Titanic — continue here

**Best public LB: `0.80780`** (blend cat/lgb/xgb FE52).  
Also: fast CatBoost `0.80734` (OOF 0.81916), v2 `0.80570` (OOF 0.81905).

**Hard group-fix hurt** (`0.77905`) — do not re-apply.

## Reality check on “0.98”

Legitimate public scores for this playground sit around **~0.81–0.816**. Scores near **0.98 / 1.00** on the public board are typically leakage or overfit artifacts, not a reproducible modeling target. We push for **0.81+** with CV-trusted ensembles.

## Active push

Multi-seed blend of the LB-winning recipe + missingness FE:

```powershell
cd c:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic
$env:CUDA_VISIBLE_DEVICES = ""
$env:SPACESHIP_FOLDS = "5"
$env:SPACESHIP_SEEDS = "42,7,2024"
$env:SPACESHIP_THREADS = "4"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
..\..\.venv\Scripts\python -u -m src.train_msblend 2>&1 | Tee-Object models\train_msblend_console.log
```

Outputs: `submissions/submission_msblend.csv`, `models/meta_msblend.json`, checkpoint `models/msblend_ckpt.npz`.

### After it finishes

```powershell
Get-Content models\meta_msblend.json
# Submit if OOF >= ~0.814 (same ballpark as blend) — daily submissions are limited
..\..\.venv\Scripts\python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.competition_submit('submissions/submission_msblend.csv','msblend 3seed FE65','spaceship-titanic')"
```

## Hard rules

| Do | Don’t |
|----|--------|
| One `python -m src.train_*` at a time | Parallel agents / GPU CatBoost |
| CatBoost `task_type=CPU` | CatBoost GPU on RTX 4050 6GB |
| Trust OOF + careful submits | Chase 0.98 public-only |
| Prefer `train_msblend` / `train_blend` | Hard group majority postprocess |

## Score check

```powershell
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
..\..\.venv\Scripts\python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate();
[print(s.to_dict().get('publicScore'), '|', s.to_dict().get('description')) for s in list(api.competition_submissions('spaceship-titanic'))[:10]]"
```
