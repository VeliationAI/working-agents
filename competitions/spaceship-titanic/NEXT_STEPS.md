# Spaceship Titanic — overnight next steps

**Current best public LB: `0.80570`** (v2 seed-avg, 7-fold × 3-seed).  
On disk: `submissions/submission_v2.csv` · OOF ≈ `0.81905` · meta: `models/meta_v2.json`.

Goal: push past **0.80570** toward **~0.81** with **one** CPU process (CatBoost Optuna).  
Do **not** start `train_top` / `train_push` / multi-fold GPU / parallel agents — they have been killing each other’s Python trains (`exit 4294967295`).

---

## Overnight A (safer): `train_light` — start here

Single seed, Optuna CatBoost CPU (20 trials) + 5-fold Cat+LGBM. Lower kill risk on 16GB RAM.

```powershell
# Close other agents / stop any competing python trains first.
cd c:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic

$py = "..\..\.venv\Scripts\python.exe"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
$env:CUDA_VISIBLE_DEVICES = ""   # belt-and-suspenders: no GPU

# One process only — leave this window alone
& $py -u -m src.train_light 2>&1 | Tee-Object -FilePath logs\train_light_overnight.log
```

Outputs: `submissions/submission_light.csv`, `models/meta_light.json`, `logs/train_light.log`.

### After light finishes

```powershell
Get-Content models\meta_light.json
& $py -c @"
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
api.competition_submit(
    'submissions/submission_light.csv',
    'light Optuna CatBoost-CPU',
    'spaceship-titanic',
)
"@
```

Submit only if OOF looks competitive vs v2 (~0.819). If OOF is clearly worse, skip submit and keep LB baseline.

---

## Overnight B (heavier): `train_v3` — only if A finished clean

Optuna CatBoost + LGBM (28+28 trials), then 5-fold × 3-seed stack. Longer; more memory.

```powershell
cd c:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic
$py = "..\..\.venv\Scripts\python.exe"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
$env:CUDA_VISIBLE_DEVICES = ""

& $py -u -m src.train_v3 2>&1 | Tee-Object -FilePath train_v3_overnight.log
```

Then inspect `models/meta_v3.json` (`submit_ok` if OOF ≥ 0.818) and submit `submissions/submission_v3.csv` the same way.

---

## Optional C (only after a good v3 / light): pseudo-label

Still **one** process, CPU only:

```powershell
& $py -u -m src.train_pseudo 2>&1 | Tee-Object -FilePath train_pseudo_overnight.log
```

---

## Hard rules for this machine

| Do | Don’t |
|----|--------|
| One `python -m src.train_*` at a time | Parallel agents / Temp / multi-window trains |
| CatBoost `task_type=CPU` (forced in code) | CatBoost GPU / XGB CUDA / shared VRAM |
| Trust OOF + public LB gap | Chase 0.83+ public-only scores |
| Prefer `train_light` then `train_v3` | `train_top` / `train_push` overnight |

Check recent scores anytime:

```powershell
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
& $py -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate();
[print(s.to_dict().get('publicScore'), '|', s.to_dict().get('description'), '|', s.to_dict().get('date')) for s in list(api.competition_submissions('spaceship-titanic'))[:10]]"
```
