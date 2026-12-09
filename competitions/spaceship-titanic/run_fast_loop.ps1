# Resume-safe CatBoost multi-seed loop. Survives process kills via fast_ckpt.npz.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$py = Join-Path $root "..\..\.venv\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:NUMEXPR_NUM_THREADS = "4"
$env:SPACESHIP_FOLDS = "5"
$env:SPACESHIP_SEEDS = "42,7,2024"
$env:SPACESHIP_THREADS = "4"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()
$log = Join-Path $root "models\train_fast_loop.log"

# Never kill train_v3 / other CPU ensembles — that caused exit 4294967295 loops.
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'train_top|cpu_stack' -and $_.CommandLine -notmatch 'train_v3|train_fast' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

for ($i = 1; $i -le 20; $i++) {
  "$(Get-Date -Format o) === pass $i ===" | Tee-Object -FilePath $log -Append
  & $py -u -m src.train_fast 2>&1 | Tee-Object -FilePath $log -Append
  $code = $LASTEXITCODE
  "pass_exit=$code" | Tee-Object -FilePath $log -Append
  if (Test-Path (Join-Path $root "models\meta_fast.json")) {
    $meta = Get-Content (Join-Path $root "models\meta_fast.json") -Raw
    if ($meta -match '"oof_acc"') {
      "COMPLETE meta_fast.json" | Tee-Object -FilePath $log -Append
      break
    }
  }
  Start-Sleep -Seconds 2
}

if (Test-Path (Join-Path $root "submissions\submission_fast.csv")) {
  & $py -c @"
import json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
meta=json.loads(Path('models/meta_fast.json').read_text())
oof=meta.get('oof_acc',0)
msg=f\"fast FE65 {meta.get('seeds')}fold{meta.get('folds')} OOF{oof:.5f}\"
print(meta)
api=KaggleApi(); api.authenticate()
api.competition_submit('submissions/submission_fast.csv', msg, 'spaceship-titanic')
print('submitted', msg)
"@ 2>&1 | Tee-Object -FilePath $log -Append
}
