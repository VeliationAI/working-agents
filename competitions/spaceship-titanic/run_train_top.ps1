$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:SPACESHIP_USE_MLP = "0"
$env:CUDA_VISIBLE_DEVICES = ""
$env:KAGGLE_API_TOKEN = (Get-Content -Raw "$env:USERPROFILE\.kaggle\access_token").Trim()
Set-Location "c:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic"
& "c:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\.venv\Scripts\python.exe" -u -m src.train_top
exit $LASTEXITCODE
