# ClimX Main Track — Status

## Leaderboard
- Sample climatology submitted: **−0.56537** (matches official climatology baseline)
- Daily submission limit: **1/day** (next slot ~18h from first submit)
- Public top ≈ **+0.12** nNSE

## What works
- Joined competition; Kaggle lite (~730MB) downloaded
- Official ClimX repo cloned under `repo/ClimX`
- Rules-compliant path: daily fields → official indices (no index-level blending)
- Notebooks pushed to Kaggle (2026-12-16):
  - https://www.kaggle.com/code/akhilchintu987/climx-full-res-delta-mapping-baseline
  - https://www.kaggle.com/code/akhilchintu987/climx-native-gmst-analog-emulator

## In progress
- Full-res **delta-mapping** baseline (`src/delta_map_fullres.py`, from public LB ~0.03 notebook)
  - Downloads ~32GB `hist_train_1932_2014` from Hugging Face
  - Builds full-res weather cache + 54-member ensemble for SSP2-4.5
  - Log: `logs/delta_map_fullres.log`
  - Output target: `submissions/submission.parquet` → rename/submit after UTC reset

## Next submit plan
1. Wait for delta-map job to finish
2. Submit `submissions/submission.parquet` after allowance resets
3. If score ~0.03, iterate toward analog / stronger pattern (public notebooks hit ~0.10)

## Do not
- Upsample lite indices alone (destroys per-cell climatology → ~−0.46)
- Blend or bias-correct index maps (rules violation)
