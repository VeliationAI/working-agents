# EDA Summary — Novartis Breast Cancer Progression Prediction

Generated reproducibly by `src/run_eda.py`. All figures live under `reports/eda/`.

## 1. Dataset Inventory & Landmark Integrity
- **`train.csv`**: **1,146 patients × 295 columns** (29 core baseline + 263 sparse MedDRA/ATC + `USUBJID`, `PROGRESS`, `PROGRESSDAY`). Duplicate `USUBJID`: **0**.
- **`STUDYTYPE`**: **100% `STUDYTYPE=2` (registry)** in train; placeholder `test.csv` has **6 rows** (3 `STUDYTYPE=1`, 3 `STUDYTYPE=2`). Hidden test is ~920 patients (~346 `S1`, ~574 `S2`).
- **Post-landmark rows (`day > 99`)**: **0** across all 8 sub-tables (strict Day-99 landmark enforced).
- **No lab tables**: only `VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR`.

| Table | Rows | Cols | Unique Pts | Coverage | Med Rows/Pt* | Max Rows/Pt | Exact Dups | Orphans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VS` | 4,632 | 7 | 1,120 | 97.7% | 4 | 8 | 0 | 0 |
| `ECOG` | 4,311 | 3 | 1,041 | 90.8% | 4 | 8 | 0 | 0 |
| `ECG` | 2,324 | 9 | 930 | 81.2% | 2 | 8 | 0 | 0 |
| `QS1` | 1,336 | 5 | 889 | 77.6% | 1 | 3 | 0 | 0 |
| `QS2` | 1,335 | 4 | 887 | 77.4% | 1 | 3 | 0 | 0 |
| `PriorMED` | 1,180 | 7 | 622 | 54.3% | 2 | 6 | 0 | 0 |
| `PriorRAD` | 738 | 5 | 600 | 52.4% | 1 | 4 | 0 | 0 |
| `PriorSUR` | 909 | 3 | 725 | 63.3% | 1 | 4 | 0 | 0 |

*Among patients present in the table.

## 2. Survival & Censoring (`01_survival_overview.png`)
- **Events / Censored**: **606 progressed (52.88%)**, **540 censored (47.12%)**.
- **Observed `PROGRESSDAY`**: range **100–2515 days**, overall median **772d** (events **554d**, censored **1424d**).
- **Kaplan–Meier median PFS**: **1108 days (36.4 mo)**; **reverse-KM median follow-up**: **1573 days (51.7 mo)**.
- **Milestone PFS**: 1y **82.0%** · 2y **63.3%** · 3y **50.2%** · 5y **36.5%**.
- **Early censoring (`PROGRESS=0`, `t < 180d`)**: **45** patients; **early progressions (`t <= 365d`)**: **196** patients.

## 3. Missingness & Data Quality Anomalies (`02_missingness_and_tables.png`)
- **Zero/constant train columns**: **60** all-zero (after `fillna(0)`), **58** constant (incl. NaN). **4 columns are all-zero in train yet non-zero in placeholder test**: `SAEHLG_10`, `CMATC_2`, `CMATC_3`, `THERAPY5` — guard against unseen levels / zero-variance division.
- **`STAGEINITDAY` missingness**: **0** NaN in train, **1/6** NaN in placeholder test — **must impute safely at inference**.
- **Structural NaNs in sparse MedDRA groups**: `SAESOC_` is **100.0% NaN** when `SAECOUNT==0` vs **8.7%** when `>0`; `CTCSOC_` is **100.0%** vs **0.0%**; `MHSOC_` is **100.0%** vs **0.0%**. Treat `SAESOC/SAEHLG/CTCSOC/CTCHLG/MHSOC/MHHLG` NaNs as structural 0s, not missingness.
- **Core baseline missingness (>0%)**: `AEACNRIB` 54.2%, `RECSTATUS1` 11.9%, `RECSTATUS2` 8.1%, `RECSTATUS3` 7.8%, `HISTGRAD` 7.5%, `STAGEINIT` 4.7%, `MENOSTAT` 1.0%, `STAGEBSL` 0.9%, `META` 0.7%, `LOC` 0.3%.
- **Rare core binary columns (`minority <= 40` pts)** — vulnerable to blind quantile/z-clipping: `METALOC3` (pos=12, neg=1134, 1.05%), `THERAPY4` (pos=15, neg=1131, 1.31%), `RECSTATUS3` (pos=1040, neg=16, 1.40%), `META` (pos=1116, neg=22, 1.92%), `RECSTATUS1` (pos=30, neg=980, 2.62%).
- **ECG physiological outliers** (unit/decimal/artifact errors — require continuous-only clipping/winsorization): QTCFTIME > 550: **9**, QTCFTIME max: **952.9**, QRSINTERV < 40 or > 200: **13**, PRINTERV > 300: **8**, RRINTERV < 300 or > 1500: **9**.
- **Prior-therapy dates**: `PriorMED` end < start: **6**; `PriorRAD` end < start: **2**. Rows extending into Day 1–99: `PriorMED` end>0 = **14**, `PriorRAD` start>0 = **6**, end>0 = **25**.
- **Same-day duplicate rows (on-study)**: `VS`=0 rows (0 pts), `ECOG`=1 rows (1 pts), `ECG`=13 rows (13 pts), `QS1`=0 rows (0 pts), `QS2`=0 rows (0 pts) (RCTs frequently record triplicate ECGs, so same-day deduplication is essential).
- **Placeholder test quirk**: `RECSTATUS3==0` in **5/6** placeholder rows vs **16** (`==1` in 1040) in train — synthetic placeholder artifact, do not assume `RECSTATUS3` flipped in hidden test.

## 4. Top Univariate Predictors (`03_univariate_cindex.png`)
| Rank | Feature | C-index | Direction | Non-null % |
|---:|---|---:|---|---:|
| 1 | `METALOC4` | **0.5666** | Risk (↑ worse) | 100.0% |
| 2 | `*n_PriorMED` | **0.5561** | Risk (↑ worse) | 100.0% |
| 3 | `AGEGROUP` | **0.4464** | Protective (↑ better) | 100.0% |
| 4 | `*ECG_RR_mean` | **0.4553** | Protective (↑ better) | 60.4% |
| 5 | `*ECOG_max` | **0.5402** | Risk (↑ worse) | 90.8% |
| 6 | `*ECOG_last` | **0.5395** | Risk (↑ worse) | 90.8% |
| 7 | `HISTGRAD` | **0.5346** | Risk (↑ worse) | 92.5% |
| 8 | `*QS1_SCORE2_last` | **0.4679** | Protective (↑ better) | 77.6% |
| 9 | `*n_meta_sites` | **0.5319** | Risk (↑ worse) | 100.0% |
| 10 | `CMATC_37` | **0.5305** | Risk (↑ worse) | 100.0% |
| 11 | `*histgrad_ge3` | **0.5301** | Risk (↑ worse) | 100.0% |
| 12 | `*n_PriorRAD` | **0.5296** | Risk (↑ worse) | 100.0% |
| 13 | `CMATC_57` | **0.5286** | Risk (↑ worse) | 100.0% |
| 14 | `*QS1_SCORE1_last` | **0.4721** | Protective (↑ better) | 76.5% |
| 15 | `*QS1_SCORE3_last` | **0.5278** | Risk (↑ worse) | 77.5% |
| 16 | `THERAPY2` | **0.4742** | Protective (↑ better) | 100.0% |
| 17 | `CMATC_59` | **0.5250** | Risk (↑ worse) | 100.0% |
| 18 | `*QS2_SCORE4_last` | **0.5246** | Risk (↑ worse) | 77.4% |

## 5. Recording-Intensity & `STUDYTYPE=1` Shift (`04_study_shift_and_recording.png`)
- **Complete 5/5 on-study modalities**: **680/1146 (59.3%)** of train patients.
- **No `STUDYID` column** in train; proxy shift via subgroup stratification and recording-intensity correlations:

| Count / Intensity Feature | Progression C | Censoring C | Spearman(E) | Spearman(T) |
|---|---:|---:|---:|---:|
| `SAECOUNT` | 0.5151 | 0.5686 | -0.029 | -0.164 |
| `CTCCOUNT` | 0.5079 | 0.5250 | +0.010 | -0.051 |
| `MHCOUNT` | 0.4934 | 0.5320 | -0.025 | -0.021 |
| `CMCOUNT` | 0.5222 | 0.5278 | +0.050 | -0.073 |
| `n_VS` | 0.5089 | 0.4495 | +0.056 | +0.036 |
| `n_ECOG` | 0.4948 | 0.4565 | +0.039 | +0.057 |
| `n_ECG` | 0.5139 | 0.4688 | +0.052 | +0.006 |
| `n_QS1` | 0.4930 | 0.4389 | +0.048 | +0.084 |
| `n_QS2` | 0.4933 | 0.4407 | +0.049 | +0.081 |
| `n_PriorMED` | 0.5561 | 0.4751 | +0.116 | -0.089 |
| `n_PriorRAD` | 0.5296 | 0.4730 | +0.054 | -0.032 |
| `n_PriorSUR` | 0.5192 | 0.4855 | +0.021 | -0.025 |
| `n_modalities` | 0.5005 | 0.4651 | +0.027 | +0.041 |

## 6. Longitudinal Window & Trajectory Insights (`05_longitudinal_coverage.png`)
- Clear **28-day treatment cycle cadence** in `VS`, `ECOG`, and `ECG` (Days 0, 14/15, 28, 56, 84); `QS1`/`QS2` are mostly baseline + Day ~84–99 (median 1 row/patient).
- Early progressors (`<= 1y`) show visibly worse on-treatment **weight loss** and **higher/worsening ECOG** within Days 0–99 compared to durable responders (`> 3y`).

## 7. Modeling Implications (Grounded in EDA)
1. **Protect rare binary flags during scaling**: `METALOC3` (1.0%), `THERAPY4` (1.3%), `RECSTATUS3=0` (1.4%), `META=0` (1.9%), `RECSTATUS1=1` (2.6%) — clip continuous columns only (already validated in V5 `cont_only_clip`).
2. **Winsorize continuous ECG/vital outliers** (`QTCFTIME` max `952.9`, `QRSINTERV` `7–456`, `PRINTERV` max `882`) and **deduplicate same-day measurements** to survive triplicate RCT ECGs.
3. **Treat `SAE/CTC/MH` MedDRA NaNs as 0**, never drop patients with missing counts, and **ablate raw visit/MedDRA counts** on the `STUDYTYPE=1` head where protocol-driven recording intensity differs sharply from registry care.
4. **Impute all baseline columns** including `STAGEINITDAY` (0 NaN in train, NaN in placeholder test) and **handle zero-variance train columns** (`THERAPY5`, `CMATC_2/3`, `SAEHLG_10`) cleanly.
5. **Leverage on-treatment longitudinal trajectories** (weight % change, ECOG last/max, heart rate/RR, QoL scores) — some of the strongest univariate signals exceed single baseline columns.
