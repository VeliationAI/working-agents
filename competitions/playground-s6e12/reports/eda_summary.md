# Playground Series S6E12 — EDA Summary

## 1. Dataset Overview & Target
- **Shape:** `train.csv` = **699,689 × 29** (27 features + `id` + `attrition`), `test.csv` = **299,867 × 28**.
- **Original dataset:** `data/original_2026/employee_attrition_hr_2026.csv` = **5,000 × 29** (exact same 27 features; `employee_id` instead of `id`).
- **Target (`attrition`):** **124,487** `Yes` (**17.792%**) vs **575,202** `No` (**82.208%**). Original dataset positive rate = **17.900%** (closely matched).
- **Missing values:** **0** across train, test, and `orig_2026`.
- **Feature taxonomy:** 7 categorical (`str`/`bool`), 4 low-cardinality numeric (`≤15` unique), 15 mid-cardinality discrete numeric (`16–500` unique), 1 high-cardinality numeric (`monthly_income`, 5446 unique).

## 2. Cardinality, Discreteness & Vocabulary Overlap
- **Almost every numeric feature is discrete:** 9 exact integers, 9 exact 1-decimal floats, only 2 finer.
- All 5 survey scores (`manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `perceived_ai_job_risk`) have ~90–91 unique values (0.1 increments from 1.0 to 10.0).
- **Unseen test values:** `monthly_income` has 251 test values unseen in train; all other features combined have 20.
- **Original-dataset vocabulary novelty (train rows absent in `orig_2026`):** `monthly_income` = 1.82%; next highest = total_working_years (0.09%).

## 3. Univariate Predictive Power (Top 10 by 5-Fold OOF-TE AUC)
| Feature | Kind | nunique | Raw AUC (sym) | OOF-TE AUC | Non-mono Δ | Pearson r |
|---|---|---:|---:|---:|---:|---:|
| `engagement_score` | num_mid | 91 | 0.77851 | **0.77828** | -0.00024 | -0.3790 |
| `burnout_score` | num_mid | 91 | 0.77840 | **0.77821** | -0.00019 | +0.3773 |
| `manager_support_score` | num_mid | 91 | 0.71360 | **0.71344** | -0.00016 | -0.2905 |
| `work_life_balance_score` | num_mid | 90 | 0.68122 | **0.68098** | -0.00023 | -0.2502 |
| `overtime_hours_per_week` | num_mid | 320 | 0.66431 | **0.66412** | -0.00019 | +0.2405 |
| `performance_rating` | num_low | 4 | 0.62450 | **0.62371** | -0.00078 | -0.1896 |
| `salary_hike_pct` | num_mid | 218 | 0.62274 | **0.62243** | -0.00031 | -0.1688 |
| `years_since_promotion` | num_mid | 112 | 0.58592 | **0.58944** | +0.00351 | +0.1219 |
| `perceived_ai_job_risk` | num_mid | 91 | 0.57847 | **0.58041** | +0.00194 | +0.1058 |
| `work_mode` | cat | 3 | — | **0.57809** | — | — |

### Largest Non-Monotonic / Staircase Gains (`OOF-TE AUC − Raw |AUC|`)
- `years_since_promotion` (nu=112): raw `0.58592` → OOF-TE `0.58944` (**+0.00351**).
- `commute_minutes` (nu=72): raw `0.57290` → OOF-TE `0.57551` (**+0.00261**).
- `perceived_ai_job_risk` (nu=91): raw `0.57847` → OOF-TE `0.58041` (**+0.00194**).
- `age` (nu=44): raw `0.52486` → OOF-TE `0.52641` (**+0.00155**).
- `years_at_company` (nu=182): raw `0.53412` → OOF-TE `0.53556` (**+0.00145**).
- `total_working_years` (nu=285): raw `0.52550` → OOF-TE `0.52641` (**+0.00091**).

## 4. Pairwise Interactions & Synthetic Artifacts
- **Adversarial validation (train vs test, 3-fold LGB, 300k rows):** AUC = **`0.49946`** → no meaningful train/test distribution shift (max KS across numerics = `0.00267`).
- **ID trend:** `roc_auc(y, id)` = **`0.49942`** (20-quantile attrition rate ranges `17.28%`–`18.07%`) → `id` is pure random noise; exclude.
- **Exact duplicates:** train extra duplicate rows = **0** (0 rows in duplicate groups, **0** with conflicting labels); test extra duplicates = **0**; exact train∩test overlap = **0**; exact train∩orig overlap = **0**.
- **`monthly_income` rounding/boundary artifacts:** `mod 10 == 0` = `8.31%` (expected 10%), `mod 100 == 0` = `0.86%` (expected 1%), `mod 500 == 0` = `0.03%`; pinned at min (`1500`) = `28` rows, at max (`21073`) = `1` rows.

### Domain-Consistency (Synthetic-Impossible) Rows
- `years_at_co_gt_total_working`: **2,065** rows (0.30%), attrition rate = **18.69%** vs `17.79%` otherwise.
- `years_since_promo_gt_years_at_co`: **876** rows (0.13%), attrition rate = **26.60%** vs `17.78%` otherwise.
- `total_working_gt_age_minus_18`: **249** rows (0.04%), attrition rate = **20.88%** vs `17.79%` otherwise.
- `remote_with_commute_gt_0`: **125,003** rows (17.87%), attrition rate = **11.51%** vs `19.16%` otherwise — driven by the **bimodal `commute_minutes` split at ≤12 min**: `Remote` median commute is 4 min (not 0), and true cross-mode mismatches (`commute_minutes <= 12` vs `> 12`) are sharp: `Remote` `11.26%` (n=143,025) vs `23.26%` (n=43); `Hybrid` `9.57%` (n=2,969) vs `17.17%` (n=357,101); `Onsite` `12.99%` (n=1,139) vs `23.86%` (n=195,412).

### Top 8 Pairwise 2D Interaction Uplifts (Joint OOF-TE vs Equal-Weight Additive Logit Sum)
| Pair | Additive AUC | Joint AUC | Uplift (×1e-3) |
|---|---:|---:|---:|
| `engagement_score × performance_rating` | 0.77371 | 0.78009 | **+6.382** |
| `burnout_score × performance_rating` | 0.77907 | 0.78315 | **+4.076** |
| `burnout_score × overtime_hours_per_week` | 0.77123 | 0.77354 | **+2.313** |
| `burnout_score × work_mode` | 0.77771 | 0.77956 | **+1.849** |
| `work_life_balance_score × work_mode` | 0.68746 | 0.68853 | **+1.069** |
| `manager_support_score × performance_rating` | 0.72951 | 0.72989 | **+0.372** |
| `work_mode × commute_minutes` | 0.59555 | 0.59584 | **+0.295** |
| `overtime_hours_per_week × work_mode` | 0.68220 | 0.68225 | **+0.048** |

### Original-2026 Value-Level Attrition Rate Alignment (Top 8 by Pearson r)
- `work_mode` (3 shared vals): r = **+0.9873**.
- `performance_rating` (4 shared vals): r = **+0.9795**.
- `job_level` (5 shared vals): r = **+0.9294**.
- `burnout_score` (74 shared vals): r = **+0.9215**.
- `engagement_score` (75 shared vals): r = **+0.9060**.
- `work_life_balance_score` (70 shared vals): r = **+0.8653**.
- `stock_option_level` (4 shared vals): r = **+0.8494**.
- `manager_support_score` (82 shared vals): r = **+0.8289**.

## 5. Concrete FE & Modeling Hypotheses
1. **Fix baseline categorical bug + native categorical splits:** The existing `train_lgb.py` and `train_xgb.py` convert `CAT_COLS` to `int32` codes without passing `categorical_feature` / `enable_categorical=True`, forcing ordinal splits on `job_role` (25) and `department` (8). Passing true categoricals + dual representations should help immediately.
2. **Exact-value OOF Target Encoding (mean + count) & `orig_2026` Target Encoding for ALL discrete features:** Because nearly every numeric column has ≤320 exact values with sharp synthetic staircase jumps, treating every column as a discrete token and computing strictly fold-internal smoothed OOF-TE (and exact `orig_2026` target-rate lookup, which never touches validation labels) captures non-monotonic value-level spikes that standard shallow GBDT trees miss.
3. **Full (train+test) frequency encoding:** Since adversarial validation AUC ≈ 0.500 (no shift), train+test value counts give high-precision synthetic-generator density estimates for all 27 features.
4. **High-uplift 2-way pair OOF-TE + frequency encoding:** Encode the top EDA interaction pairs (and key `(job_role, department)`, `(burnout, engagement)`, etc.) with strictly out-of-fold smoothed target encoding.
5. **Group aggregations & domain/synthetic-anomaly features:** Group mean/std/z-score of top numeric features (`monthly_income`, `burnout_score`, `overtime_hours_per_week`, `engagement_score`) by `job_role`, `department`, `job_level`; plus ratios (`tenure_ratio`, `promo_gap`, `income_per_level`, `burnout_minus_engage`) and explicit synthetic-impossible flags (`years_at_company > total_working_years`, `years_since_promotion > years_at_company`, `total_working_years > age - 18`, `remote_with_commute > 0`), plus `monthly_income` modulo/boundary flags if spikes exist.
6. **Regularized shallow vs medium-depth diverse GBDTs + linear/logistic model on OOF-TE tokens:** Use `StratifiedKFold(5, shuffle=True, random_state=42)` (matching `train_lgb.py` and `train_xgb.py`). In a 700k-row mostly-additive Playground dataset, combine shallow regularized LightGBM (`num_leaves=5–15`), XGBoost GPU (`max_depth=2–4`), CatBoost GPU (with native ordered target statistics on value tokens + pairs), and L2 Logistic Regression on standardized value-token OOF-TE/OHE features, then blend with rank/logit/Ridge stacking.

## 6. Generated Artifacts
- `reports/eda/01_target_and_distributions.png`
- `reports/eda/02_missingness_and_cardinality.png`
- `reports/eda/03_univariate_auc_and_corr.png`
- `reports/eda/04_interactions_and_artifacts.png`
- `reports/eda/eda_stats.json`
