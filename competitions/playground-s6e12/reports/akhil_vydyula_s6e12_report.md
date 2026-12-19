# Akhil Vydyula Playbook Report — `playground-series-s6e12`

Canonical split: **`StratifiedKFold(5, shuffle=True, random_state=42)`** (`699,689` rows). Hardware: **`NVIDIA GeForce RTX 4050 Laptop GPU`**. Runtime: **`64.2 min`**.
**Submissions made:** **0** (all `5/5` daily slots held — best own OOF `0.836941` < `0.90` user CV gate).

## 1. Environment & Package Availability
- Installed: `torch` 2.6.0+cu124, `lightgbm` 4.7.0, `xgboost` 2.1.4, `catboost` 1.2.10, `sklearn` 1.9.1, `scipy` 1.18.1, `optuna` 5.1.0, `flaml` 2.8.0
- Not installed (skipped cleanly): `autogluon`, `interpret`, `pytabkit`

## 2. Cleaning, Outlier, Imbalance & Pruning (150k 3-Fold Screen)
- **Constant / collinear pruning (`|r| > 0.995`):** `0` constant, `32` collinear pairs dropped (`32` total).
- **Outlier clipping (`B0_raw`):** `none` AUC=`0.831445` | `p01_999` AUC=`0.831470` | `iqr` AUC=`0.831392` → chosen **`p01_999`**.
- **Imbalance (`17.79%` Yes, `scale_pos_weight`):** `1.0 (calibrated)` AUC=`0.831445` LL=`0.3550` | `2.15 (sqrt)` AUC=`0.831461` LL=`0.3895` | `4.62 (balanced)` AUC=`0.831412` LL=`0.5050`.

## 3. Greedy Forward Block Selection (150k 3-Fold)
| Step | Cols | 3-Fold AUC | Δ AUC | LogLoss | Kept? |
|---|---:|---:|---:|---:|---|
| `B0_raw` | 27 | `0.831470` | `+0.000000` | `0.35496` | **YES** |
| `+B1_orig_aug` | 27 | `0.831661` | `+0.000192` | `0.35480` | **YES** |
| `+B2_clean_outliers` | 34 | `0.831712` | `+0.000051` | `0.35477` | **YES** |
| `+B3_transforms_bins` | 75 | `0.831569` | `-0.000144` | `0.35489` | no |
| `+B4_handcrafted` | 54 | `0.830636` | `-0.001076` | `0.35557` | no |
| `+B5_freq_orig_stats` | 114 | `0.831318` | `-0.000395` | `0.35508` | no |
| `+B6_group_aggs` | 65 | `0.831497` | `-0.000215` | `0.35494` | no |
| `+B7_nested_te_1way` | 62 | `0.831217` | `-0.000496` | `0.35516` | no |
| `+B8_nested_te_2way` | 54 | `0.830557` | `-0.001156` | `0.35569` | no |

**Selected blocks (`34` final cols):** `B0_raw`, `B1_orig_aug`, `B2_clean_outliers`.

## 4. Full 5-Fold Model Comparison (ROC AUC)
| Model | Family | OOF AUC | OOF LogLoss | Time (s) |
|---|---|---:|---:|---:|
| `logreg_gam_av` | Sparse OHE GAM (Linear) | **`0.832111`** | `0.35419` | 106.1 |
| `dl_tok_dcn_res` | Custom PyTorch (Tok+PLR+DCNv2+ResNet, 4-head) | **`0.835004`** | `0.35164` | 400.5 |
| `lgb_av_l7` | LightGBM (l7) | **`0.836071`** | `0.35063` | 686.8 |
| `xgb_av_d2` | XGBoost GPU (d2) | **`0.836119`** | `0.35059` | 377.0 |
| `cat_av_d4` | CatBoost GPU (d4, native cats) | **`0.836119`** | `0.35058` | 933.3 |
| `optuna_xgb_av` | XGBoost GPU (Optuna HPO) | **`0.836119`** | `0.35059` | 250.8 |
| `xgb_av_d4` | XGBoost GPU (d4) | **`0.836214`** | `0.35050` | 245.4 |
| **`av_stack_logit`** | Nested 5-fold Logit Stack | **`0.836618`** | — | — |
| `av_stack_rank` | Nested 5-fold Rank Stack | `0.836596` | — | — |
| **`av_plus_prev_own`** | Nested Logit (21 own) | **`0.836941`** | — | — |

- **FLAML AutoML (120s budget, 200k holdout):** best estimator = `xgboost`, holdout AUC = **`0.830848`**.
- **Optuna HPO (12 trials, 200k):** `{'learning_rate': 0.02729908389749627, 'max_depth': 3, 'min_child_weight': 12.504575832812428, 'subsample': 0.6918481581956125, 'colsample_bytree': 0.49607232426760905, 'reg_lambda': 3.863079550856727, 'reg_alpha': 0.5602743212524077, 'max_bin': 127}`.

## 5. `adds_anything` vs `Part4_v35` (`0.837823` OOF SOTA)
| Candidate | Rank Corr vs `Part4_v35` | Best Weight | Blend AUC | Δ AUC |
|---|---:|---:|---:|---:|
| `logreg_gam_av` | `0.98203` | `0.000` | `0.837823` | **`+0.000000`** |
| `dl_tok_dcn_res` | `0.98930` | `0.000` | `0.837823` | **`+0.000000`** |
| `xgb_av_d2` | `0.99502` | `0.000` | `0.837823` | **`+0.000000`** |
| `xgb_av_d4` | `0.99517` | `0.000` | `0.837823` | **`+0.000000`** |
| `lgb_av_l7` | `0.99461` | `0.000` | `0.837823` | **`+0.000000`** |
| `cat_av_d4` | `0.99481` | `0.000` | `0.837823` | **`+0.000000`** |
| `optuna_xgb_av` | `0.99491` | `0.000` | `0.837823` | **`+0.000000`** |
| `av_stack_logit` | `0.99636` | `0.000` | `0.837823` | **`+0.000000`** |
| `av_plus_prev_own` | `0.99731` | `0.000` | `0.837823` | **`+0.000000`** |

## 6. Top 15 Features (Mean 5-Fold LGBM Gain)
`burnout_score` (578,265), `engagement_score` (536,299), `manager_support_score` (139,376), `salary_hike_pct` (62,982), `overtime_hours_per_week` (56,563), `years_since_promotion` (51,208), `work_life_balance_score` (49,635), `perceived_ai_job_risk` (31,092), `job_role` (19,131), `work_mode` (15,723), `performance_rating` (15,090), `last_review_score` (8,719), `num_prior_companies` (7,855), `years_at_company` (7,257), `commute_minutes` (6,666).

## 7. Saved Submission
- `submission_akhil_vydyula_v1.csv`: `299,867` rows, exact `id` match, `0` NaNs/Infs, mean `0.17839`, range `[0.00097, 0.96488]`. **Not submitted** (`0.90` gate active).
