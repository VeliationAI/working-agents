# Exp 22: EDA-Backed Feature Engineering & Lightweight Modeling Ablation

- **Script**: `src/exp22_eda_fe_test.py`
- **Baseline**: `V5_5g_nocnt` (`143` strictly trial-safe features, `cont_only_clip`, `AFT-Logistic`, `n=1,146`, `606` events / `52.9%`)
- **Validation**: Paired **10×5-fold** stratified CV (`seed=42`, exact match to `exp21`) + **4-fold LOSO** domain shift (`NSAI->Fulv`, `Post->PreMeno`, `Old->Young`, `Incomp->Complete`)
- **Hardware**: CUDA GPU (spectral kernels & pairwise GPU losses) + CPU (L-BFGS-B AFT/Cox, CatBoost)

## Executive Summary & Verdict

- **Baseline reproduced exactly**:
  - `V5_5g_nocnt (a=0.6)`: `mean10 = 0.6611 ± 0.0023`, `bag = 0.6636`, `LOSO = 0.6236` `[0.6641, 0.5566, 0.6093, 0.6646]`
  - `V5_5g_nocnt (a=1.4)`: `mean10 = 0.6599 ± 0.0018`, `bag = 0.6615`, `LOSO = 0.6305` `[0.6706, 0.5670, 0.6176, 0.6670]`
- **Strongest new signal — on-treatment ECG late-vs-baseline deltas (`>=45d` minus `<=14d`)**:
  - Greedy forward selection (strict marginal `≥7/10` wins) selected **5 features**:
    `e22_ecg_rr_delta_late_bsl`, `e22_vs_pp_mean`, `e22_qs_score1_late`, `e22_ecg_hr_delta_late_bsl`, `e22_ecg_qtcf_delta_late_bsl`.
  - On linear `AFT-Logistic (a=0.6)`: `mean10 = 0.6636` (**`+0.0026`, 10/10 wins**), `bag = 0.6655` (**`+0.0019`**), `LOSO = 0.6263` (**`+0.0027`**).
  - On heavy-L2 `AFT-Logistic (a=1.4)`: `mean10 = 0.6619` (**`+0.0020`, 10/10 wins**), `bag = 0.6634` (**`+0.0020`**), `LOSO = 0.6331` (**`+0.0025`**).
  - On `KAFT-poly2 (a=0.01)`: `mean10 = 0.6640` (**`+0.0025`** vs `0.6615`), `bag = 0.6662` (**`+0.0023`** vs `0.6639`), `LOSO = 0.6267` (**`+0.0016`**). At `a=0.02`, `LOSO = 0.6328` (**`+0.0028`**).
- **Critical `STUDYTYPE=1` (RCT) domain-shift caveat**:
  - The 3 ECG delta features have only **14.0%–19.1% coverage** (`n=161–219`) in `STUDYTYPE=2` train. They are **not** correlated with `AEACNRIB` or `SAECOUNT` (no obvious indication bias), but median imputation shrinks training `std` by **2.29×–2.66×** (`VIF`). Under higher scheduled ECG coverage in `STUDYTYPE=1` test, train-wide z-scoring will amplify their variance by ~2.6× unless normalized by observed-only `std_obs` (or within-stratum).
  - High-coverage-only winners (`cov ≥ 50%`, e.g., `e22_vs_pp_mean`, `e22_qs_score1_late`) give only `+0.0004` to `+0.0007` at `a=0.6` (`d_LOSO = -0.0007`).
  - Meanwhile, the sample `test/ECG.csv` confirms `QRSINTERV`/`PRINTERV` are **100% NaN** in `STUDYTYPE=1` (skipped) and `QTCFTIME` contains an outlier (`675.2` on Day 28 in `STUDYTYPE=1`), confirming pre-dedup clipping is warranted.
- **Lightweight modeling checks**: None of `IPCW-SAE` (`+0.0001`), `IPCW-KM` (`-0.0021` to `-0.0306`), `IPCW-X` (`-0.0003`), `CoxPH-Ridge` (`-0.0021`), `Pairwise-Logi` (`-0.0012`), `Huber-Rank` (`-0.0019` to `-0.0036`), or high-L2 `KAFT-rbf`/`KAFT-laplacian` beat `AFT-Logistic (a=0.6)` on 10×5 CV, though `KAFT-poly2 (a=0.01)` slightly edges it (`0.6615`, `bag 0.6639`, `LOSO 0.6251`).
- **Verdict**: **Keep V5 (Subs 4–6) as-is as the anchor before the 7:00 PM EST reset** (do not overwrite all slots without full-ensemble + `std_obs` verification). **Promote a single V6 candidate slot** (`V5 + 5 greedy gems`, scaled with `std_obs` on the 3 low-coverage ECG deltas) after confirming full-ensemble CV/LOSO.

---

## 1. Candidate Novelty & Trial-Safety Audit

| Group | Requested Candidate | Status vs `fs_v5_n` | Notes / Audit |
|---|---|---|---|
| **1. ECG** | `QRSINTERV`, `PRINTERV` | **SKIPPED (UNSAFE)** | 100% NaN in `STUDYTYPE=1` test rows |
| **1. ECG** | `rr_mean_clean` | **REFINED** (`v4_ecg_rr_mean_dd` in V5) | Clip `[300,1500]` before median dedup; `r=0.9924`, only `3/689` changed |
| **1. ECG** | `hr_mean_clean` | **NEW to V5** (V2 `ecg_hr_mean` unused) | Clip `[35,160]` before median dedup |
| **1. ECG** | `qtcf_mean_clean` | **NEW to V5** (V4 `v4_ecg_qtcf_mean_dd` unused) | Clip `[300,600]` before median dedup (`7` train rows > 600) |
| **1. ECG** | `qtcf_delta_late_bsl`, `hr_delta_late_bsl`, `rr_delta_late_bsl` | **NEW** | Late `≥45d` minus baseline `≤14d` on clean median-deduped ECG (`14–19%` cov) |
| **2. METALOC4** | `metaloc4_x_ecog_last` | **ALREADY IN V5** | `ecog_x_liver` (`ecog_last.fillna(0.5) * metaloc4`) |
| **2. METALOC4** | `metaloc4_x_wt_pct`, `metaloc4_x_wt_pct_all` | **NEW** | Liver × `v4_wt_ontx_pct` (or `wt_pct_delta`), missing→0 |
| **2. METALOC4** | `metaloc4_x_n_meta` | **NEW** | Continuous; `liver_and_multi` (binary) is in V5 |
| **2. METALOC4** | `metaloc4_x_young` | **IN V4, UNUSED** | `v4_liver_x_young` not in `fs_v5_n` |
| **2. METALOC4** | `metaloc4_x_prior_med_any` | **NEW** | `metaloc4 * pm_has` |
| **2. METALOC4** | `metaloc4_x_histgrad3` | **NEW (binary)** | `histgrad_x_liver` (ordinal) is in V5 |
| **3. Prior Tx** | `tfi_priormed_last`, `tfi_priorrad_last` | **NEW form** | `log1p(-max(end))` with date-inversion guard (`6` PM, `2` PR inverted rows) |
| **3. Prior Tx** | `priormed_dur_tot` | **IN V4, UNUSED** | `v4_pm_tot_dur_log` + inversion guard |
| **3. Prior Tx** | `priormed_end_within_1y`, `within_2y` | **ALREADY IN V5** | `pm_end_lt1y`, `pm_end_lt2y`; `0` rows changed after inversion guard |
| **3. Prior Tx** | `priormed_ongoing_or_recent` | **NEW** | `ongoing==1 \| eff_end > -30` (`pm_ongoing` in V5) |
| **3. Prior Tx** | `priormed_prog_reas` | **ALREADY IN V5** | `pm_prog_disc` (`==1`, `n=190`, `ev=0.684`) & `pm_nonprog_disc` (`==2`, `n=414`, `ev=0.604`) |
| **3. Prior Tx** | `stageinit_to_tx_log` | **IN V4, UNUSED** | `v4_log_dfi` (day scale here) |
| **3. Prior Tx** | `prior_med_n_distinct_cls` | **IN V4, UNUSED** | `v4_pm_nclass` (`nunique(PTMEDNAM)`; `pm_n_regimens` is in V5) |
| **4. QS1/QS2** | `score{1..5}_chg`, `score{1..5}_late` | **NEW** | Windowed `≥45d` minus `≤14d` & late-only after median dedup |
| **4. ECOG** | `ecog_delta`, `ecog_worsened_bin` | **ALREADY IN V5** | `ecog_delta`, `ecog_worsened` |
| **4. ECOG** | `ecog_ge2_any` | **NEW** | `ecog_max >= 2` (`ecog_last_gte2` & `ecog_ever_gte1` are in V5) |
| **4. ECOG** | `ecog_slope30`, `ecog_twa` | **IN V4, UNUSED** | Not in `fs_v5_n` |
| **4. VS** | `bmi_last`, `pp_mean/last`, `map_mean/last`, `hr_last`, `hr_delta_late_bsl` | **IN V2/V3, UNUSED** | Recomputed with clip-before-median-dedup; none in `fs_v5_n` |
| **4. VS** | `bmi_low_20`, `wt_nadir_pct`, `wt_loss_5pct` | **NEW** | `bmi_last<20`, `(wt_min-wt_bsl)/wt_bsl`, `v4_wt_ontx_pct<=-0.05` |
| **4. HR Fusion** | `fused_hr_3src`, `hr_concordance_diff`, `hr_concordance_abs` | **NEW** | 3-source mean (`VS`, `ECG HR`, `60000/RR`) & `VS - ECG` |

---

## 2. Single-Feature Ablation (10×5-Fold Paired vs `BASE a=0.6`)

Top 15 candidates (full 48-candidate log reproduced by `src/exp22_eda_fe_test.py`; exact duplicates `e22_priormed_end_lt1y_g` / `lt2y_g` excluded from additive scan):

| Candidate | Cov | UniC | mean10 | Δmean10 | bag | Δbag | Wins | LOSO | ΔLOSO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`e22_ecg_rr_delta_late_bsl`** | 14.0% | 0.5254 | 0.6622 | **+0.0012** | 0.6647 | **+0.0011** | **10/10** | 0.6263 | **+0.0027** |
| **`e22_ecg_hr_delta_late_bsl`** | 19.1% | 0.5470 | 0.6621 | **+0.0010** | 0.6645 | **+0.0009** | **10/10** | 0.6259 | **+0.0023** |
| **`e22_vs_pp_mean`** | 84.7% | 0.5588 | 0.6615 | **+0.0004** | 0.6638 | +0.0002 | **9/10** | 0.6234 | -0.0002 |
| **`e22_qs_score1_late`** | 51.6% | 0.5065 | 0.6614 | **+0.0003** | 0.6636 | -0.0001 | **9/10** | 0.6237 | +0.0001 |
| **`e22_ecg_qtcf_delta_late_bsl`** | 14.0% | 0.5660 | 0.6614 | **+0.0003** | 0.6638 | +0.0002 | **9/10** | 0.6244 | +0.0008 |
| `e22_metaloc4_x_wt_pct` | 100.0% | 0.5142 | 0.6613 | +0.0002 | 0.6636 | -0.0000 | 8/10 | 0.6238 | +0.0002 |
| `e22_ecg_hr_delta_ontx_clean` | 47.7% | 0.5169 | 0.6612 | +0.0002 | 0.6636 | -0.0000 | 7/10 | 0.6238 | +0.0002 |
| `e22_vs_pp_last` | 84.7% | 0.5462 | 0.6612 | +0.0001 | 0.6636 | +0.0000 | 6/10 | 0.6231 | -0.0005 |
| `e22_metaloc4_x_n_meta` | 100.0% | 0.5670 | 0.6612 | +0.0001 | 0.6636 | -0.0000 | 7/10 | 0.6242 | +0.0006 |
| `e22_vs_map_mean` | 84.7% | 0.5277 | 0.6612 | +0.0001 | 0.6634 | -0.0002 | 7/10 | 0.6245 | +0.0009 |
| `e22_metaloc4_x_wt_pct_all` | 100.0% | 0.5157 | 0.6611 | +0.0001 | 0.6635 | -0.0001 | 7/10 | 0.6242 | +0.0006 |
| `e22_metaloc4_x_prior_med_any` | 100.0% | 0.5529 | 0.6611 | +0.0000 | 0.6636 | -0.0000 | 6/10 | 0.6236 | -0.0000 |
| `e22_stageinit_to_tx_log` | 100.0% | 0.5194 | 0.6610 | -0.0000 | 0.6635 | -0.0002 | 3/10 | 0.6235 | -0.0001 |
| `e22_priormed_dur_tot` | 100.0% | 0.5314 | 0.6610 | -0.0001 | 0.6636 | -0.0001 | 0/10 | 0.6238 | +0.0001 |
| `e22_prior_med_n_distinct_cls` | 100.0% | 0.5489 | 0.6610 | -0.0001 | 0.6636 | -0.0000 | 0/10 | 0.6236 | -0.0000 |

All remaining 33 candidates had `Δmean10 ≤ -0.0001` and `≤ 5/10` wins (notably `e22_ecg_rr_delta_ontx_clean` `-0.0004`, `0/10`; `e22_vs_bmi_last` `-0.0005`, `0/10`; `e22_fused_hr_3src` `-0.0005`, `0/10`; `e22_vs_wt_nadir_pct` `-0.0004`, `0/10`; `e22_vs_wt_loss_5pct` `-0.0003`, `1/10`; all `e22_qs_score*_chg` `-0.0001` to `-0.0003`).

### Replacement / Swap Tests (vs `BASE a=0.6`)
| Swap | Δmean10 | Δbag | Wins | ΔLOSO |
|---|---:|---:|---:|---:|
| `v4_ecg_rr_mean_dd` → `e22_ecg_rr_mean_clean` | -0.0002 | -0.0003 | 0/10 | -0.0002 |
| `v4_ecg_rr_mean_dd` → `e22_ecg_rr_mean_mask` | +0.0000 | +0.0000 | 0/10 | +0.0000 |
| `pm_n_regimens` → `e22_prior_med_n_distinct_cls` | -0.0002 | -0.0002 | 0/10 | -0.0003 |
| `pm_end_lt1y` → `e22_priormed_end_lt1y_g` | +0.0000 | +0.0000 | 0/10 | +0.0000 |
| `pm_end_lt2y` → `e22_priormed_end_lt2y_g` | +0.0000 | +0.0000 | 0/10 | +0.0000 |
| `pm_ongoing` → `e22_priormed_ongoing_or_recent` | -0.0003 | -0.0004 | 1/10 | +0.0016 |
| `histgrad_x_liver` → `e22_metaloc4_x_histgrad3` | -0.0005 | -0.0007 | 0/10 | -0.0010 |

---

## 3. Greedy Forward Selection & Combined Subsets

### Greedy Forward Selection (`marginal win ≥ 7/10`, `a=0.6`)
1. `+e22_ecg_rr_delta_late_bsl`: `marg=+0.0012 (10/10)` → `mean10=0.6622`, `bag=0.6647`, `LOSO=0.6263 (+0.0027)`
2. `+e22_vs_pp_mean`: `marg=+0.0006 (10/10)` → `mean10=0.6629`, `bag=0.6654`, `LOSO=0.6260 (+0.0024)`
3. `+e22_qs_score1_late`: `marg=+0.0004 (10/10)` → `mean10=0.6632`, `bag=0.6653`, `LOSO=0.6253 (+0.0016)`
4. `+e22_ecg_hr_delta_late_bsl`: `marg=+0.0003 (9/10)` → `mean10=0.6636`, `bag=0.6656`, `LOSO=0.6261 (+0.0025)`
5. `+e22_ecg_qtcf_delta_late_bsl`: `marg=+0.0001 (7/10)` → `mean10=0.6636`, `bag=0.6655`, `LOSO=0.6263 (+0.0027)`
6. Stopped (no remaining candidate achieved `≥7/10` marginal wins).

### Combined Subsets (10×5-Fold + Subgroup Proxies + LOSO)

| Config | +k | mean10 (Δ, wins) | bag (Δ) | rct | cmp | nsai | yng | fulv | LOSO mean (Δ) | `[NSAI→F, Post→Pre, Old→Yng, Inc→Cmp]` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `BASE_V5 (a=0.6)` | 0 | `0.6611` | `0.6636` | 0.6607 | 0.6738 | 0.6439 | 0.6204 | 0.6564 | `0.6236` | `[0.6641, 0.5566, 0.6093, 0.6646]` |
| `V5+greedy (a=0.6)` | 5 | **`0.6636` (+0.0026, 10/10)** | **`0.6655` (+0.0019)** | **0.6639** | **0.6775** | **0.6491** | **0.6241** | 0.6556 | `0.6263` (+0.0027) | `[0.6621, 0.5631, 0.6146, 0.6654]` |
| `V5+win7 (a=0.6)` | 10 | `0.6632` (+0.0021, 10/10) | `0.6654` (+0.0017) | 0.6636 | 0.6772 | 0.6490 | 0.6221 | 0.6555 | `0.6259` (+0.0023) | `[0.6630, 0.5656, 0.6177, 0.6572]` |
| `V5+ecg_rr_hr (a=0.6)` | 2 | `0.6625` (+0.0014, 10/10) | `0.6649` (+0.0012) | 0.6627 | 0.6757 | 0.6472 | 0.6231 | 0.6559 | `0.6268` (+0.0032) | `[0.6646, 0.5620, 0.6144, 0.6663]` |
| `V5+hc_win7 (a=0.6)` | 6 | `0.6618` (+0.0007, 10/10) | `0.6640` (+0.0004) | 0.6608 | 0.6739 | 0.6467 | 0.6177 | 0.6544 | `0.6230` (-0.0007) | `[0.6608, 0.5562, 0.6125, 0.6624]` |
| `BASE_V5 (a=1.4)` | 0 | `0.6599` | `0.6615` | 0.6581 | 0.6695 | 0.6395 | 0.6204 | 0.6650 | `0.6305` | `[0.6706, 0.5670, 0.6176, 0.6670]` |
| `V5+greedy (a=1.4)` | 5 | **`0.6619` (+0.0020, 10/10)** | **`0.6634` (+0.0020)** | **0.6614** | **0.6727** | **0.6439** | **0.6229** | 0.6613 | **`0.6331` (+0.0025)** | `[0.6694, 0.5739, 0.6221, 0.6669]` |
| `V5+win7 (a=1.4)` | 10 | **`0.6624` (+0.0025, 10/10)** | **`0.6641` (+0.0026)** | 0.6619 | 0.6730 | 0.6444 | 0.6231 | 0.6638 | `0.6327` (+0.0022) | `[0.6698, 0.5737, 0.6245, 0.6629]` |
| `V5+ecg_rr_hr (a=1.4)` | 2 | `0.6609` (+0.0009, 10/10) | `0.6622` (+0.0008) | 0.6595 | 0.6701 | 0.6417 | 0.6219 | 0.6639 | `0.6326` (+0.0021) | `[0.6701, 0.5716, 0.6206, 0.6681]` |
| `V5+hc_win7 (a=1.4)` | 6 | `0.6613` (+0.0014, 10/10) | `0.6630` (+0.0015) | 0.6598 | 0.6702 | 0.6428 | 0.6209 | 0.6623 | `0.6311` (+0.0006) | `[0.6684, 0.5691, 0.6214, 0.6657]` |

---

## 4. Low-Coverage ECG Delta Diagnostic

| Feature | n (Cov) | med / std_obs | std_imp (VIF) | ev_obs / ev_na | AE_obs / AE_na | corr(val, AE/SAE) | C(raw) | w_aft |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e22_ecg_rr_delta_late_bsl` | 161 (14.0%) | +11.0 / 108.1 | 41.0 (**2.64×**) | 0.596 / 0.518 | 0.559 / 0.543 | -0.039 / +0.050 | 0.5254 | +0.0395 |
| `e22_ecg_hr_delta_late_bsl` | 219 (19.1%) | -2.0 / 10.5 | 4.6 (**2.29×**) | 0.612 / 0.509 | 0.566 / 0.540 | +0.114 / -0.065 | 0.4530 | -0.0350 |
| `e22_ecg_qtcf_delta_late_bsl` | 161 (14.0%) | +8.9 / 31.6 | 11.9 (**2.66×**) | 0.596 / 0.518 | 0.559 / 0.543 | -0.016 / -0.086 | 0.5660 | +0.0354 |
| `e22_ecg_rr_delta_ontx_clean` | 401 (35.0%) | +17.0 / 105.1 | — | 0.556 / 0.514 | — | — | 0.4900 | -0.0054 |
| `e22_ecg_hr_delta_ontx_clean` | 547 (47.7%) | -1.6 / 10.7 | — | 0.559 / 0.501 | — | — | 0.4831 | -0.0208 |
| `e22_ecg_qtcf_delta_ontx_clean` | 401 (35.0%) | +7.9 / 26.6 | — | 0.556 / 0.514 | — | — | 0.4997 | +0.0169 |

- All three late-vs-baseline deltas point in the **same physiological direction**: slower HR / longer RR / longer QTcF at `≥45d` vs `≤14d` → higher progression risk (note: opposite to baseline mean `v4_ecg_rr_mean_dd` where `C(raw)=0.4546`, i.e., slower baseline HR = lower risk).
- On `+pp+rr_d(2)` (`AFT a=0.6`), the gain concentrates on the `n=161` observed patients (`obs161: 0.6707 → 0.6759`, `unobs985: 0.6628 → 0.6632`). On `+greedy(5)`, `unobs985` also rises (`0.6628 → 0.6647`) via the additional 58 `hr_delta` patients + `pp_mean` + `qs_score1_late`.

---

## 5. Lightweight Modeling Checks & Non-Linear Verification

*(Note: `IPCW-SAE` initially had a pandas index-alignment NaN bug in `aux_cens`, fixed via `.to_numpy(float)` in `src/exp22_eda_fe_test.py` and re-verified cleanly below.)*

| Model | Features | mean (Δ vs BASE a=0.6) | bag | LOSO mean | `[NSAI→F, Post→Pre, Old→Yng, Inc→Cmp]` |
|---|---|---|---:|---:|---|
| `AFT-Logi (a=0.6)` | `BASE_V5` | `0.6611` | `0.6636` | `0.6236` | `[0.6641, 0.5566, 0.6093, 0.6646]` |
| `IPCW-SAE+CTC+AE (a=0.6)` | `BASE_V5` | `0.6612` (+0.0001, 6/10) | `0.6634` | `0.6234` | `[0.6631, 0.5564, 0.6096, 0.6645]` |
| `IPCW-SAE+CTC+AE (a=1.4)` | `BASE_V5` | `0.6599` (+0.0000 vs a=1.4) | `0.6615` | `0.6309` | `[0.6697, 0.5679, 0.6190, 0.6669]` |
| `IPCW-X stab (a=0.6)` | `BASE_V5` | `0.6608` (-0.0003, 3/10) | `0.6631` | `0.6238` | `[0.6663, 0.5566, 0.6085, 0.6637]` |
| `IPCW-KM all rows (a=0.6)` | `BASE_V5` | `0.6590` (-0.0021, 0/10) | `0.6612` | `0.6223` | `[0.6611, 0.5570, 0.6094, 0.6616]` |
| `IPCW-KM events only (a=0.6)` | `BASE_V5` | `0.6305` (-0.0306, 0/10) | `0.6365` | `0.5862` | `[0.6244, 0.5307, 0.5705, 0.6192]` |
| `CoxPH-Ridge (a=1.5 / 2.5)` | `BASE_V5` | `0.6589` / `0.6586` | `0.6611` / `0.6607` | `0.6247` / `0.6292` | `[0.6708, 0.5649, 0.6171, 0.6639]` (a=2.5) |
| `Pairwise-Logi (g=0, a=0.8)` | `BASE_V5` | `0.6599` (-0.0012, 0/10) | `0.6620` | `0.6257` | `[0.6692, 0.5629, 0.6091, 0.6618]` |
| `Pairwise-Logi (g=0.35, a=0.8)` | `BASE_V5` | `0.6591` (-0.0020, 0/10) | `0.6611` | `0.6254` | `[0.6682, 0.5625, 0.6092, 0.6614]` |
| `Huber-Rank (d=0.5, a=0.8 / 2.0)` | `BASE_V5` | `0.6574` / `0.6592` | `0.6602` / `0.6613` | `0.6132` / `0.6226` | `[0.6676, 0.5568, 0.6080, 0.6580]` (a=2.0) |
| `KAFT-poly2 (a=0.01)` | `BASE_V5` | `0.6615` | `0.6639` | `0.6251` | `[0.6653, 0.5585, 0.6067, 0.6699]` |
| `KAFT-poly2 (a=0.02)` | `BASE_V5` | `0.6612` | `0.6628` | `0.6300` | `[0.6684, 0.5668, 0.6146, 0.6705]` |
| `KAFT-poly2 (a=0.05)` | `BASE_V5` | `0.6562` | `0.6573` | `0.6288` | `[0.6681, 0.5643, 0.6177, 0.6650]` |
| `KAFT-rbf (a=0.05)` | `BASE_V5` | `0.6299` | `0.6305` | `0.6075` | `[0.6509, 0.5572, 0.5898, 0.6320]` |
| `KAFT-laplacian (a=0.05)` | `BASE_V5` | `0.6326` | `0.6329` | `0.6146` | `[0.6563, 0.5620, 0.5994, 0.6405]` |
| **`KAFT-poly2 (a=0.01)`** | **`V5+greedy(5)`** | **`0.6640` (+0.0025 vs base KAFT)** | **`0.6662`** | `0.6267` | `[0.6634, 0.5614, 0.6128, 0.6692]` |
| **`KAFT-poly2 (a=0.02)`** | **`V5+greedy(5)`** | **`0.6633` (+0.0021 vs base KAFT)** | **`0.6649`** | **`0.6328`** | `[0.6696, 0.5712, 0.6201, 0.6701]` |
| `KAFT-poly2 (a=0.05)` | `V5+greedy(5)` | `0.6576` (+0.0014 vs base KAFT) | `0.6585` | `0.6311` | `[0.6691, 0.5708, 0.6200, 0.6647]` |
| `KAFT-poly2 (a=0.01)` | `V5+pp+rr_d(2)` | `0.6634` (+0.0019 vs base KAFT) | `0.6654` | `0.6257` | `[0.6623, 0.5562, 0.6123, 0.6719]` |
| `KAFT-poly2 (a=0.01)` | `V5+pp+qs1(2)` | `0.6625` (+0.0010 vs base KAFT) | `0.6647` | `0.6243` | `[0.6632, 0.5556, 0.6085, 0.6701]` |
| `CB-AFT (4×5)` | `BASE_V5` | `0.6440` (m4) | `0.6476` | `0.6073` | `[0.6444, 0.5662, 0.5906, 0.6280]` |
| `CB-AFT (4×5)` | `V5+greedy(5)` | `0.6408` (m4, -0.0032) | `0.6446` | **`0.6123`** | `[0.6487, 0.5624, 0.5991, 0.6389]` |
