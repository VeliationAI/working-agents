# Status — Novartis Breast Cancer Progression Prediction (`novartis-breastcancer`)

Last updated: **2026-12-20** (UTC-5)

## Competition Metadata
- **URL**: [novartis-breastcancer](https://www.kaggle.com/competitions/novartis-breastcancer/overview)
- **Type / Prize**: Featured, Code Competition (`isKernelsSubmissionsOnly = True`), `$50,000 USD` (1st `$12k`, 2nd `$10k`, 3rd `$8k`, 4th–7th `$5k`)
- **Status**: **Active** (launched `2026-12-17T18:29:21Z`)
- **Deadlines**: Entry & team merger `2027-03-11T23:59:00Z` | Final `2027-03-18T23:59:00Z`
- **Rules**: CPU/GPU notebook `<= 9h`, internet off, freely & publicly available external data allowed, max team size `5`, **3 submissions/day**
- **Quota**: **`1 / 3` remaining** for the current UTC day after Sub 7 (`60195730`, public `0.69`) and Sub 8 (`60196471`, public `0.70`). Best public score remains **`0.70`**.
- **Task**: Day-99 landmark survival ranking (`PROGRESSDAY > 99`, features `<= Day 99`)
- **Metric**: **Domain-Stratified Harrell's C-index** (higher is better): `0.5 * C(STUDYTYPE=1) + 0.5 * C(STUDYTYPE=2)`
- **Data**: `train.csv` `n = 1,146` (100% `STUDYTYPE = 2`, 606 events / 540 censored); hidden test `~920` (`~346` `STUDYTYPE = 1`, `~574` `STUDYTYPE = 2`), split **35% Public (~322 pts)** / **65% Private (~598 pts)**. Note: no lab tables exist (`ECG`, `ECOG`, `PriorMED`, `PriorRAD`, `PriorSUR`, `QS1`, `QS2`, `VS` only — so no NLR/PLR/ALBI/eGFR/Ki67).

## Leaderboard Bar (2026-12-18 snapshot)
Public LB is **displayed rounded to 2 decimals** (sorted internally by exact unrounded score):
- **#1**: `Aarav Sinha` — **`0.71`** (78 teams tied at `0.71`; `0.72` displayed would be sole #1)
- **Our current rank**: **`#135 / 474`** (`Akhil Vydyula`) — **`0.70`** (Sub 1 holds our best internal unrounded score)
- **Gap to #1**: **`0.01` rounded** (~`0.005–0.015` exact C-index; inside the ~`0.020` SE of a 322-patient 50/50 stratified public LB)

## Key V5 Breakthroughs (`2026-12-18`)
1. **Preprocessing bug fix (`cont_only_clip`, `exp16b`)**: Sub 1–3 applied `clip_q=0.01` + `z_clip=5.0` to *all* columns including rare binary flags, truncating/zeroing 14 critical rare oncology risk factors (`metaloc3` zmax=9.72, `any_cns` 9.34, `ecog_x_liver` 8.69, `therapy_chemo` 8.68, `er_neg` 8.06, `v3_SAESOC_16_bin` 6.84, `pm_set_other` 6.44, `pr_neg_x_liver` 6.32, `pm_ongoing` 5.81, `rec_her2` 5.72, etc.). Switching to quantile-clipping **only continuous columns** (`nunique > 5`) with `z_clip=8.0` lifted a single `AFT-Logistic` by `+0.0013`–`+0.0015` across all 6 proxies.
2. **5 strictly trial-safe biological gems (`gems_5`, `src/features_v4.py`, `exp16b`)**: Forward-scanning isolated 5 low-variance domain-invariant features (while dropping 26 noisy `v4_prior` columns that diluted CV `-0.0022`):
   - `v4_wt_ontx_pct`: on-treatment weight % change (Day ≤ 14 baseline → Day ≥ 45 late; `+0.0013` all, `+0.0017` `rct_elig`)
   - `v4_grade_x_pr_neg`: Grade 3–4 × PR-negative (`+0.0012` all, `+0.0017` `complete`)
   - `v4_wt_slope30`: 30-day weight slope (`+0.0008` all, `+0.0028` `young_premeno`)
   - `v4_ecg_rr_mean_dd`: same-day deduplicated mean ECG RR interval (guards against triplicate RCT ECGs; `+0.0006` all)
   - `v4_et_cls4_decay_3y`: prior tamoxifen/SERM (`PTMEDNAM=4`) 3-year recency (`+0.0004` all)
3. **10×5-fold (50-fold) paired verification (`src/exp21_verify_10x5.py`)**:
   - `V3_nocnt sub3_clip` → `V3_nocnt cont_clip`: **10/10 repeats won**, mean `+0.0013` (`0.6569 → 0.6582` mean10; `0.6591 → 0.6602` bag)
   - `V3_nocnt cont_clip` → `V5_5g_nocnt`: **10/10 repeats won**, mean `+0.0029` (`0.6582 → 0.6611` mean10; `0.6602 → 0.6636` bag)
   - Combined (`V3_nocnt sub3_clip` → `V5_5g_nocnt`): **10/10 repeats won**, mean **`+0.0042`** (`0.6569 → 0.6611` mean10; `0.6591 → 0.6636` bag) — a single linear `nocnt` model (143 cols, zero counts/MedDRA) now beats `exp13`'s entire ensemble (`0.6629`).
4. **78-model diversity suite & blending (`src/exp18_v5_breakthrough.py`, `exp19`, `exp20`)**:
   - Top 10 single models all beat `0.6629` (`kaft_p2_r_rg` `0.6637`, `kaft_p2_r` `0.6635`, `kaft_p2_n_cmpw` `0.6634`, `kaft_p2_n` `0.6634`, `kaft_p2_r_a0.01` `0.6632` / `rct=0.6638`, `aft_n_cmpw` `0.6632`, `aft_n_logi_a0.8` `0.6631`, `aft_n_t3_a0.6` `0.6631`).
   - Useful orthogonal families added: gap-weighted Poly-2 pairwise ranking (`krank_p2_g0_n` `0.6620`, `krank_p2_g35_r_rg` `0.6617`), Spline AFT (`0.6626`), ElasticNet AFT (`0.6626`), Kernel Cox (`0.6626`), complete-modality upweighting (`cmpw`), plus `exp_ecg_v4_a50` (4% weight; beat zero-expert on 4/4 repeats).
   - Dropped: `mlp_aft` (`0.6136`), `mlp_rank` (`0.6447`), `xgb_aft_logi_t` (`0.5000` degenerate), `exp_vs_v4_a80` / `exp_qol_v4_a80` (diluted V5 once weight/ECG gems moved into core).
   - Strict nested 5-fold CV (`exp19`) confirmed weak-L2 simplex optimization overfits (`l2=0.5`: `0.6569` → `l2=8.0`: `0.6620–0.6629`); fixed near-uniform weights are superior at `n=1,146`.

## Local CV Progression (Repeated Stratified K-Fold, `STUDYTYPE = 2`)
| Experiment / Iteration | CV Scheme | `all` | `rct_elig` | `complete` | `nsai` | `young_premeno` | `fulv` | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Sub 1 (17-model AFT/Kernel + 4% CB-AFT) | 5×10 | `0.6586` | `0.6554` | `0.6646` | `0.6382` | `0.6114` | — | V2 features, `zscore` blend |
| `exp13` Baseline (`LIN_QOLV3 + Compact + RCTW + E + V`) | 4×5 | `0.6629` | `0.6627` | `0.6716` | **`0.6471`** | `0.6169` | `0.6558` | Prior best local CV |
| `exp14` Fine-tune (`exp_qol_a80` / `exp_med_a150`) | 4×5 | `0.6624` | — | — | — | — | — | Dropped (`-0.0001` to `-0.0005`) |
| `exp16b` Single `AFT-Logi` V3 `nocnt` (`sub3_clip`) | 4×5 | `0.6588` | — | — | — | — | — | Baseline before clipping fix |
| `exp16b` Single `AFT-Logi` V3 `nocnt` (`cont_clip`) | 4×5 | `0.6601` | — | — | — | — | — | `+0.0013` from `cont_only_clip` |
| `exp16b` Single `AFT-Logi` V5 `nocnt` (`+gems_5`) | 4×5 | `0.6632` | — | — | — | — | — | Single linear beats `exp13` |
| `exp18` Best single `kaft_p2_r_rg` | 4×5 | `0.6637` | — | — | — | — | — | Poly-2 Kernel AFT |
| `exp18` Best single tree `dthaz_cb_t` / `cb_aft_norm_t` | 4×5 | `0.6459` | — | — | — | — | — | Bounded CatBoost (`l2=45`) |
| `exp20` `eq10_diverse` (uniform 0.10 weights) | 4×5 | `0.6646` | — | — | — | — | — | Confirms no weight overfitting |
| **Sub 4 `REG_S2`** (`W_PEAK_REG`, `zscore`, 20m) | 4×5 | `0.6646` | `0.6635` | `0.6736` | `0.6463` | `0.6201` | `0.6570` | `5×8` in notebook |
| **Sub 4 `TRIAL_S1`** (`nocnt`, `zscore`, 20m) | 4×5 | `0.6640` | `0.6622` | `0.6731` | `0.6440` | `0.6205` | **`0.6589`** | 0% counts/MedDRA/trees |
| **Sub 5 `REG_S2`** (`W_PEAK_REG`, `rank_z`, 20m) | 4×5 | **`0.6648`** | **`0.6637`** | **`0.6739`** | `0.6464` | **`0.6206`** | `0.6574` | **New best 4×5 CV** (`+0.0019` vs `exp13`, `+0.0062` vs Sub 1); 4/4 repeats |
| **Sub 5 `TRIAL_S1`** (50% tree, `rank_z`, 17m) | 4×5 | `0.6579` | `0.6547` | `0.6645` | `0.6364` | `0.6153` | `0.6571` | Bounded-tree RCT hedge |
| **Sub 6 `REG_S2`** (`W_PEAK_REG`, `probit`, 20m) | 4×5 | `0.6647` | `0.6635` | `0.6736` | `0.6462` | `0.6202` | `0.6572` | `5×8` in notebook |
| **Sub 6 `TRIAL_S1`** (heavy-L2 + 12% tree, `probit`, 19m) | 4×5 | `0.6628` | `0.6603` | `0.6712` | `0.6418` | `0.6201` | **`0.6607`** | 0% counts/MedDRA, highest `fulv` |
| Sub 3 `REG_HEAD` / `TRIAL_HEAD` (prior best `5×8`) | 5×8 | `0.6608` / `0.6599` | `0.6593` / `0.6580` | `0.6678` / `0.6673` | — | — | — | `379s` Kaggle CPU |
| **Sub 4** Kaggle v1 (`REG` / `TRIAL`) | 5×8 | **`0.6639`** / **`0.6634`** | **`0.6633`** / `0.6621` | `0.6729` / **`0.6730`** | **`0.6464`** / `0.6441` | `0.6198` / **`0.6202`** | — | `145.8s` Kaggle CPU (`+0.0031`/`+0.0035` vs Sub 3) |
| **Sub 5** Kaggle v1 (`REG` / `TRIAL`) | 5×6 | **`0.6641`** / `0.6574` | `0.6632` / `0.6546` | **`0.6733`** / `0.6644` | **`0.6464`** / `0.6363` | `0.6183` / `0.6139` | — | `189.4s` Kaggle CPU |
| **Sub 6** Kaggle v1 (`REG` / `TRIAL`) | 5×8 | `0.6639` / `0.6625` | `0.6633` / `0.6608` | `0.6727` / `0.6711` | `0.6463` / `0.6426` | `0.6199` / `0.6196` | — | `239.1s` Kaggle CPU (`+0.0031`/`+0.0026` vs Sub 3) |

### Leave-One-Subgroup-Out (LOSO) Domain-Shift Benchmark (`src/exp20_clean_peak_and_loso.py`)
| Model | Mean LOSO | `NSAI→Fulv` | `Post→PreMeno` | `Old→Young` | `Incomp→Complete` |
|---|---:|---:|---:|---:|---:|
| `V3_reg sub3_clip (a=0.6)` (Sub 3 baseline) | `0.6251` | `0.6653` | `0.5522` | **`0.6208`** | `0.6620` |
| **`V5_nocnt heavyL2 (a=1.4)`** | **`0.6305`** | `0.6706` | `0.5670` | `0.6176` | **`0.6670`** |
| `V5_nocnt heavyL2 (a=2.5)` | `0.6299` | **`0.6713`** | `0.5664` | `0.6180` | `0.6641` |
| `V5_nocnt Cox (a=2.0)` | `0.6275` | — | — | — | — |
| `V5_nocnt CB-AFT (l2=45)` | `0.6063` | — | **`0.5764`** | — | — |

Key finding: `V5_nocnt heavyL2 (a=1.4)` beats Sub 3 by **`+0.0054` mean LOSO** (`+0.0148` on `Post→PreMeno`), while bounded `CB-AFT` is **#1 on `Post→PreMeno` (`0.5764`, `+0.0242` vs Sub 3)** — directly hedging MONALEESA-7-like 100% premenopausal RCT cohorts.

## Submission Log
| # | Sub Ref | Kernel & Version | Status | Public LB | Private LB | Description |
|---:|---:|---|---|---:|---:|---|
| 1 | `60040434` | [`novartis-bc-kernel-aft-survival-ensemble-v1` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-kernel-aft-survival-ensemble-v1) | COMPLETE | **`0.70`** | — | 17-model 5×10 Kernel/Parametric AFT + Cox + RankNet + 4% CB-AFT (CV `0.6586`) |
| 2 | `60041864` | [`novartis-bc-v2-twohead-aft-trees-ensemble` v2](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble) | COMPLETE | `0.70` | — | 27-model 5×5 Two-Head V3 + IPCW + DTHaz + ECG/VS experts, 44% tree on `STUDYTYPE=1` (CV `0.6610`/`0.6585`) |
| 3 | `60042638` | [`novartis-bc-v3-twohead-compact-ensemble` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v3-twohead-compact-ensemble) | COMPLETE | `0.70` | — | 33-model 5×8 Two-Head V3 + Compact + ECG/VS experts, `rank_z` blend (CV `0.6608`/`0.6599`) |
| 4 | `60195730` | [`novartis-bc-v7-trajectory-features` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v7-trajectory-features) | COMPLETE | `0.69` | — | Sub 5 two-head + 5 trajectory features (CV `0.6664`/`0.6600`) |
| 5 | `60196471` | [`novartis-bc-v8-linear-trial-head` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v8-linear-trial-head) | COMPLETE | **`0.70`** | — | Sub 7 registry + linear/kernel trial head (CV `0.6664`/`0.6659`) |

## Ready-to-Submit Batch (Next Reset: `2026-12-19 00:00 UTC`)
All 3 notebooks are standalone, offline (`enable_internet: false`), CPU-only (`enable_gpu: false`), UTF-8 without BOM `kernel-metadata.json`, generated by `src/build_v5_subs.py`, and **passed** both the 920-row synthetic `STUDYTYPE=1/2` shift stress test and the 6-row dummy test (`src/smoke_v5_subs.py`: 0 NaNs/infs, exact `USUBJID` alignment, `tie_rate=0.0000` on unique 6-row test, `0.1511–0.1533` on `stress_920` which contains 117+ resampled duplicate feature rows).

| Sub | Path | Kaggle Kernel (v1) | Folds | Blend | `S1` (`STUDYTYPE=1`) Head | Kaggle CPU | Status |
|---|---|---|---|---|---|---:|---|
| **Sub 4** | `notebooks/sub4_nb/` | [`akhilchintu987/novartis-bc-v4-peak-cv-zscore`](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v4-peak-cv-zscore) | 5×8 (40) | `zscore` | 20m `nocnt` linear/kernel/compact (0% counts/MedDRA/trees) + `exp_ecg_v4_a50` | `145.8s` | **COMPLETE** + stress PASS (`submission.csv` 7 lines) |
| **Sub 5** | `notebooks/sub5_nb/` | [`akhilchintu987/novartis-bc-v5-twohead-bounded-tree`](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v5-twohead-bounded-tree) | 5×6 (30) | `rank_z` | 50% bounded trees (DTHaz-CB, CB-AFT, IPCW-CB, compact CB/XGB, LGB) + 46% heavy-L2/compact lin/kern + 4% ECG | `189.4s` | **COMPLETE** + stress PASS (`submission.csv` 7 lines) |
| **Sub 6** | `notebooks/sub6_nb/` | [`akhilchintu987/novartis-bc-v6-shift-isolated-swing`](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v6-shift-isolated-swing) | 5×8 (40) | `probit` | Strictly 0-count/0-MedDRA heavy-L2 (`a=1.4, 2.5` AFT, `a=2.0` Cox) + compact + orthogonal (`krank_p2_g35`, spline, enet) + ~12% bounded tree + ECG | `239.1s` | **COMPLETE** + stress PASS (`submission.csv` 7 lines) |

920-row stress-test Spearman diversity on `STUDYTYPE=1` (`n=346`): `sub4 vs sub5 = 0.9736`, `sub5 vs sub6 = 0.9860`, `sub4 vs sub6 = 0.9961` (and `0.9998–0.9999` on `STUDYTYPE=2`, intentionally locking in Peak-CV `W_PEAK_REG`).

### One-shot Submit Command (after `2026-12-19 00:00 UTC`)
```python
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
subs = [
    ("akhilchintu987/novartis-bc-v4-peak-cv-zscore", "Sub 4: V5 peak-CV zscore (0% tree on S1)"),
    ("akhilchintu987/novartis-bc-v5-twohead-bounded-tree", "Sub 5: V5 two-head 50% bounded-tree S1"),
    ("akhilchintu987/novartis-bc-v6-shift-isolated-swing", "Sub 6: V5 shift-isolated heavy-L2 + 12% tree probit"),
]
for slug, msg in subs:
    print(slug, api.competition_submit_code(
        file_name="submission.csv", message=msg,
        competition="novartis-breastcancer", kernel=slug, kernel_version=1,
    ))
```

## 2026-12-20 Update: Sub 7 Trajectory Features

Leaderboard snapshot on 2026-12-20: **2,286 teams**. Three teams display **0.72**, and 713 teams display **0.71**. Our team, Akhil Vydyula, remains at **0.70**, rank **#1009**. The Kaggle submission list still contains only Sub 1, Sub 2, and Sub 3. Sub 4, Sub 5, and Sub 6 were built as notebooks and were not submitted.

Exp 23 added the five Exp 22 trajectory features to the full Sub 5 ensemble: late-vs-baseline ECG RR, HR, and QTcF changes, mean pulse pressure, and late QS1 score 1. Details are in `reports/exp23_results.md`.

| Check | Sub 5 registry head | Sub 7 registry head | Sub 5 trial head | Sub 7 trial head |
|---|---:|---:|---:|---:|
| 4×5 CV | 0.6651 | **0.6677** | 0.6584 | **0.6606** |
| 5×6 CV, notebook scheme | 0.6641 | **0.6664** | 0.6574 | **0.6600** |
| Mean leave-one-subgroup-out | 0.6280 | **0.6312** | 0.6266 | **0.6298** |

Scaling the low-coverage ECG deltas by observed-only standard deviation gave a smaller gain: registry head 0.6670 and trial head 0.6601 on 4×5 CV. Standard V5 scaling was kept. A TabICL horizon classifier scored 0.6326 alone, and blending it into either head lowered validation, so it was excluded.

Candidate notebook: [`akhilchintu987/novartis-bc-v7-trajectory-features`](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v7-trajectory-features), source in `notebooks/sub7_nb/`. It is private, offline, and CPU-only. Local stress and placeholder runs matched the experiment code.

## 2026-12-20 evening: Sub 7 submitted, Sub 8 linear trial head

Live leaderboard after these submissions: **2,315 teams**. Three teams display **0.72**, and 763 teams display **0.71**. Our team, Akhil Vydyula, is at **0.70**, rank **#1057**. Best public score remains **0.70**.

Exp 26 re-tested the five trajectory features on unused seeds and with nested retention. The five-feature AFT gain held on seeds 7, 99, and 2026 (`+0.0030` to `+0.0038`). Nested retention still beat baseline (`0.6588` → `0.6605`) but trailed the fixed five-feature set (`0.6627`). Details are in `reports/exp26_results.md`.

| # | Sub Ref | Kernel | Status | Public LB | Description |
|---:|---:|---|---|---:|---|
| 4 | `60195730` | [`novartis-bc-v7-trajectory-features` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v7-trajectory-features) | COMPLETE | `0.69` | Sub 5 two-head + 5 trajectory features; local 5x6 `0.6664` / `0.6600` |
| 5 | `60196471` | [`novartis-bc-v8-linear-trial-head` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v8-linear-trial-head) | COMPLETE | `0.70` | Sub 7 registry head + linear/kernel trial head; local 5x6 `0.6664` / `0.6659` |

Sub 7's local gain did not transfer: public score fell from `0.70` to `0.69`. The Sub 7 trial head is 50% bounded trees. On the Sub 7 5x6 OOF, a linear/kernel trial head scored `0.6658` versus `0.6601` for the tree-heavy head. Sub 8 kept the Sub 7 registry head and switched the trial head to that linear blend. Public score returned to `0.70`.

A ridge Cox blend lowered Sub 8 validation and leave-one-subgroup-out scores, so it was not submitted. One daily submission slot remains unused because no later candidate beat Sub 8 locally.

Displayed `0.72` was not reached.

## Honest Feasibility Assessment
- **Cannot prove `0.72` locally**: `STUDYTYPE=1` (50% of the score) is 100% absent from train, and the public LB (`~322` pts = `~121` `S1` + `~201` `S2`, rounded to 2 decimals) has `~0.020` SE and a `+0.04..0.05` positive offset relative to local registry CV.
- **What we *did* legitimately gain**: `+0.0062` all / `+0.0083` `rct_elig` / `+0.0093` `complete` / `+0.0092` `young_premeno` CV over our `0.70` Sub 1 (`0.6586 → 0.6648`), verified 10/10 repeats on 10×5-fold CV (`+0.0042` from `cont_only_clip` + `gems_5` alone), plus `+0.0054` mean LOSO gain and `+0.0242` `Post→PreMeno` protection.
- **Realistic outlook**: Sub 7 showed that a local registry gain can lose public score. Sub 8 recovered `0.70` with a linear trial head, matching Sub 1–3 and remaining below the `0.71` public pack. Displaying `0.72` still requires a trial-head change that transfers, which local registry CV cannot confirm.
