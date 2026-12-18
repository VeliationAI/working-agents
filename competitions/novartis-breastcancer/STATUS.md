# Status — Novartis Breast Cancer Progression Prediction (`novartis-breastcancer`)

Last updated: **2026-12-17** (UTC-5)

## Competition Metadata
- **URL**: [novartis-breastcancer](https://www.kaggle.com/competitions/novartis-breastcancer/overview)
- **Type / Prize**: Featured, Code Competition (`isKernelsSubmissionsOnly = True`), `$50,000 USD` (1st `$12k`, 2nd `$10k`, 3rd `$8k`, 4th–7th `$5k`)
- **Status**: **Active** (launched `2026-12-17T18:29:21Z`)
- **Deadlines**: Entry & team merger `2027-03-11T23:59:00Z` | Final `2027-03-18T23:59:00Z`
- **Rules**: CPU/GPU notebook `<= 9h`, internet off, freely & publicly available external data allowed, max team size `5`, **3 submissions/day** (`3/3` used today; `0` remaining until next UTC reset)
- **Task**: Day-99 landmark survival ranking (`PROGRESSDAY > 99`, features `<= Day 99`)
- **Metric**: **Domain-Stratified Harrell's C-index** (higher is better): `0.5 * C(STUDYTYPE=1) + 0.5 * C(STUDYTYPE=2)`
- **Data**: `train.csv` `n = 1,146` (all `STUDYTYPE = 2`, 606 events / 540 censored); hidden test `~920` (`~346` `STUDYTYPE = 1`, `~574` `STUDYTYPE = 2`), split **35% Public (~322 pts)** / **65% Private (~598 pts)**

## Leaderboard Bar (2026-12-17 snapshot, **455 ranked teams**)
Public LB is **displayed rounded to 2 decimals** (sorted internally by exact unrounded score):
- **#1**: `Aarav Sinha` — **`0.71`** (6 subs; **71 teams tied at `0.71`**; `0.72` displayed would be sole #1)
- **#10**: `Артем Коваленко` — **`0.71`** (3 subs)
- **Score distribution**: `0.71` (71), `0.70` (122), `0.69` (127), `0.68` (70), `0.67` (32), `0.66` (18)
- **Our current rank**: **`#127 / 455`** (`Akhil Vydyula`) — **`0.70`** (3/3 daily subs used)
- **Gap to #1**: **`0.01` rounded** (~`0.005–0.015` exact C-index depending on internal tie-break; within the ~`0.020` SE of a 322-patient 50/50 stratified public LB)

## Local CV Progression (Repeated Stratified K-Fold, `STUDYTYPE = 2`)
| Experiment / Iteration | CV Scheme | `all` | `rct_elig` | `complete` | `nsai` | `young_premeno` | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Sub 1 (17-model AFT/Kernel + 4% CB-AFT `l2=120`) | 5×10 | `0.6586` | `0.6554` | `0.6646` | `0.6382` | `0.6114` | V2 features, z-score blend |
| `exp10b` V3 linear/kernel (`kaft_p2_qolv3`, single) | 4×5 | `0.6609` | `0.6608` | `0.6681` | `0.6443` | `0.6149` | +V3 ET/RAD/ECOG/MedDRA, no `_isna` |
| `exp10b` `TREE_ONLY` (CB-AFT + IPCW-CB/ET + DTHaz + XGBCox + ETMart) | 4×5 | `0.6490` | `0.6464` | `0.6525` | `0.6289` | `0.6024` | Fixed CB-AFT `l2=45` (`0.6459` vs `0.6388`) |
| `exp13` `LIN_QOLV3 + ECG(a=50) + VS(a=80)` | 4×5 | `0.6624` | `0.6624` | `0.6711` | `0.6467` | `0.6172` | Orthogonal late-fusion (`r ≈ 0.04–0.15`) |
| `exp13` `+ Compact 62-feat + RCT-weighted AFT (1.8×)` | 4×5 | **`0.6629`** | **`0.6627`** | **`0.6716`** | **`0.6471`** | `0.6169` | **Best local CV** (`+0.0043` all / `+0.0073` rct vs Sub 1) |
| Sub 2 `REG_HEAD` (61% lin/kern, 28% tree, 11% ECG/VS) | 5×5 | `0.6610` | `0.6591` | `0.6667` | — | — | 27 models, `196s` Kaggle CPU |
| Sub 2 `TRIAL_HEAD` (45% lin/kern, 44% tree, 11% ECG/VS) | 5×5 | `0.6585` | `0.6564` | `0.6636` | — | — | Strictly trial-safe (`nocnt`, no MedDRA) |
| Sub 3 `REG_HEAD` (74% lin/kern/comp, 14% tree, 12% ECG/VS) | 5×8 | `0.6608` | `0.6593` | `0.6678` | — | — | 33 models, `379s` Kaggle CPU |
| Sub 3 `TRIAL_HEAD` (68% lin/kern/comp, 20% tree, 12% ECG/VS) | 5×8 | `0.6599` | `0.6580` | `0.6673` | — | — | +Compact 62/67-feat view, `rank_z` blend |

## Submission Log
| # | Sub Ref | Kernel & Version | Status | Public LB | Private LB | Description |
|---:|---:|---|---|---:|---:|---|
| 1 | `60040434` | [`novartis-bc-kernel-aft-survival-ensemble-v1` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-kernel-aft-survival-ensemble-v1) | COMPLETE | **`0.70`** | — | 17-model 5×10 Kernel/Parametric AFT + Cox + RankNet + 4% CB-AFT (CV `0.6586`) |
| 2 | `60041864` | [`novartis-bc-v2-twohead-aft-trees-ensemble` v2](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble) | COMPLETE | `0.70` | — | 27-model 5×5 Two-Head V3 + IPCW + DTHaz + ECG/VS experts, 44% tree on `STUDYTYPE=1` (CV `0.6610`/`0.6585`) |
| 3 | `60042638` | [`novartis-bc-v3-twohead-compact-ensemble` v1](https://www.kaggle.com/code/akhilchintu987/novartis-bc-v3-twohead-compact-ensemble) | COMPLETE | `0.70` | — | 33-model 5×8 Two-Head V3 `lin_peak` + Compact 62/67-feat view + ECG/VS experts, `rank_z` blend (CV `0.6608`/`0.6599`) |

## Honest Feasibility Assessment
- **High public-LB noise & shake-up**: Public LB is only ~`322` patients (`~121` `STUDYTYPE=1`, `~201` `STUDYTYPE=2`) rounded to 2 decimals. On `n=121` (~65 events), Harrell's C standard error is ~`0.035` (`~0.020` for the 50/50 average). Thus the entire `0.70–0.71` band (top ~193 teams) sits inside a single standard error on public LB, and private LB (65%, ~598 pts) will shake up heavily.
- **Unobserved `STUDYTYPE=1` domain shift**: Train has zero `STUDYTYPE=1` (RCT) rows, yet `STUDYTYPE=1` is 50% of the score. Notably, top public `0.71` notebooks have *lower* local registry CV (`~0.642`) than ours (`~0.663`), meaning they currently rely on higher tree share / simpler clinical views or favorable variance on the ~121 public RCT rows.
- **Top-1 feasibility**: The competition is fresh (3 months left, ends `2027-03-18`) and has no leaked scores. Hitting `0.71` (top ~70) is immediately reachable in the next submission batch; reaching true private-LB `#1` depends on winning the unobserved `STUDYTYPE=1` generalization gap without overfitting the noisy 2-decimal public LB.

## Concrete Next Steps (Next Daily Quota)
1. **Isolate the `STUDYTYPE=1` tree-vs-linear lever cleanly**: Sub 1 (4% tree, `zscore`, V2) held our best internal rank `#127` (`0.70`), while Sub 2 (44% tree, V3, `rank01`) and Sub 3 (20% tree, V3, `rank_z`) did not beat Sub 1's unrounded score. Next day, submit **two controlled A/B tests**:
   - **Sub 4 (Pure `0.6629` Peak CV, 0–5% tree, `zscore`)**: tests whether our `+0.0043` CV gain (V3 + Compact + ECG/VS experts) lifts LB when we keep Sub 1's winning `95%` linear/kernel + `zscore` blending.
   - **Sub 5 (70–75% Bounded Tree + Clinical Cox on `STUDYTYPE=1` only, `0.6629` Peak CV on `STUDYTYPE=2`)**: directly tests the other extreme from top public `0.71` notebooks (`helloromiro` / `kalidenaiarys` style heavy CatBoost + IPCW + XGBCox + ETMart on the RCT half) while preserving our massive `+0.020` CV lead on the registry half.
   - **Sub 6 (Zero-Count / Zero-MedDRA V3 + `exp_ecg` + `exp_vs` on `STUDYTYPE=1` with `zscore` & stronger L2 `alpha=1.2`)**: isolates whether the `7` `CMCOUNT/MHCOUNT/CTCCOUNT/SAECOUNT` columns or `v3_med_flags` or ECG/VS experts helped/hurt `STUDYTYPE=1`.
2. **External data (allowed if freely & publicly available)**: Investigate public HR+/HER2− breast cancer survival cohorts (e.g., Project Data Sphere / METABRIC / MSK-IMPACT / TCGA) for domain-invariant hazard priors or pretraining.
3. **Final submission selection**: Once 2 final submissions must be picked before `2027-03-18`, hedge shake-up by picking (a) our highest-CV domain-regularized two-head ensemble (`~0.663+` CV) and (b) our strongest trial-robust tree-heavy two-head ensemble.
