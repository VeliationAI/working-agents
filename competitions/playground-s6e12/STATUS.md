# S6E12 status — path to #1

**Best public so far: 0.83936** (`submission_mzishran_083936.csv`, ref `60170759`, 2026-12-20 14:36 UTC)  
**Live rank:** **#30** (checked 2026-12-20 20:06 UTC)  
**Public #1:** **Some Blend `0.84256`**  
**Public #3 / submit bar:** **URAD `0.84164`**  
**Gap to #3:** **0.00228** LB  
**Daily limit:** **2 / 5 used** on 2026-12-20 UTC.  
**Submit gate:** do **not** submit until a candidate can score **top 3** (`>= 0.84164` on the live public board).

Metric: **ROC AUC**. Target: `attrition` (Yes/No).

## D20 alternative models (`2026-12-20 22:10 UTC`)
See `reports/alt_models_d20.md`. **0 competition submissions.** Top-3 gate still holds.
- TabPFN-4 API OOF from Philipp Singer: solo **0.836226**, nested vs `v20_pure` **0.838118** (`-0.000002`, 0/5).
- TabICLv2 from Hugging Face, context = 5,000 original rows: solo **0.825334**, nested delta **+0.000000**.
- H2O AutoML 5-fold: solo **0.833479**, nested delta **+0.000000**. Every fold selected a stacked ensemble.
- DistilBERT text classification 5-fold: solo **0.828694**, nested delta **+0.000000**.
- TabICLv2 5-fold on competition folds is still running on Kaggle.
- ChatGPT was not called because no OpenAI API key is available.
- Live public score remains **0.83936**. Public #1 is **0.84256**. Top-3 bar is **0.84164**.

## D20 notebooks (`2026-12-20 20:10 UTC`)
**0 competition submissions.** Top-3 gate still holds.
- Public replay: [s6e12-public-083936-verified-replay](https://www.kaggle.com/code/akhilchintu987/s6e12-public-083936-verified-replay) wrote SHA-256 `203ee8f7…`, matching the scored `0.83936` file.
- Honest OOF audit: [s6e12-honest-oof-audit-d20](https://www.kaggle.com/code/akhilchintu987/s6e12-honest-oof-audit-d20) reproduced `v20_pure` **`0.838120`**. Best nested add is GPT-2 `+0.000002` (3/5).
- YDF notebook patched so Random Forest trains on the train fold only. Version 3 is running.
- Live board: `#1` is now Some Blend `0.84256`. Top-3 bar remains `0.84164`.

## Submit gate (`2026-12-20 18:15 UTC`)
User instruction: **do not submit until we get a top 3 score**. Current top 3 bar is **`0.84164`**. Live best remains `0.83936`. No new submissions under this gate.

## D20 evening recon (`2026-12-20 17:53 UTC`)
See `reports/recon_d20_evening.md`. **0 submissions.**
- Live score remains **`0.83936`**. Rank slipped `#17` → `#25`. `#1` is now **`0.84242`**. Gap **`0.00306`**.
- Public notebook ceiling is still `0.83936`. Nearby public files differ from ours by mean `|dRank|` `74–393`.
- GIRAFFE v6 (`0.837522`) and upper-risk gating do not beat `v20_pure` `0.838120`. Residual LGBM on v20 is `0.838093` (`-0.000028`, 1/5).
- 0.84 teams still have no public method. Hold remaining daily slots.

## D20 afternoon recon (`2026-12-20 14:37 UTC`)
See `reports/recon_d20_afternoon.md`. **1 submission.**
- Live score **`0.83936`** (ref `60170759`). Rank `#72` → `#17`. Gap to `#1` is **`0.00289`**.
- Public pack moved to `0.83936` via residual-rank fusion. Submitted the scored `mzishran` V23 file (SHA-256 `203ee8f7…`).
- Honest OOF still peaks at `v20_pure` **`0.838120`**. New GPT-2 / GenTF / RealMLP / GIRAFFE v5 / YDF members do not beat it. YDF RF `0.890781` is validation-fold leakage.
- 0.84 teams still have no public method. Public blends cannot close `#1`.

## D20 FE / augmentation / residual EDA (`2026-12-20 05:46 UTC`)
See `reports/fe_aug_eda_d20.md`. **0 new submissions.**
- Residual EDA on `v20_pure` still tracks survey scores, especially `engagement_score` and `burnout_score`.
- Five GPU XGB runs: raw, orig weight 1/3, and 63-col FE with orig weight 1/3. Best solo OOF `0.836007`. Best nested blend vs `v20_pure` is `0.837920` (`-0.000200`, 3/5).
- Submit gate failed. Live best remains `0.83925`.

## D20 gap analysis (`2026-12-20 03:10 UTC`)
See `reports/recon_d20.md` and `reports/analyze_d20_gap.md`. **0 submissions.**
- Live score remains **`0.83925`**. Rank slipped `#23` → `#26` as more teams matched or passed `0.83925`. `#1` is unchanged.
- 0.84 teams still have **no public method**. Discussion `769820` remains at 0 comments. Public kernel ceiling is still `0.83925`; katsudonchan `0.83925` is MD5-identical to goodpjw.
- The live `0.83925` file has **no OOF**. Residual work used `Part4_v35` OOF `0.837823` vs train labels. Mid-risk bands still hold most pair errors. Generator burnout/WLB residuals and DGP 3-leaf LGBM do **not** beat `Part4_v35` (ridge `-0.000096`, 0/5; DGP nested `-0.000001`).
- New honest OOF: amanatar `v20_pure` **`0.838120`**, fold match `1.000000`, beats `Part4_v35` on **5/5** folds, nested blend `0.838123`. This is above nested local best `0.837890`. denpugovkin `Davut_shift` is `0.837953` (5/5) but author-screened.
- `v20_pure` is prepared locally as `submissions/submission_amanatar_v20_pure.csv` and **not submitted**. Super-Bank offset maps `0.838120` to about `0.83922`, below live `0.83925`. amanatar themselves keep `v20` as pure CV and use a public-leader blend for the `0.83924+` path.
- Still running: Kaggle Gemma-3 270M LoRA v5; Kaggle YDF. Next #1 step is a new generator-inversion model on top of `v20_pure`, not another public blend.

## Evening attempt 2026-12-19 23:17 UTC
See `reports/recon_d19_evening.md` and `reports/goodpjw_artifacts_d19.md`.
- 0.84 teams still have **no public method**. Discussion `769820` remains at 0 comments.
- Refreshed goodpjw artifacts: best solo `gtf_big_s22` **`0.836940`**, nested add vs Part4 **`+0.000000`**.
- Running: local **GenTF-Base** on RTX 4050; Kaggle **Gemma-3 270M LoRA v5**; Kaggle **YDF**. Submissions still held.
- Submitted on 2026-12-20 UTC: `submission_part4_083925_prepared.csv` scored **`0.83925`** (ref `60139138`). Rank moved from `#153` to `#23`.
- Plan Steps 1-4 executed in `reports/plan_steps_1_4.md`. Frozen honest baseline is `Part4_v35` OOF `0.837823`, not own-model `0.836941`. Public GenTF d192/d256 members score `0.83683–0.83694` and do not beat the baseline. Local GenTF-Base aborted at pretrain epoch 8/8.

## Completed 2026-12-19 — GenTF-Small and 403-model OOF audit
- **Local GenTF-Small** (`reports/gentf_s6e12_report.md`): joint OOF **`0.835808`**. vs `Part4_v35` (`0.837823`): gen `+0.000000`, disc/joint `-0.000002`. vs own `av_plus_prev_own` (`0.836941`): disc `+0.000038` (4/5). **Not submitted.**
- **403-model audit** (`reports/audit_oof_banks_d19.md`, runtime `6900s` CPU): `403/403` valid, fold match `1.000000`. Best nested pair is **`Part4_v35` + `sb393_stack` = `0.837890`** (`+0.000067`, 5/5). Greedy all-pool nested OOF **`0.837876`** (`+0.000053`; bootstrap 90% CI `[-0.000035, +0.000151]` includes 0). Candidate CSV saved locally and **not submitted** — mapped LB is still under the live `0.83907` and far from #1.

## Akhil Vydyula Playbook Run (2026-12-19 UTC)
See `reports/akhil_vydyula_s6e12_report.md` and `reports/akhil_vydyula/01–04_*.png` (`src/av_features.py`, `src/av_dl.py`, `src/av_run.py`; RTX 4050 Laptop GPU, `64.2 min`).
- **Screening (150k 3-fold):** `32` collinear pairs (`|r|>0.995`) dropped; outlier clipping `p01_999` (`0.831470`) beat `none` (`0.831445`) & `iqr` (`0.831392`); `scale_pos_weight=1.0` calibrated prior matched AUC (`0.831445` vs `0.831461` sqrt) with far better LogLoss (`0.3550` vs `0.3895`/`0.5050`). Greedy forward block selection kept **`B0_raw` + `B1_orig_aug` (`+0.000192`) + `B2_clean_outliers` (`+0.000051`)** = **`34` final cols** (rejected `B3..B8`).
- **Full 5-fold (`StratifiedKFold(5, seed=42)`):** `xgb_av_d4` **`0.836214`**, `xgb_av_d2` `0.836119`, `cat_av_d4` **`0.836119`** (`+0.00012` vs `cat_eda_v2_d4` with only 34 cols), `optuna_xgb_av` `0.836119` (12 trials, 200k), `lgb_av_l7` `0.836071`, custom PyTorch **`dl_tok_dcn_res`** **`0.835004`** (peaked epoch 2 — needs stronger regularization/lower LR), `logreg_gam_av` `0.832111`. FLAML (120s, 200k holdout): `xgboost` `0.830848`. (`autogluon`, `interpret`, `pytabkit` not installed.)
- **Nested stacks & `adds_anything`:** `av_stack_logit` = **`0.836618`**; **`av_plus_prev_own` (21 own models) = `0.836941`** (**new best own OOF**, `+0.000161` vs `blend_all_own` `0.83678`). Against `Part4_v35` (`0.837823` OOF SOTA): **`+0.000000`** (confirming `asteriospanoras`'s finding that only causal **GenTF** transformers add orthogonal signal beyond the `0.8378` stack).
- **Submission:** Saved & verified `submissions/submission_akhil_vydyula_v1.csv` (`299,867` rows, 0 NaNs, mean `0.17839`). **Not submitted** (`5/5` held — `0.836941 < 0.90` gate).

## EDA & EDA-v2 Ablation (2026-12-18)
See `reports/eda_summary.md` and `reports/eda/01–04_*.png` (`src/run_eda.py`).
- **Key findings:** `699,689` train / `299,867` test / `5,000` `orig_2026` rows, **0 nulls**, **0 exact duplicates / overlaps**, adversarial val AUC = **`0.49946`** (max KS `0.00267`), `id` AUC = **`0.49942`**. Target `Yes` = `17.792%` (`orig_2026` `17.900%`).
- **Discrete vocabulary & staircase jumps:** 26/27 features have `≤320` unique exact values (only `monthly_income` has `5,446`). Top univariate OOF-TE AUC: `engagement_score` (`0.77828`), `burnout_score` (`0.77821`), `manager_support_score` (`0.71344`), `work_life_balance_score` (`0.68098`), `overtime_hours_per_week` (`0.66412`). Largest non-monotonic gains (`OOF-TE − Raw`): `years_since_promotion` (`+0.00351`), `commute_minutes` (`+0.00261`), `perceived_ai_job_risk` (`+0.00194`).
- **Bimodal commute & synthetic artifacts:** Sharp split at `commute_minutes <= 12` (`Remote` `11.26%` vs `23.26%`; `Hybrid` `9.57%` vs `17.17%`; `Onsite` `12.99%` vs `23.86%`). `years_since_promotion > years_at_company` (876 rows) has `26.60%` vs `17.78%` attrition. `orig_2026` value-level attrition rates strongly track train (`r = +0.83` to `+0.99`).
- **EDA-v2 (`src/train_eda_v2.py`, 244 features):** Exact same `StratifiedKFold(5, shuffle=True, random_state=42)`. Strictly leak-free nested inner-5-fold OOF TE (all 27 exact tokens + `mi_bin100` + 18 EDA pairs), independent `orig_2026` TE/counts/novelty, full train+test `log1p` frequency encoding, bimodal/boundary/anomaly flags, domain ratios, and feature-only group diffs.

| Model / Blend | Features | OOF AUC | Δ vs Prior Best Own |
|---|---|---:|---:|
| `prior_glm` | 27 | 0.83143 | −0.00487 |
| **`logreg_tok_v2`** (sparse OHE GAM) | ~16.8k tokens | **0.83248** | **+0.00105 vs prior_glm** |
| `prior_cat_tok` | 27 | 0.83472 | −0.00158 |
| **`cat_eda_v2_d4`** (CatBoost GPU) | 244 | **0.83600** | **+0.00127 vs prior_cat** |
| `lgb_base_natcat` (fast ablation) | 27 | 0.83606 | −0.00024 |
| `lgb_eda_v2_l7` (fast `lr=0.07, bin=63`) | 244 | 0.83613 | +0.00007 vs `lgb_base_natcat` |
| `prior_lgb` (`lr=0.02, bin=255, +orig`) | 27 | 0.83619 | −0.00011 |
| `xgb_base_natcat` (GPU ablation) | 27 | 0.83620 | −0.00010 |
| `xgb_eda_v2_d4` (GPU, fast) | 244 | 0.83621 | −0.00009 |
| `prior_xgb` (`lr=0.03, d2, +orig`) | 27 | 0.83630 | baseline |
| `prior_own` 4-model LR-logit blend | — | 0.83634 | +0.00004 |
| **`xgb_eda_v2_d2`** (GPU, `d2`) | 244 | **0.83648** | **+0.00018** (+0.00028 vs `xgb_base_natcat`) |
| **`blend_eda_v2_only`** (5 models, nested LR-logit) | — | **0.83661** | **+0.00031** |
| **`blend_all_own`** (8 models, nested LR-logit) | — | **0.83678** | **+0.00048** (+0.00044 vs `prior_own`) |
| `stack133` public (LB `0.83884`) | — | 0.83744 | +0.00114 |
| `Super-Bank 352` public (LB `0.83882`) | — | 0.83772 | +0.00142 |
| `Super-Bank 352 + EDA-v2` (nested LR-logit) | — | 0.83771 | −0.00001 vs Super-Bank |

- **Submission status:** `submissions/submission_eda_v2.csv` generated & verified (`299,867` rows, 0 NaNs, range `[0.00069, 0.96683]`, mean `0.17814`). **Not submitted** because `0.83678` OOF (own) and `0.83771` OOF (Super-Bank+EDA-v2) do not beat the `0.83772` Super-Bank OOF / `0.83900` LB (`submission_cons_top5.csv`) ceiling.

## Own model CV (full-data OOF)
| Member | OOF AUC |
|---|---|
| Super-Bank 352 nested stack | **0.83772** |
| stack133 public | 0.83744 |
| Field-LLR (FO10 + token LR) | 0.83721 |
| FO10 mean | 0.83698 |
| Own XGB shallow | 0.83630 |
| Own LGB shallow + original | 0.83619 |
| Own CatBoost value-token | 0.83472 |

Logistic-on-ranks of Super+s133+FieldLLR+GIRAFFE+own: **OOF 0.83749** (worse than Super alone — collinear, skip).

## Submit log (2026-12-18 UTC)
| Slot | Ref | File | Description | Public LB | Status |
|---:|---|---|---|---:|---|
| 1 | `60075673` | `submission_part4_pure.csv` | v10 part4 pure (265-OOF GenTF bag, ~0.83907 family) | **0.83907** | COMPLETE |
| 2 | `60075713` | `submission_p4_fo_r95.csv` | v11 part4 0.95 + FO 0.05 rank blend (playbook #2) | 0.83905 | COMPLETE |
| 3 | `60075758` | `submission_part4_family_adapt.csv` | v12 part4-family 0.80 + adaptive2 (0.83905) 0.20 rank blend | **0.83907** | COMPLETE |
| 4 | `60075778` | `submission_foalt_v49_refinement.csv` | v13 FO alt `v49_refinement` pure (playbook #5 probe, `corr_p4=0.99985`) | 0.83897 | COMPLETE |
| 5 | `60075828` | `submission_adaptive_p4f72_ad20_v4908.csv` | v14 adaptive rank blend: `0.72 p4_family + 0.20 adaptive2 + 0.08 fo_v49` | **0.83907** | COMPLETE |

*Note:* `submission_p4_fo_r90.csv` (playbook #3) and `submission_cons_top5.csv` (playbook #4, already submitted as v6) were intentionally skipped after Slot 2 confirmed `fo_main` monotonically degrades `part4_pure` (`0.83907` → `0.83905` at 5%, `0.83900` at 20%, `0.83889` at 40%, `0.83824` at 100%).

## Submit log (2026-12-17)
| File | Public LB | Note |
|---|---|---|
| `submission_cons_top5.csv` | **0.83900** | Best — part4/hal/giraffe_v4/who + FO |
| `submission_p4_fo_r60.csv` | 0.83889 | part4 0.60 + FO 0.40 |
| `submission_stack133.csv` | 0.83884 | prior best (Dec 14) |
| `submission_super_only.csv` | 0.83882 | first Super-Bank submit |
| `submission_fo_pure.csv` | **0.83824** | FO main CSV ≠ advertised 0.83903 |
| `submission_fo_super_r90.csv` | 0.83835 | FO-heavy residual hurt |

## What worked
- Public **part4-family** pure (`submission_part4_pure.csv`) hit **`0.83907`** (+0.00007 over `cons_top5`)
- Blending **`adaptive-2-samet-gentf-0-83905`** at 20% (`submission_part4_family_adapt.csv`, `corr_p4=0.999991`, `mean|dRank|=265.5`) held **`0.83907`** despite substantial diversity (unlike `fo_main` which dropped `-0.00002` at just 5%)
- **FO alt `v49_refinement`** scored **`0.83897`** (+0.00073 vs `fo_main` `0.83824`), confirming `fo_main` is an outlier inside the FO notebook output
- **3-way adaptive rank blend** (`submission_adaptive_p4f72_ad20_v4908.csv`: `0.72 p4_family + 0.20 adaptive2 + 0.08 fo_v49`) held **`0.83907`** (`corr_p4=0.999988`) and serves as a strong, diverse final-selection candidate alongside pure `part4`
- Super-Bank is strong alone (`0.83882`) but below part4 consensus and `v49_refinement`

## What did not
- FO notebook `submission.csv` (`fo_main`) is **not** a `0.83903` file (`0.83824`) and **monotonically hurts** `part4_pure` even at 5% weight (`0.83907` → `0.83905`)
- Note: `part4_pure`, `part4_hal_only`, `who`, and `nontree` notebook outputs all have `corr_p4 = 1.000000` (`(1-r)*1e5 = 0.00`); `giraffe_v4` is `0.999998` (`mean|dRank|=109.9`) with residual orthogonal to `adaptive2` (`r=+0.052`)
- Hand FE / naive FO+super+s133 ledger (prior 0.83873)
- Own LGB/XGB do **not** add to Super-Bank (`adds_anything` ≈ tie)
- Stacking all unique OOF members with logit-on-ranks **hurt** vs Super (0.83749 < 0.83772)

## Live Recon & Audit (2026-12-19 UTC) — Read-Only
See `reports/recon_d19.md` (outputs saved to `data/nb_out_d19/`, raw dumps in `models/recon_d19_*.json`). **0 submissions made**; Step 3 cancelled per user override (**5 / 5 quota held pending user-set 0.90 CV gate**).
- **New public LB ceiling (`0.83918`, +0.00011 vs `0.83907`):** `goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918` (97 votes), `mikeyu2026/s6e12-beyond-the-three-way-tie-lb-0-83918`, `katsudonchan/road-to-20th-0-83918-s6e12-public-lab`, and `sameershaikh27/employee-attrition-blend-anatomy`. 17 teams are tied at `0.83918` (#16–#32).
- **Rank-collapse & overfitting warning:** `goodpjw2008`, `katsudonchan` (exact MD5 `bb5a0593cd64`), and `mikeyu2026` have **exact rank identity** (`Spearman = 1.0000000`, `mean|dRank| = 0.0`). `beyond-the-three-way-tie` reaches `0.83918` via a **9-file local quadratic affine blend with large negative weights** (`Part 4 v28 = -0.954`, `Part 4 v27 = -0.592`) fit directly to displayed 5-decimal public LB scores (no matching OOF). `blend-anatomy` is `mean|dRank| = 304.2` away.
- **New verified OOF SOTA (`0.837823`):** `denpugovkin/attrition-can-catboost-confirm-a-glm-shift/oof.parquet` (100% exact fold & ID match to `StratifiedKFold(5, seed=42)`) achieves **`0.837823`** (`Part4_v35`, `+0.000103` vs `Super-Bank 352` `0.83772`, `+0.000043` vs `who` `0.83778`); `Part4_v35 + 0.05 glm` (rank) hits **`0.837824`**. `denpugovkin/attrition-one-gentf-update-on-two-rankings` `Part4_v33` hits `0.837800`. Note: both notebooks' `submission.csv` (`0.83915`) add an extra public-LB-tuned step without matching OOF (`rho(Part4_v35, submission.csv) = 0.99905`).
- **Updated datasets:** `dariushafshar/s6e12-oof-super-bank` updated `2026-12-17T16:36 UTC` to **393 models, one split** (`1,616 MB`; local copy is `2026-12-13`, 352 `in_stack`). Also updated: `goodpjw2008/s6e12-attrition-series-artifacts` (149.2 MB), `superduperspacezebra/s6e12-giraffe-pure-oof-bank` (98.0 MB), `realvisheshbhardawaj/s6e12-0-83914-rank-blend-reproduction-assets` (9.7 MB), `amanatar/s6e12-5fold-canonical-oof-bank` (93.8 MB). No v2 of `employee-attrition-and-hr-analytics-2026`.
- **Discussion takeaways:** Empirical `LB ≈ OOF + 0.0011 ± 0.0002` (thread `769787`); mixing mismatched fold splits inflates OOF (`+0.00016`) while barely moving LB (`+0.00002`). Public LB paired-difference noise floor ≈ `0.0001–0.0002` (thread `769344`). No public explanation yet for `#1–#5` (`0.84007–0.84164`; thread `769820` has 0 replies).

## Next submit window — 2026-12-19 UTC (5 / 5 held)
**HOLD:** Do not spend a daily slot on the bank-audit blend (`nested OOF 0.837890`). It does not beat the current public LB `0.83907` and cannot reach #1. Submit only a candidate that is both locally honest and capable of beating the live leaderboard path.

## Next ablation (to close 0.00021 → top-10)
1. **Hunt #1 (0.84164) / #10 (0.83928) method** — public kernels cap at `0.83907`; breaking into top-10 requires a genuinely new signal (post-processing, newer OOF bank, synthetic-data artifact/leak, or high-diversity neural/foundation model)
2. **Probe closer FO alts** — `v49_refinement` already hit `0.83897`; check `giraffe_family_contrast` / `frontier_extension` / `orthogonal_peer_contrast` (`(1-r)*1e5 = 5.7–11.6`)
3. **adds_anything on Field-LLR / FO10** into Super-Bank (bank README claims +0.00001 on 470-stack) — tiny but directional
4. Multi-seed GenTF / RealMLP only if GPU time; shallow GBDT alone will not beat public stacks

## Selected for final (when ready)
Keep **`submission_mzishran_083936.csv` (`0.83936`, ref `60170759`)** as the live public pick, plus honest CV file **`submission_amanatar_v20_pure.csv`** (OOF `0.838120`) if a second slot is needed for private shakeup.
