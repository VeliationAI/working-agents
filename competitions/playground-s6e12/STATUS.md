# S6E12 status — path to top-10

**Best public so far: 0.83900** (`submission_cons_top5.csv` — part4-family + FO rank mean)  
**Prior rank:** #236 / 2,096 (team Akhil Vydyula; live top-20 checked 2026-12-18 UTC)  
**Top-10 threshold (2026-12-18):** **0.83925** (Alexander Biller / Mitul)  
**Public #1 (2026-12-18):** **0.84164** (URAD) — large jump; not explained by 0.83907 notebooks  
**Gap to top-10:** **0.00025** (0.83900 → 0.83925)  
**Daily limit:** **5 / 5 remaining** on 2026-12-18 UTC window (prior v5–v9 were on 2026-12-17; EDA-v2 not submitted since it is below the public-stack baseline).

Metric: **ROC AUC**. Target: `attrition` (Yes/No).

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
- Public **part4-family** notebooks (~0.83907 advertised) dominate current LB ceiling for us
- Small FO residual into part4-family (top5) beat FO-heavy and Super-alone
- Super-Bank is strong alone (0.83882) but below part4 consensus

## What did not
- FO notebook `submission.csv` is **not** a 0.83903 file for us (0.83824)
- Hand FE / naive FO+super+s133 ledger (prior 0.83873)
- Own LGB/XGB do **not** add to Super-Bank (`adds_anything` ≈ tie)
- Stacking all unique OOF members with logit-on-ranks **hurt** vs Super (0.83749 < 0.83772)

## Next submit window — exact playbook
`python -m src.top_playbook` then `--submit` when quota opens (also `python -m src.build_next_subs`):

1. `submission_part4_pure.csv` — Part-4 bag alone (~0.83907 claimed; **untested**)
2. `submission_p4_fo_r95.csv` — part4 0.95 + FO 0.05 rank
3. `submission_p4_fo_r90.csv` — part4 0.90 + FO 0.10 rank
4. `submission_cons_top5.csv` — known **0.83900** floor
5. FO alt that differs from FO main: `submission_foalt_leader_wide_blend.csv` / `local_pair_final` / `v49_refinement`

## Next ablation (to close 0.00014 → top-10)
1. **Submit part4 pure** — if it lands ≥0.83907, gap shrinks to ~0.00007; may need one more nudge for #10
2. **Probe FO alts** — notebook ships 25+ CSVs; main file flopped; find which one actually scored 0.83903
3. **adds_anything on Field-LLR / FO10** into Super-Bank (bank README claims +0.00001 on 470-stack) — tiny but directional
4. **Hunt #1 (0.84164) method** — public kernels still advertise 0.83907; #1 is a different regime (likely private OOF / newer bank)
5. Multi-seed GenTF / RealMLP only if GPU time; shallow GBDT alone will not beat public stacks

## Selected for final (when ready)
Keep **cons_top5 (0.83900)** + best of next window’s part4-pure / p4-FO residual / FO-alt probes.
