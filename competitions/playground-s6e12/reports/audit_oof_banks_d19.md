# S6E12 OOF bank audit (d19)

CPU-only audit of the noir1112 prediction bank and the dariushafshar super-bank.
Canonical split: `StratifiedKFold(5, shuffle=True, random_state=42)` on 699,689 training rows.
Runtime: 8915.9s. **Submissions made: 0.**

## Dataset inventory

- `data/oof_banks_d19/noir1112/`: 23 files, 9 OOF models parsed.
- `data/oof_banks_d19/super_bank_393/`: 951 files; shared OOF 393, shared test 393, other-fold OOF 78.
- Super-bank `folds_skf5_seed42.npy` match vs canonical folds: 1.000000.
- Models parsed: 480. Models rejected for integrity/split issues: 0.
- No candidate failed the row-count, finiteness, non-constant, id-alignment, or matching-test checks.
- Alternate-split members retained for audit but excluded from the primary stack: 78 other-fold models.
- Statistical / alignment flags: 102 models carry at least one detector flag (declared alternate split counts as a flag).
- Known alternate-split or 10-fold/seed-named models: 78, of which 78 were flagged.
- Part4_v35 OOF AUC 0.837823. Fold-mean rank shift 0.003371. Rare monthly_income target correlation 0.41733924274940265. Rare-token target correlation 0.43275546350678656.
- Part4_v35 is the anchor. Its residual against itself is zero, so it is not rejected by the self chi-square check. Detector thresholds are set from the shared-bank residual distribution relative to Part4_v35.
- Own best check `oof_av_stack.npy` OOF AUC 0.836941 (reference 0.836941).

## Rare-family spotlight

| Family | Count | Best solo AUC | Best model | Best nested Δ vs Part4_v35 |
|---|---:|---:|---|---:|
| EBM | 15 | 0.836396 | `georgymamarin_ebm_ga2m_30pairs` | +0.000000 |
| FT-Transformer | 3 | 0.834101 | `georgymamarin_token_tf_bestepoch` | +0.000000 |
| GenTF | 44 | 0.837110 | `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s` | +0.000013 |
| RealMLP | 39 | 0.837002 | `subodhdahal_realmlp_intcat_s6e12_5f3s` | +0.000000 |
| TabM | 8 | 0.836560 | `dimitriostsiakoulias_m012_tabm_b4_k3` | +0.000000 |

No models matched: TabPFN, TabICL, LLM/GReaT, NAM, PyTabKit, AutoGluon.

## Top 20 solo models

| Model | Source | Family | Solo AUC | Fold min | Fold max | Fold std | Rank corr vs Part4_v35 | Flags |
|---|---|---|---:|---:|---:|---:|---:|---|
| `superduperspacezebra_giraffe_v4_pure_nested` | super_bank_393 | Giraffe | 0.837370 | 0.836582 | 0.838106 | 0.000500 | 0.99831 |  |
| `superduperspacezebra_giraffe_clean_glm94` | super_bank_393 | Giraffe | 0.837231 | 0.836450 | 0.837966 | 0.000505 | 0.99780 |  |
| `sametsssx_fieldllr_lr` | super_bank_393 | FieldLLR | 0.837211 | 0.836411 | 0.837952 | 0.000523 | 0.99752 |  |
| `subodhdahal_glm_boost_p16_10f3s` | super_bank_393 | GLM/GAM | 0.837208 | 0.836304 | 0.837863 | 0.000522 | 0.99785 |  |
| `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s` | super_bank_393 | GenTF | 0.837110 | 0.836069 | 0.837944 | 0.000625 | 0.99702 |  |
| `subodhdahal_gentf_d256_l6_e20_random_k32_5f3s` | super_bank_393 | GenTF | 0.837095 | 0.836053 | 0.837950 | 0.000629 | 0.99721 |  |
| `superduperspacezebra_giraffe_hybgen1m_fieldllr` | super_bank_393 | GenTF/Hybrid | 0.837091 | 0.836359 | 0.837691 | 0.000446 | 0.99713 |  |
| `superduperspacezebra_our10_k34_lgb_hpvte_nll_et_d5` | super_bank_393_other_folds | LightGBM | 0.837071 | 0.836177 | 0.837782 | 0.000530 | 0.99706 | declared_or_named_alt_split |
| `shahriarahmedseam_own10_hier_glm_lgb_l4` | super_bank_393_other_folds | GLM/GAM | 0.837052 | 0.836138 | 0.837730 | 0.000523 | 0.99753 | declared_or_named_alt_split |
| `superduperspacezebra_our10_k34_xgb_hpvte_nll_d3` | super_bank_393_other_folds | XGBoost | 0.837047 | 0.836142 | 0.837826 | 0.000546 | 0.99704 | declared_or_named_alt_split |
| `superduperspacezebra_our10_k9_lgb_hpvte_et_d5` | super_bank_393_other_folds | LightGBM | 0.837046 | 0.836228 | 0.837705 | 0.000499 | 0.99725 | declared_or_named_alt_split |
| `superduperspacezebra_our10_k52_lgb_parzen_knn_et_d4` | super_bank_393_other_folds | LightGBM | 0.837042 | 0.836125 | 0.837734 | 0.000521 | 0.99697 | declared_or_named_alt_split |
| `shahriarahmedseam_own10_hier_glm_xgb_d3` | super_bank_393_other_folds | GLM/GAM | 0.837023 | 0.836096 | 0.837696 | 0.000535 | 0.99756 | declared_or_named_alt_split |
| `subodhdahal_gentf_d192_l4_e6_driver_jr_5f5s` | super_bank_393 | GenTF | 0.837020 | 0.836268 | 0.837679 | 0.000473 | 0.99695 |  |
| `subodhdahal_gentf_d192_l4_e20_random_k32_5f6s` | super_bank_393 | GenTF | 0.837019 | 0.836001 | 0.837909 | 0.000624 | 0.99706 |  |
| `superduperspacezebra_our10_k9_lgb_hpvte_gam_d4` | super_bank_393_other_folds | GLM/GAM | 0.837017 | 0.836116 | 0.837807 | 0.000559 | 0.99730 | declared_or_named_alt_split |
| `superduperspacezebra_our10_k52_xgb_parzen_knn_d4` | super_bank_393_other_folds | XGBoost | 0.837012 | 0.836075 | 0.837740 | 0.000544 | 0.99699 | declared_or_named_alt_split |
| `superduperspacezebra_our10_k9_lgb_hpvte_gam_d3` | super_bank_393_other_folds | GLM/GAM | 0.837008 | 0.836075 | 0.837769 | 0.000563 | 0.99724 | declared_or_named_alt_split |
| `subodhdahal_realmlp_intcat_s6e12_5f3s` | super_bank_393 | RealMLP | 0.837002 | 0.836163 | 0.837784 | 0.000545 | 0.99722 |  |
| `superduperspacezebra_our10_k42_lgb_hpvte_nll_l4` | super_bank_393_other_folds | LightGBM | 0.836998 | 0.836093 | 0.837725 | 0.000535 | 0.99692 | declared_or_named_alt_split |

## Top 20 adds_anything vs Part4_v35 (0.837823)

Nested 5-fold rank/probit blend `(1-w)*norm.ppf(rank(Part4_v35)) + w*norm.ppf(rank(candidate))`, weight chosen on the outer training folds only, `w` in `[0, 0.5]`. The table uses the exact nested pass.

| Model | Family | Nested Δ AUC | Weight w | Folds won | Rank corr | Best scale | Best-scale Δ | Flags |
|---|---|---:|---:|---:|---:|---|---:|---|
| `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s` | GenTF | +0.000013 | 0.114 | 5/5 | 0.99702 | rank | +0.000013 |  |
| `sametsssx_fo10_rev` | Other | +0.000012 | 0.088 | 4/5 | 0.99448 | rank | +0.000012 |  |
| `sametsssx_fo10_mean` | Other | +0.000012 | 0.110 | 4/5 | 0.99653 | rank | +0.000012 |  |
| `subodhdahal_gentf_d192_l4_e6_csv_jr_5f5s` | GenTF | +0.000010 | 0.100 | 5/5 | 0.99604 | rank | +0.000010 |  |
| `subodhdahal_gentf_d192_l4_e6_reversed_jr_5f5s` | GenTF | +0.000010 | 0.096 | 4/5 | 0.99605 | rank | +0.000010 |  |
| `dimitriostsiakoulias_m038_r1b_hybrid_rev_ema` | Other | +0.000009 | 0.080 | 4/5 | 0.99443 | rank | +0.000009 |  |
| `subodhdahal_gentf_d192_l4_e6_driver_rev_jr_5f5s` | GenTF | +0.000008 | 0.082 | 4/5 | 0.99565 | rank | +0.000008 |  |
| `dimitriostsiakoulias_m037_r1b_fast_d192_ema` | Other | +0.000008 | 0.080 | 4/5 | 0.99532 | rank | +0.000008 |  |
| `sametsssx_fieldllr_lr` | FieldLLR | +0.000007 | 0.104 | 3/5 | 0.99752 | rank | +0.000007 |  |
| `superduperspacezebra_giraffe_hybgen1m_drv_desc` | GenTF/Hybrid | +0.000007 | 0.058 | 3/5 | 0.99165 | rank | +0.000007 |  |
| `superduperspacezebra_giraffe_hybgen1m_mean` | GenTF/Hybrid | +0.000007 | 0.076 | 4/5 | 0.99538 | rank | +0.000007 |  |
| `subodhdahal_gentf_d256_l6_e20_random_k32_5f3s` | GenTF | +0.000007 | 0.090 | 4/5 | 0.99721 | rank | +0.000007 |  |
| `dimitriostsiakoulias_m028_r1b_causal_perm4` | Other | +0.000007 | 0.056 | 4/5 | 0.99198 | rank | +0.000007 |  |
| `superduperspacezebra_giraffe_hybgen1m_rev_csv` | GenTF/Hybrid | +0.000007 | 0.048 | 4/5 | 0.98993 | rank | +0.000007 |  |
| `sametsssx_fo10_csv` | Other | +0.000007 | 0.062 | 3/5 | 0.99133 | rank | +0.000007 |  |
| `superduperspacezebra_our10_k34_lgb_hpvte_nll_et_d5` | LightGBM | +0.000006 | 0.086 | 4/5 | 0.99706 | rank | +0.000006 | declared_or_named_alt_split |
| `superduperspacezebra_giraffe_hybgen1m_fieldllr` | GenTF/Hybrid | +0.000005 | 0.090 | 3/5 | 0.99713 | rank | +0.000005 |  |
| `subodhdahal_gentf_d192_l4_e20_random_k32_5f6s` | GenTF | +0.000005 | 0.082 | 4/5 | 0.99706 | rank | +0.000005 |  |
| `sametsssx_fo10_driver` | Other | +0.000004 | 0.048 | 4/5 | 0.99414 | rank | +0.000004 |  |
| `superduperspacezebra_our10_k52_lgb_parzen_knn_et_d4` | LightGBM | +0.000004 | 0.082 | 4/5 | 0.99697 | rank | +0.000004 | declared_or_named_alt_split |

## noir1112 models

All 9 noir1112 OOF files have an `id` column aligned with `train.csv`, 699,689 rows, and matching test files with 299,867 rows. Their folds match the canonical split after converting 1-based fold labels.

| Model | Family | Solo AUC | Nested Δ AUC vs Part4_v35 | Nested w | Folds won | Rank corr |
|---|---|---:|---:|---:|---:|---:|
| `noir1112_logreg_stack` | Linear | 0.836755 | +0.000000 | 0.000 | 3/5 | 0.99690 |
| `noir1112_xgb3_te_glm` | GLM/GAM | 0.836457 | +0.000000 | 0.000 | 3/5 | 0.99581 |
| `noir1112_lgb4_te_glm` | GLM/GAM | 0.836353 | +0.000000 | 0.000 | 3/5 | 0.99568 |
| `noir1112_lgb4_te` | LightGBM | 0.836204 | +0.000000 | 0.000 | 3/5 | 0.99535 |
| `noir1112_lgb4_raw` | LightGBM | 0.835869 | +0.000000 | 0.000 | 3/5 | 0.99435 |
| `noir1112_catboost` | CatBoost | 0.835841 | +0.000000 | 0.000 | 3/5 | 0.99405 |
| `noir1112_lgbm` | LightGBM | 0.835690 | +0.000000 | 0.000 | 3/5 | 0.99342 |
| `noir1112_glm_stair` | GLM/GAM | 0.834876 | +0.000000 | 0.000 | 3/5 | 0.98985 |
| `noir1112_glm_te` | GLM/GAM | 0.833792 | +0.000000 | 0.000 | 3/5 | 0.98755 |

None of the noir1112 models adds nested AUC to Part4_v35; each selected weight is 0.

## Greedy forward selection and nested stacks

Forward selection uses non-negative convex weights, step sizes 0.02 and 0.01, at most 25 additions, and stops when the selection score no longer improves by more than 1e-6. The reported AUC is the nested outer-fold prediction.

### Progression from Part4_v35

All nested steps are shown. The early stopping rule selected step 4 because the next step improved nested OOF by less than 1e-6, although later nested steps reached a slightly higher AUC.

| Step | Nested OOF AUC | Δ vs Part4_v35 | Fold std | Folds won |
|---:|---:|---:|---:|---:|
| 0 | 0.837823 | +0.000000 | 0.000579 | 3/5 |
| 1 | 0.837825 | +0.000002 | 0.000576 | 3/5 |
| 2 | 0.837828 | +0.000005 | 0.000575 | 4/5 |
| 3 | 0.837830 | +0.000007 | 0.000573 | 4/5 |
| 4 | 0.837832 | +0.000009 | 0.000574 | 5/5 |
| 5 | 0.837833 | +0.000010 | 0.000573 | 4/5 |
| 6 | 0.837835 | +0.000012 | 0.000571 | 4/5 |
| 7 | 0.837836 | +0.000013 | 0.000571 | 4/5 |
| 8 | 0.837835 | +0.000012 | 0.000572 | 4/5 |
| 9 | 0.837832 | +0.000009 | 0.000574 | 4/5 |
| 10 | 0.837835 | +0.000012 | 0.000574 | 4/5 |
| 11 | 0.837838 | +0.000015 | 0.000572 | 4/5 |
| 12 | 0.837838 | +0.000015 | 0.000572 | 4/5 |
| 13 | 0.837839 | +0.000016 | 0.000571 | 4/5 |
| 14 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 15 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 16 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 17 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 18 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 19 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 20 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 21 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 22 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 23 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 24 | 0.837838 | +0.000015 | 0.000571 | 4/5 |
| 25 | 0.837838 | +0.000015 | 0.000571 | 4/5 |

Chosen step from Part4_v35 by the stopping rule: 4, nested OOF 0.837832. Highest nested step in this progression: step 13, nested OOF 0.837839 (+0.000016). Selecting that later maximum after viewing nested scores would be optimistic, so it is reported only as part of the progression.

### Progression standalone (without Part4_v35)

| Step | Nested OOF AUC | Δ vs Part4_v35 | Fold std | Folds won |
|---:|---:|---:|---:|---:|
| 0 | 0.837211 | -0.000612 | 0.000523 | 0/5 |
| 1 | 0.837234 | -0.000589 | 0.000522 | 0/5 |
| 2 | 0.837256 | -0.000567 | 0.000520 | 0/5 |
| 3 | 0.837272 | -0.000551 | 0.000521 | 0/5 |
| 4 | 0.837285 | -0.000539 | 0.000524 | 0/5 |
| 5 | 0.837301 | -0.000522 | 0.000522 | 0/5 |
| 6 | 0.837315 | -0.000508 | 0.000520 | 0/5 |
| 7 | 0.837330 | -0.000493 | 0.000522 | 0/5 |
| 8 | 0.837341 | -0.000482 | 0.000522 | 0/5 |
| 9 | 0.837357 | -0.000466 | 0.000520 | 0/5 |
| 10 | 0.837370 | -0.000453 | 0.000519 | 0/5 |
| 11 | 0.837381 | -0.000443 | 0.000520 | 0/5 |
| 12 | 0.837388 | -0.000435 | 0.000522 | 0/5 |
| 13 | 0.837401 | -0.000422 | 0.000522 | 0/5 |
| 14 | 0.837409 | -0.000414 | 0.000526 | 0/5 |
| 15 | 0.837419 | -0.000404 | 0.000524 | 0/5 |
| 16 | 0.837425 | -0.000398 | 0.000523 | 0/5 |
| 17 | 0.837436 | -0.000387 | 0.000522 | 0/5 |
| 18 | 0.837443 | -0.000380 | 0.000523 | 0/5 |
| 19 | 0.837453 | -0.000370 | 0.000523 | 0/5 |
| 20 | 0.837461 | -0.000362 | 0.000525 | 0/5 |
| 21 | 0.837467 | -0.000356 | 0.000525 | 0/5 |
| 22 | 0.837476 | -0.000347 | 0.000524 | 0/5 |
| 23 | 0.837483 | -0.000340 | 0.000525 | 0/5 |
| 24 | 0.837489 | -0.000334 | 0.000525 | 0/5 |
| 25 | 0.837496 | -0.000328 | 0.000525 | 0/5 |

Chosen standalone step: 25.

### Nested stack comparison

| Candidate | Nested OOF AUC | Δ vs Part4_v35 | Fold std | Folds won / 5 |
|---|---:|---:|---:|---:|
| Part4_v35 anchor | 0.837823 | +0.000000 | 0.000579 | — |
| greedy_from_part4 | 0.837832 | +0.000009 | 0.000574 | 5/5 |
| greedy_standalone | 0.837496 | -0.000328 | 0.000525 | 0/5 |
| logit_stack_with_part4 | 0.837827 | +0.000004 | 0.000559 | 3/5 |
| ridge_stack_with_part4 | 0.837635 | -0.000188 | 0.000620 | 0/5 |
| rank_stack_with_part4 | 0.837821 | -0.000002 | 0.000552 | 3/5 |
| logit_stack_standalone | 0.837601 | -0.000222 | 0.000547 | 0/5 |
| ridge_stack_standalone | 0.837430 | -0.000393 | 0.000562 | 0/5 |
| rank_stack_standalone | 0.837591 | -0.000232 | 0.000552 | 0/5 |

Best nested candidate among greedy selection and regularized stacks: **greedy_from_part4** at the stopping-rule step, nested OOF AUC **0.837832** (+0.000009 vs Part4_v35), fold std 0.000574, folds won 5/5. The nested blend with the super-bank stack below is higher.
For greedy_from_part4, public-LB-sized bootstrap of Δ AUC vs Part4_v35: n=59973, B=500, mean +0.000009, 95% CI [-0.000019, +0.000036], P(Δ>0)=0.718. The 95% bootstrap interval includes 0.


### Nested blend with the super-bank stack

The super-bank includes its own nested stack over 393 members, with OOF AUC 0.837836. A nested 5-fold rank/probit blend of Part4_v35 and that stack, with weight restricted to `[0, 0.5]`, scores **0.837893** (**+0.000070** vs Part4_v35), fold std 0.000571, and improves **5/5** folds. Fold weights on the stack: 0.50, 0.50, 0.48, 0.50, 0.50.

Public-LB-sized bootstrap, n=59,973, B=500: mean +0.000074, 95% CI [-0.000029, +0.000172], P(Δ>0)=0.922. The interval includes 0, so even this larger gain is not statistically distinguishable from public-LB-sized noise.

Allowing the stack weight to exceed 0.5 gives nested OOF 0.837890 (+0.000067), 5/5 folds. The restricted blend is the stronger of the two.

This stack is a level-2 ensemble already built from the bank, not an independent base model. It is still the best verified nested candidate, and the saved OOF, test prediction, and local submission use this blend.

## Leakage and split notes

- The 78 models under `other_folds` are declared alternate-split members. They were audited and flagged, and they were excluded from greedy selection and stacking.
- Three shared-group members have `10f` in the name: `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s`, `subodhdahal_glm_boost_p16_10f3s`, and `subodhdahal_xgb_tuned_10f3s`. Their metadata says the fold assignment is assumed. The residual detector did not flag them as abnormal, and the first of them has the largest single-model nested gain versus Part4_v35 (+0.000013, 5/5). Its name indicates 10-fold training, so its gain should be treated cautiously.
- 30 models have an abnormal cross-fold residual flag, mostly neural or transformer variants. None has a positive nested gain large enough to change the ranking of the best additions.
- No candidate showed suspiciously tight target alignment on rare `monthly_income` values or rare tokens relative to Part4_v35. The rare-token mask used the least frequent level of each categorical column when no level had 15 or fewer rows, so it covers many rows and is a weak rarity check.

## Saved artifacts

- `models/oof_bank_audit_best.npy`
- `models/test_bank_audit_best.npy`
- `submissions/submission_bank_audit_d19.csv` saved and verified locally: 299,867 rows, exact test ids, 0 NaNs/Infs.
- `models/meta_audit_oof_banks.json`

The saved best files correspond to the nested blend of Part4_v35 and the super-bank stack.

**0 submissions were made to Kaggle.** `submission_bank_audit_d19.csv` was saved and verified locally only.
