# S6E12 OOF Prediction Bank Audit (`2026-12-19 UTC`)

Canonical split: **`StratifiedKFold(5, shuffle=True, random_state=42)`** (`699,689` rows). Runtime: **`6900.4s`** (CPU-only).  
**Submissions made:** **0** (all `5/5` daily slots held).

## 1. Dataset Inventory & Fold Integrity
- **`dariushafshar/s6e12-oof-super-bank` (`393` shared + stack):** `folds_skf5_seed42.npy` exact match = **`1.000000`**. Built-in `stack_oof_logit.npy` AUC = **`0.837836`** (rank corr vs `Part4_v35` = `0.99895`).
- **`noir1112/s6e12-attrition-oof-and-test-prediction-bank` (`9` models):** `folds.csv` exact match = **`1.000000`** (`id` match = `1.000000`).
- **Anchor `Part4_v35`:** OOF AUC = **`0.837823`**.
- **Total valid candidates scanned:** **`403`** (`0` rejected for missing test / non-finite / bad shape).
- **2-model nested blend (`Part4_v35` + `sb393_stack`):** AUC = **`0.837890`** (**`+0.000067`**, `w_sb=0.524`, `5/5` folds won).

## 2. Family Coverage Summary
| Family | Count | Max Solo AUC | Mean Solo AUC |
|---|---:|---:|---:|
| `Giraffe/Gen` | 13 | `0.837370` | `0.835641` |
| `FieldLLR` | 3 | `0.837211` | `0.836594` |
| `GLM/GAM` | 70 | `0.837208` | `0.834538` |
| `GenTF` | 15 | `0.837110` | `0.836348` |
| `GenTF/Hybrid` | 5 | `0.837091` | `0.836246` |
| `RealMLP` | 28 | `0.837002` | `0.836295` |
| `Other` | 94 | `0.836984` | `0.833490` |
| `OwnStack` | 1 | `0.836941` | `0.836941` |
| `XGBoost` | 56 | `0.836884` | `0.836273` |
| `LightGBM` | 60 | `0.836810` | `0.836001` |
| `Linear` | 1 | `0.836755` | `0.836755` |
| `CatBoost` | 26 | `0.836570` | `0.835878` |
| `TabM` | 8 | `0.836560` | `0.835959` |
| `EBM` | 2 | `0.836396` | `0.835542` |
| `DCN/NN` | 2 | `0.836360` | `0.836156` |
| `MLP/NN` | 9 | `0.836187` | `0.833410` |
| `NN` | 10 | `0.835598` | `0.832580` |

## 3. Top 20 Solo Models
| Model | Source | Family | Split Check | Solo AUC | Corr vs `Part4_v35` |
|---|---|---|---|---:|---:|
| `superduperspacezebra_giraffe_v4_pure_nested` | sb393 | Giraffe/Gen | `assumed` | **`0.837370`** | `0.99783` |
| `superduperspacezebra_giraffe_clean_glm94` | sb393 | Giraffe/Gen | `assumed` | **`0.837231`** | `0.99720` |
| `sametsssx_fieldllr_lr` | sb393 | FieldLLR | `exact-5f` | **`0.837211`** | `0.99681` |
| `subodhdahal_glm_boost_p16_10f3s` | sb393 | GLM/GAM | `assumed` | **`0.837208`** | `0.99718` |
| `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s` | sb393 | GenTF | `assumed` | **`0.837110`** | `0.99640` |
| `subodhdahal_gentf_d256_l6_e20_random_k32_5f3s` | sb393 | GenTF | `assumed` | **`0.837095`** | `0.99659` |
| `superduperspacezebra_giraffe_hybgen1m_fieldllr` | sb393 | GenTF/Hybrid | `assumed` | **`0.837091`** | `0.99621` |
| `subodhdahal_gentf_d192_l4_e6_driver_jr_5f5s` | sb393 | GenTF | `assumed` | **`0.837020`** | `0.99606` |
| `subodhdahal_gentf_d192_l4_e20_random_k32_5f6s` | sb393 | GenTF | `assumed` | **`0.837019`** | `0.99641` |
| `subodhdahal_realmlp_intcat_s6e12_5f3s` | sb393 | RealMLP | `assumed` | **`0.837002`** | `0.99545` |
| `superduperspacezebra_giraffe_hybgen1m_fieldllr_surp` | sb393 | GenTF/Hybrid | `assumed` | **`0.836997`** | `0.99616` |
| `sametsssx_fo10_mean` | sb393 | Other | `exact-5f` | **`0.836984`** | `0.99579` |
| `own_av_stack_logit` | own | OwnStack | `exact-5f` | **`0.836941`** | `0.99624` |
| `megayak_glm_boost_xgb` | sb393 | GLM/GAM | `assumed` | **`0.836940`** | `0.99629` |
| `georgymamarin_glm_boost_20_pairs` | sb393 | GLM/GAM | `exact-5f` | **`0.836914`** | `0.99622` |
| `superduperspacezebra_giraffe_pure_hierboost_xgb3` | sb393 | Giraffe/Gen | `assumed` | **`0.836904`** | `0.99631` |
| `sametsssx_glmboost_xgb3` | sb393 | GLM/GAM | `exact-5f` | **`0.836900`** | `0.99620` |
| `megayak_glm_boost` | sb393 | GLM/GAM | `assumed` | **`0.836897`** | `0.99632` |
| `superduperspacezebra_our5_k12_xgb_bpe_pmi_d4s_gpu` | sb393 | XGBoost | `assumed` | **`0.836884`** | `0.99544` |
| `subodhdahal_gentf_d320_l8_e20_random_k32` | sb393 | GenTF | `assumed` | **`0.836884`** | `0.99593` |

## 4. Top 20 Strictly Nested `adds_anything` vs `Part4_v35` (`0.837823`)
| Model | Family | Split Check | Nested `w` | Blend AUC | Δ AUC | Folds Won | Corr |
|---|---|---|---:|---:|---:|---:|---:|
| `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s` | GenTF | `assumed` | `0.112` | `0.837836` | **`+0.000013`** | 5/5 | `0.99640` |
| `sametsssx_fo10_mean` | Other | `exact-5f` | `0.112` | `0.837836` | **`+0.000013`** | 4/5 | `0.99579` |
| `sametsssx_fo10_rev` | Other | `exact-5f` | `0.090` | `0.837835` | **`+0.000012`** | 4/5 | `0.99324` |
| `subodhdahal_gentf_d192_l4_e6_reversed_jr_5f5s` | GenTF | `assumed` | `0.096` | `0.837833` | **`+0.000010`** | 4/5 | `0.99486` |
| `subodhdahal_gentf_d192_l4_e6_csv_jr_5f5s` | GenTF | `assumed` | `0.100` | `0.837833` | **`+0.000010`** | 5/5 | `0.99516` |
| `dimitriostsiakoulias_m038_r1b_hybrid_rev_ema` | Other | `exact-5f` | `0.080` | `0.837832` | **`+0.000009`** | 4/5 | `0.99334` |
| `subodhdahal_gentf_d192_l4_e6_driver_rev_jr_5f5s` | GenTF | `assumed` | `0.078` | `0.837831` | **`+0.000008`** | 4/5 | `0.99467` |
| `dimitriostsiakoulias_m037_r1b_fast_d192_ema` | Other | `exact-5f` | `0.080` | `0.837831` | **`+0.000008`** | 4/5 | `0.99397` |
| `sametsssx_fieldllr_lr` | FieldLLR | `exact-5f` | `0.106` | `0.837831` | **`+0.000007`** | 3/5 | `0.99681` |
| `superduperspacezebra_giraffe_hybgen1m_mean` | GenTF/Hybrid | `assumed` | `0.076` | `0.837830` | **`+0.000007`** | 4/5 | `0.99433` |
| `sametsssx_fo10_csv` | Other | `exact-5f` | `0.060` | `0.837830` | **`+0.000007`** | 3/5 | `0.98965` |
| `superduperspacezebra_giraffe_hybgen1m_drv_desc` | GenTF/Hybrid | `assumed` | `0.060` | `0.837830` | **`+0.000007`** | 3/5 | `0.98943` |
| `superduperspacezebra_giraffe_hybgen1m_rev_csv` | GenTF/Hybrid | `assumed` | `0.050` | `0.837830` | **`+0.000007`** | 4/5 | `0.98768` |
| `subodhdahal_gentf_d256_l6_e20_random_k32_5f3s` | GenTF | `assumed` | `0.090` | `0.837830` | **`+0.000007`** | 4/5 | `0.99659` |
| `dimitriostsiakoulias_m028_r1b_causal_perm4` | Other | `exact-5f` | `0.054` | `0.837830` | **`+0.000007`** | 4/5 | `0.99021` |
| `superduperspacezebra_giraffe_hybgen1m_fieldllr` | GenTF/Hybrid | `assumed` | `0.094` | `0.837828` | **`+0.000005`** | 3/5 | `0.99621` |
| `subodhdahal_gentf_d192_l4_e20_random_k32_5f6s` | GenTF | `assumed` | `0.082` | `0.837828` | **`+0.000005`** | 4/5 | `0.99641` |
| `sametsssx_fo10_driver` | Other | `exact-5f` | `0.052` | `0.837827` | **`+0.000004`** | 4/5 | `0.99278` |
| `georgymamarin_gen_tf_d256_e20_c` | Other | `exact-5f` | `0.060` | `0.837827` | **`+0.000004`** | 4/5 | `0.99519` |
| `amanatar_glm_v6` | GLM/GAM | `exact-5f` | `0.010` | `0.837826` | **`+0.000003`** | 4/5 | `0.92599` |

## 5. `noir1112` (9 Models) Breakdown
| Model | Family | Solo AUC | Nested Δ AUC vs `Part4_v35` | Nested `w` |
|---|---|---:|---:|---:|
| `noir1112_logreg_stack` | Linear | `0.836755` | `+0.000000` | `0.000` |
| `noir1112_lgb4_te` | LightGBM | `0.836204` | `+0.000000` | `0.000` |
| `noir1112_lgb4_raw` | LightGBM | `0.835869` | `+0.000000` | `0.000` |
| `noir1112_glm_stair` | GLM/GAM | `0.834876` | `+0.000000` | `0.000` |
| `noir1112_glm_te` | GLM/GAM | `0.833792` | `+0.000000` | `0.000` |

## 6. Strictly Nested 5-Fold Greedy Forward Selection (Anchor = `Part4_v35`)
| Subset | Nested OOF AUC | Δ vs `Part4_v35` | Folds Won | Public-LB Bootstrap 90% CI (`n=59,973`) | `P(Δ>0)` |
|---|---:|---:|---:|---|---:|
| All (Part4 + sb393_stack + top 30) | **`0.837876`** | **`+0.000053`** | 5/5 | `[-0.000035, +0.000151]` | `0.833` |
| No-Alt-Fold (Part4 + top 30 5-fold) | **`0.837831`** | **`+0.000008`** | 4/5 | `[-0.000063, +0.000075]` | `0.575` |
| Strict Exact-5F (Part4 + top 30 exact SKF5-42) | **`0.837838`** | **`+0.000015`** | 3/5 | `[-0.000056, +0.000077]` | `0.647` |

### Best Candidate Weights (`All (Part4 + sb393_stack + top 30)`)
- `Part4_v35`: **`0.4830`**
- `sb393_stack`: **`0.4552`**
- `dimitriostsiakoulias_m038_r1b_hybrid_rev_ema`: **`0.0115`**
- `sametsssx_fo10_csv`: **`0.0112`**
- `subodhdahal_gentf_d192_l4_e20_multi4_jr32c_10f1s`: **`0.0080`**
- `subodhdahal_gentf_d192_l4_e6_reversed_jr_5f5s`: **`0.0078`**
- `superduperspacezebra_giraffe_hybgen1m_drv_desc`: **`0.0078`**
- `sametsssx_fo10_rev`: **`0.0075`**

## 7. Saved Artifact
- `submissions/submission_bank_audit_d19.csv`: `299,867` rows, 0 NaNs/Infs, mean `0.17783`, range `[0.00007, 0.99494]`, calibrated OOF LogLoss `0.34933`. **Not submitted** (0/5 used).
