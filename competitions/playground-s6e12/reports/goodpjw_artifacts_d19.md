# goodpjw artifacts refresh (`2026-12-19`)

- `Part4_v35` OOF AUC: **`0.837823`**
- `part4_stack_p4_oof.csv` OOF AUC: **`0.837787`** (`fold_s42` matches canonical split)

## Solo AUC
| File | Solo AUC |
|---|---:|
| `gtf_big_s22_oof.npy` | `0.836940` |
| `gtf_big_s21_oof.npy` | `0.836936` |
| `gtf_e20_s14_oof.npy` | `0.836864` |
| `gtf_e20_s12_oof.npy` | `0.836854` |
| `gtf_e20_s13_oof.npy` | `0.836834` |
| `gtf_e20_s11_oof.npy` | `0.836833` |
| `lgb_te_l3_lr03_oof.npy` | `0.836527` |
| `lgb_te_l3_s1_oof.npy` | `0.836504` |
| `lgb_te_l3_sm100_oof.npy` | `0.836496` |
| `lgb_te_l3_r_oof.npy` | `0.836480` |
| `xgb_te_d3_s1_oof.npy` | `0.836476` |
| `lgb_te_l3_cs8_oof.npy` | `0.836470` |
| `xgb_te_d3_oof.npy` | `0.836465` |
| `lgb_te_l4_r_oof.npy` | `0.836428` |
| `realmlp_tok_te_s1_oof.npy` | `0.836406` |
| `realmlp_tok_te_oof.npy` | `0.836393` |
| `lgb_tok_te_l4_oof.npy` | `0.836349` |
| `lgb_pair_te_l4_oof.npy` | `0.836336` |
| `lgb_te_l4_oof.npy` | `0.836319` |
| `lgb_te_l8_r_oof.npy` | `0.836301` |
| `gamb_l4_r_oof.npy` | `0.836255` |
| `gamb_l4_oof.npy` | `0.836255` |
| `gamb_l3_r_oof.npy` | `0.836253` |
| `realmlp_tok_te_e8_oof.npy` | `0.836194` |
| `realmlp_tok_s1_oof.npy` | `0.836170` |
| `realmlp_tok_oof.npy` | `0.836160` |
| `cat_te_d6_oof.npy` | `0.836103` |
| `xgb_d4_oof.npy` | `0.836089` |
| `lgb_te_l31_oof.npy` | `0.836002` |
| `realmlp_tokcat_oof.npy` | `0.835792` |
| `lgb_base_oof.npy` | `0.835787` |
| `realmlp_base_oof.npy` | `0.835487` |
| `toktf_v1_oof.npy` | `0.833954` |
| `toktf_v2_oof.npy` | `0.833874` |
| `glm_nb256_oof.npy` | `0.833469` |

## Nested add vs `Part4_v35`
| File | Solo | Blend | Δ | mean w | folds won |
|---|---:|---:|---:|---:|---:|
| `gtf_e20_s13_oof.npy` | `0.836834` | `0.837823` | `+0.000000` | `0.024` | `4/5` |
| `realmlp_tok_te_s1_oof.npy` | `0.836406` | `0.837823` | `+0.000000` | `0.000` | `0/5` |
| `realmlp_tok_te_oof.npy` | `0.836393` | `0.837823` | `+0.000000` | `0.000` | `0/5` |
| `gtf_e20_s14_oof.npy` | `0.836864` | `0.837823` | `-0.000000` | `0.028` | `3/5` |
| `gtf_big_s21_oof.npy` | `0.836936` | `0.837823` | `-0.000001` | `0.036` | `3/5` |
| `gtf_e20_s11_oof.npy` | `0.836833` | `0.837822` | `-0.000001` | `0.020` | `2/5` |
| `gtf_e20_s12_oof.npy` | `0.836854` | `0.837822` | `-0.000001` | `0.020` | `2/5` |
| `gtf_big_s22_oof.npy` | `0.836940` | `0.837822` | `-0.000001` | `0.036` | `1/5` |

## Verdict
Best nested add is `gtf_e20_s13_oof.npy` at `0.837823` (`+0.000000`).
No Kaggle submission was made.
