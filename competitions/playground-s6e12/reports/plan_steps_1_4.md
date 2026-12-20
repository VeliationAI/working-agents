# S6E12 plan execution — Steps 1-4

## Step 1 — Frozen baseline
- Honest OOF baseline: `Part4_v35` **`0.837823`**
- Fold AUCs: `0.837784, 0.838257, 0.836829, 0.838522, 0.837736`
- CV: `StratifiedKFold(5, shuffle=True, random_state=42)`
- Public LB: **`0.83907`**
- Best nested local OOF: **`0.837890`** (`Part4_v35` + Super-Bank stack)
- Own-model OOF `0.836941` is **not** the current baseline
- Files: `baseline/baseline_oof.npy`, `baseline/baseline_test.npy`, `baseline/baseline_meta.json`

## Step 2 — Staircase integer boundaries
Largest `|rate(x.0) - rate((x-1).9)|` jumps with n>=50:

| Feature | Left | Right | Left rate | Right rate | Delta | Left n | Right n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `burnout_score` | `4.9` | `5.0` | `0.2370` | `0.3329` | `+0.0959` | `11753` | `15926` |
| `work_life_balance_score` | `2.9` | `3.0` | `0.6481` | `0.5573` | `-0.0908` | `270` | `628` |
| `work_life_balance_score` | `3.9` | `4.0` | `0.4794` | `0.3958` | `-0.0835` | `1769` | `2832` |
| `burnout_score` | `3.9` | `4.0` | `0.1005` | `0.1775` | `+0.0770` | `19690` | `28326` |
| `burnout_score` | `6.9` | `7.0` | `0.5700` | `0.6423` | `+0.0723` | `1342` | `1272` |
| `engagement_score` | `4.9` | `5.0` | `0.4331` | `0.3671` | `-0.0660` | `9797` | `10899` |
| `manager_support_score` | `1.9` | `2.0` | `0.6275` | `0.5628` | `-0.0646` | `51` | `414` |
| `work_life_balance_score` | `5.9` | `6.0` | `0.2257` | `0.1631` | `-0.0626` | `22967` | `23298` |
| `engagement_score` | `5.9` | `6.0` | `0.2378` | `0.1819` | `-0.0560` | `19974` | `23832` |
| `manager_support_score` | `4.9` | `5.0` | `0.3420` | `0.2907` | `-0.0514` | `8932` | `9296` |
| `work_life_balance_score` | `6.9` | `7.0` | `0.1317` | `0.0838` | `-0.0479` | `26516` | `19525` |
| `engagement_score` | `6.9` | `7.0` | `0.1245` | `0.0813` | `-0.0432` | `19030` | `21239` |

These jumps are already used by exact-value target encoding and token models. The H1-H7 hunt found no leftover residual vs `Part4_v35` (`Δ AUC <= +0.000004`).

## Step 3 — GenTF status
| Experiment | Status | OOF AUC | Corr vs Part4 |
|---|---|---:|---:|
| `A_public_d192_32ord_s11` | scored | `0.836833` | `0.99679` |
| `A_public_d192_32ord_s14` | scored | `0.836864` | `0.99684` |
| `B_public_d256_s21` | scored | `0.836936` | `0.99697` |
| `B_public_d256_s22` | scored | `0.836940` | `0.99701` |
| `own_gentf_small_joint` | scored | `0.835808` | `0.99359` |
| C d256 / 64 orders | not trained locally | — | — |
| D d256 / 128 orders | not trained locally | — | — |
| E d384 / 64 orders | not trained locally | — | — |

Local GenTF-Base (`d=256`) aborted during pretrain epoch 8/8 and saved no checkpoint. Public d=192/d=256 GenTF members are already in the Part 4 stack and add ~`+0.000000` to `Part4_v35`.

## Step 4 — Tokenization
| Representation | Example OOF | Notes |
|---|---:|---|
| Raw/tree XGB EDA-v2 | `0.836483` | numeric + TE features |
| CatBoost tokens | `0.835996` | categorical tokens |
| RealMLP token | `0.836160` | public token RealMLP |
| RealMLP token+TE | `0.836393` | public token+TE RealMLP |
| Token TF v2 | `0.833874` | public token transformer |
| GenTF int/dec + income digits | `0.836940` | public d=256 GenTF |

Tokenization helps generative/token models more than trees, matching the competitor note. It does not beat the current Part 4 baseline.

## Decision
Do not submit. No Step 1-4 candidate beats nested OOF `0.837890` or the live public path.
