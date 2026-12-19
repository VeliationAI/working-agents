# S6E12 Live Kaggle Recon & Audit — 2026-12-19 UTC

**Timestamp:** `2026-12-18T23:58 UTC` → `2026-12-19T00:17 UTC` (post-reset quota verified)  
**Mode:** Read-only recon & local audit (**0 submissions made**; Step 3 cancelled per user override — **5 / 5 daily quota preserved** pending user-set `0.90` local CV gate).  
**Sources:** `KaggleApi` (kernels, datasets, full leaderboard CSV, competition discussion topics/messages, kernel outputs & `.ipynb` sources). *Note: external `WebSearch` was unavailable to this subagent; Kaggle's native `competition_list_topics` / `competition_list_topic_messages` API was used directly instead (34 unique threads indexed).*  
**Downloaded outputs:** `data/nb_out_d19/<slug>/` (existing `data/nb_out/` untouched; gitignored under `data/`). Raw API dumps saved under `models/recon_d19_*.json`.

---

## 1. Executive Summary

1. **Public LB ceiling jumped `+0.00011` (`0.83907` → `0.83918`)** on Dec 17–18, 2026, via a wave of new notebooks. **17 teams are tied at `0.83918` (#16–#32)**, and `#10` is `0.83928` (`+0.00010` above `0.83918`).
2. **All top `0.83918` files collapse to essentially one prediction** — `goodpjw2008` (`Part 4`), `katsudonchan` (`road-to-20th`), and `mikeyu2026` (`beyond-the-three-way-tie`) share **exact rank identity** (`Spearman = 1.0000000`, `mean|dRank| = 0.0`; `goodpjw2008` and `katsudonchan` are byte-identical MD5 `bb5a0593cd64`).
3. **High overfitting / private-shakeup risk on `0.83918`:** `beyond-the-three-way-tie` constructs the `0.83918` ranking using **local quadratic / affine extrapolation with large negative weights** (`Part 4 v28 = -0.954`, `Part 4 v27 = -0.592`, `70/30 = +0.997`, `Part 4 v29 = +0.697`, `Multi4 = +0.394`, `Agreement = +0.327`) fit directly to 5-decimal displayed public LB scores on the 60k public split — **no matching OOF validation**.
4. **New verified OOF SOTA (`0.837823`):** Two new `denpugovkin` notebooks include `oof.parquet` verified with **exact 100% fold & ID alignment** against our `StratifiedKFold(5, shuffle=True, random_state=42)` (`699,689` rows). `Part4_v35` achieves **`0.837823`** OOF AUC (`+0.000103` vs `Super-Bank 352` `0.83772`, `+0.000043` vs `who` `0.83778`); `Part4_v35 + 0.05 glm` (rank) hits **`0.837824`**.
5. **No public explanation for `#1–#5` (`0.84007`–`0.84164`):** Five teams now sit `>= 0.84007`, with a sharp **`-0.00049` cliff** down to `#6` (`0.83958`). Thread `769820` asking about `0.84+` currently has 0 replies.
6. **Updated Super-Bank on Kaggle:** `dariushafshar/s6e12-oof-super-bank` was updated `2026-12-17T16:36 UTC` to **393 models, one split** (`1,616 MB`), up from our local `2026-12-13` copy (`352` `in_stack` / `460` total rows in `members.csv`).

---

## 2. Live Leaderboard Snapshot (`2026-12-18T23:58:31 UTC`)

- **Total teams:** `2,178` (up from `2,167`)
- **Our position (Akhil Vydyula):** **`#134 / 2,178`** (top `6.15%`), **`0.83907`** (last submit `2026-12-18 19:13:36 UTC`)
- **Gap to `#10` (`0.83928`):** **`0.00021`** | **Gap to `#1` (`0.84164`):** **`0.00257`**
- **Density:**
  - Strictly `> 0.83907`: `127` | Tied at `0.83907`: `43`
  - Strictly `> 0.83910`: `100` | Tied at `0.83910`: `3`
  - Strictly `> 0.83913`: `59` | Tied at `0.83913`: `29`
  - Strictly `> 0.83914`: `51` | Tied at `0.83914`: `8`
  - Strictly `> 0.83918`: `15` | Tied at `0.83918`: `17`
  - Strictly `> 0.83920`: `14` | Strictly `> 0.83925`: `10`

| Rank | Team | Public LB | Last Submit (UTC) | Note |
|---:|---|---:|---|---|
| 1 | URAD | **0.84164** | 2026-12-15 18:43 | 10 subs total |
| 2 | proofbytrustmebro | **0.84085** | 2026-12-18 20:38 | 57 subs |
| 3 | Anes Meftah | **0.84066** | 2026-12-17 21:10 | 24 subs |
| 4 | Alexander Erlykov | **0.84036** | 2026-12-18 18:46 | — |
| 5 | Forever21 | **0.84007** | 2026-12-18 07:43 | Bottom of `0.840+` cluster |
| 6 | NUDTDMNYN | 0.83958 | 2026-12-15 07:29 | **`-0.00049` cliff below #5** |
| 7 | Kirill Belitskiy | 0.83942 | 2026-12-18 15:28 | — |
| 8 | yihao zhu | 0.83937 | 2026-12-18 06:37 | — |
| 9 | Tidii | 0.83931 | 2026-12-17 16:02 | — |
| 10 | Altan Sener | **0.83928** | 2026-12-18 08:32 | Top-10 cutoff |
| 11–12 | Alexander Biller / Mitul | 0.83925 | 2026-12-18 / 12-14 | — |
| 13–14 | VELVRIN / Dmitry Larko | 0.83922 | 2026-12-18 | — |
| 15 | Botao Wang111 | 0.83919 | 2026-12-18 18:02 | — |
| 16–32 | 17 teams tied | **0.83918** | 2026-12-18 | Public kernel ceiling |

---

## 3. Newly Discovered Public Kernels (`scoreDescending` & `dateRun`)

Compared against our 8 previously downloaded slugs in `data/nb_out/`:

| # | Kernel Ref | Votes | Last Run (UTC) | Claimed LB | OOF Included? | Status / Method |
|---:|---|---:|---|---:|---|---|
| 1 | `goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918` | 97 | 12-18 16:59 | **0.83918** | No (CSV only) | New version; `submission.csv` rank-identical to `mikeyu2026` |
| 2 | `mikeyu2026/s6e12-beyond-the-three-way-tie-lb-0-83918` | 4 | 12-18 15:51 | **0.83918** | No | 9-file local quadratic affine blend (negative weights on public LB ticks) |
| 3 | `katsudonchan/road-to-20th-0-83918-s6e12-public-lab` | 12 | 12-18 18:18 | **0.83918** | No | Byte-identical `submission.csv` to `goodpjw2008` (`bb5a0593cd64`) |
| 4 | `sameershaikh27/employee-attrition-blend-anatomy` | 7 | 12-18 16:43 | **0.83918** | No | 5 scored `0.83918` entries; `m\|dR\|=304.2` vs `part-4` new |
| 5 | `mzishran/employee-attrition-rounding-robust-rank-blend` | 18 | 12-18 15:47 | `0.83918` ref | No | Fork of `beyond-the-three-way-tie` V2 + worst-case rounding penalty (output CSV empty/0 MB on pull) |
| 6 | `denpugovkin/attrition-one-gentf-update-on-two-rankings` | 9 | 12-18 07:45 | **0.83915** | **Yes (`oof.parquet`)** | Multi4 vs K32 JR transfer; `Part4_v33` OOF `0.837800`; `submission.csv` uses public scores |
| 7 | `denpugovkin/attrition-can-catboost-confirm-a-glm-shift` | 2 | 12-18 15:06 | **0.83915** | **Yes (`oof.parquet`)** | `raw_cat`, `digit_cat`, `glm`, `Part4_v34/v35` (**`0.837823`** OOF) |
| 8 | `realvisheshbhardawaj/s6e12-0-83914-rank-blend-explained` | 6 | 12-18 07:03 | **0.83914** | No | `0.70 rank_stability_v4 + 0.30 original_083907` |
| 9 | `kalidenaiarys/s6e12-nina-part-4-rank-blend-0-83913` | 22 | 12-17 18:11 | **0.83913** | No | Nina + Part 4 rank blend |
| 10 | `nina2025/ps-s6e12-blend-3` | 10 | 12-17 17:25 | ~0.83913 | No | `m\|dR\|=23.0` from `kalidenaiarys` |
| 11 | `omralinovtllama/s6e12-in-ranks-we-trust-lb-0-83913` | 10 | 12-17 14:12 | **0.83913** | No | Rank blend (`m\|dR\|=148.6` from `kalidenaiarys`) |
| 12 | `superduperspacezebra/s6e12-curvature-same-pipeline-lb-0-83913` | 1 | 12-18 03:33 | **0.83913** | No | Curvature + same-pipeline contrast |
| 13 | `yummyummy/road-to-28th-0-83911-s6e12-public-lab` | 0 | 12-17 16:28 | **0.83911** | No | Earlier Part 4 lab |
| 14 | `dennis6886/s6e12-attrition-oof-ensemble-lab` | 37 | 12-17 04:31 | ~0.83907 | No | Very close to old `part4` (`m\|dR\|=46.6`) |
| 15 | `superduperspacezebra/s6e12-giraffe-v4-1m-hybgen-lb-0-83907` | 3 | 12-18 12:30 | 0.83907 | Separate | **Updated** (`m\|dR\|=615.7` vs our old `giraffe_v4`!) |

*(Note: `superduperspacezebra/s6e12-410-model-superstack-0-8399` is an older Dec 11 kernel ranked #34 by `scoreDescending` — its `0.8399+` title is not an LB score.)*

### Notable Updated / New Public Datasets
| Dataset Ref | Updated (UTC) | Size | Notes |
|---|---|---:|---|
| `goodpjw2008/s6e12-attrition-series-artifacts` | 2026-12-18 07:06 | 149.2 MB | Updated artifacts (we have an older local copy) |
| `realvisheshbhardawaj/s6e12-0-83914-rank-blend-reproduction-assets` | 2026-12-18 06:57 | 9.7 MB | Reproduces 70/30 `0.83914` |
| **`dariushafshar/s6e12-oof-super-bank`** | **2026-12-17 16:36** | **1,616.0 MB** | **Now 393 models, one split** (local copy is Dec 13, 352 `in_stack`) |
| `superduperspacezebra/s6e12-giraffe-pure-oof-bank` | 2026-12-17 13:53 | 98.0 MB | Updated 10F & 5F GIRAFFE-Pure OOF bank (`0.836980`) |
| `amanatar/s6e12-5fold-canonical-oof-bank` | 2026-12-17 05:46 | 93.8 MB | Canonical 5-fold seed-42 OOF & test bank |
| `georgymamarin/s6e12-oof-test-predictions-16-models-one-split` | 2026-12-16 05:37 | 328.8 MB | 55 models, one split (local copy exists) |
| `uditjain13/employee-attrition-and-hr-analytics-2026` | 2026-07-16 | 0.2 MB | **No v2** of original dataset |

---

## 4. Correlation & Rank-Distance Audit (`299,867` test rows)

All downloaded CSVs passed schema (`['id', 'attrition']`), row count (`299,867`), exact ID match, and 0 NaN/Inf checks.
Anchors: `p4_old` = `submission_part4_pure.csv` (`0.83907`), `p4_new` = `goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918/submission.csv` (`0.83918`), `adapt` = `submission_adaptive_p4f72_ad20_v4908.csv` (`0.83907`), `gir` = `submission_giraffe_v4_pure.csv` (old), `v49` = `submission_foalt_v49_refinement.csv` (`0.83897`).

| Candidate (`data/nb_out_d19/...`) | MD5 | Uniq | `rho` vs `p4_old` | `(1-rho)e5` old | `m\|dR\|` old | `rho` vs `p4_new` | `m\|dR\|` new | `m\|dR\|` adapt | `m\|dR\|` gir | `m\|dR\|` v49 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `part-4-0-83918/submission.csv` | `bb5a0593cd64` | 299,867 | 0.9997233 | 27.67 | 1,518.2 | **1.0000000** | **0.0** | 1,497.3 | 1,508.8 | 2,060.9 |
| `road-to-20th-0-83918/submission.csv` | `bb5a0593cd64` | 299,867 | 0.9997233 | 27.67 | 1,518.2 | **1.0000000** | **0.0** | 1,497.3 | 1,508.8 | 2,060.9 |
| `beyond-three-way-tie/submission.csv` | `7ee327935af1` | 299,867 | 0.9997233 | 27.67 | 1,518.2 | **1.0000000** | **0.0** | 1,497.3 | 1,508.8 | 2,060.9 |
| `beyond-three-way-tie/submission_short.csv` | `cf2dddcbe65e` | 299,867 | 0.9997890 | 21.10 | 1,327.4 | 0.9999857 | 344.1 | 1,367.4 | 1,321.1 | 1,985.9 |
| `blend-anatomy/submission.csv` | `740caf3ad689` | 299,109 | 0.9996441 | 35.59 | 1,723.6 | 0.9999891 | 304.2 | 1,659.5 | 1,712.9 | 2,159.7 |
| `one-gentf-update/submission.csv` | `f91adcd1a39b` | 297,780 | 0.9998178 | 18.22 | 1,234.9 | 0.9999596 | 577.7 | 1,321.2 | 1,232.0 | 1,963.6 |
| `one-gentf-update/v32_plus_multi.csv` | `288c40fbc2be` | 299,867 | 0.9999075 | 9.25 | 875.6 | 0.9999297 | 765.4 | 889.2 | 872.8 | 1,600.9 |
| `catboost-confirm-glm/submission.csv` | `8f38e8190583` | 297,780 | 0.9997762 | 22.38 | 1,369.4 | 0.9999366 | 728.0 | 1,453.5 | 1,373.7 | 2,060.8 |
| `0-83914-rank-blend/submission.csv` | `991f7e4f0a2a` | 299,867 | 0.9999142 | 8.58 | 845.7 | 0.9999217 | 805.9 | 855.7 | 848.3 | 1,565.8 |
| `curvature-same-pipeline/submission.csv` | `053f02c9ac30` | 299,867 | 0.9998501 | 14.99 | 1,120.5 | 0.9999255 | 785.7 | 1,226.0 | 1,117.0 | 1,873.6 |
| `nina-part-4-0-83913/submission.csv` | `1efd9a3dbeae` | 297,780 | 0.9998625 | 13.75 | 1,074.6 | 0.9999141 | 841.7 | 1,180.4 | 1,083.0 | 1,830.8 |
| `ps-s6e12-blend-3/submission.csv` | `73d6b93983ae` | 299,867 | 0.9998624 | 13.76 | 1,075.0 | 0.9999145 | 839.2 | 1,177.9 | 1,084.0 | 1,823.3 |
| `in-ranks-we-trust-0-83913/submission.csv` | `dac6d6b9acaa` | 299,867 | 0.9998407 | 15.93 | 1,155.6 | 0.9999142 | 844.3 | 1,271.2 | 1,159.6 | 1,927.2 |
| `road-to-28th-0-83911/submission.csv` | `5a4c14ad9391` | 299,867 | 0.9999335 | 6.65 | 749.9 | 0.9998524 | 1,111.2 | 902.1 | 752.2 | 1,671.4 |
| `giraffe-v4-1m-hybgen/submission.csv` (new) | `013dfac89c6a` | 297,780 | 0.9999516 | 4.84 | 634.8 | 0.9998881 | 965.1 | 746.3 | 615.7 | 1,493.4 |
| `oof-ensemble-lab/submission.csv` | `f1f040189e71` | 299,867 | 0.9999994 | 0.06 | 46.6 | 0.9997280 | 1,506.4 | 332.0 | 100.0 | 1,151.6 |
| `part-4-0-83918/submission_stack_p4.csv` | `ab977163fb79` | 299,867 | 0.9995199 | 48.01 | 2,045.7 | 0.9990777 | 2,795.2 | 1,854.3 | 2,055.2 | 1,339.7 |

**Exact MD5 duplicates found:**
- `bb5a0593cd64`: `part-4-0-83918/submission.csv` == `road-to-20th-0-83918/submission.csv` (and rank-identical to `beyond-three-way-tie/submission.csv`)
- `ab977163fb79`: `part-4-0-83918/submission_stack_p4.csv` == `road-to-20th-0-83918/submission_stack_p4.csv`
- `2261b2f20865` (`submission_part1.csv`) and `a5e7800b0dd3` (`submission_stack.csv`) shared across `part-4`, `road-to-20th`, and `road-to-28th`.

---

## 5. OOF Verification (`StratifiedKFold(5, seed=42)`, `699,689` rows)

Both `denpugovkin` `oof.parquet` files verified **100% exact `id` match** and **100% exact `fold` match (`1.000000`)** against our canonical split:

| Source / Column | OOF AUC | Δ vs Super-Bank 352 (`0.83772`) | Notes |
|---|---:|---:|---|
| `one-gentf-update` / `Part4_v32` | 0.837794 | +0.000074 | — |
| `one-gentf-update` / `Part4_repeat` | 0.837799 | +0.000079 | — |
| `one-gentf-update` / `Part4_v33` | 0.837800 | +0.000080 | — |
| `catboost-confirm-glm` / `Part4_v34` | 0.837808 | +0.000088 | — |
| **`catboost-confirm-glm` / `Part4_v35`** | **0.837823** | **+0.000103** | **+0.000043 vs `who` (`0.83778`); +0.000015 vs v34, positive worst fold** |
| **`Part4_v35 + 0.05 glm` (rank blend)** | **0.837824** | **+0.000104** | Local quick check (`rho(v35, glm) = 0.99785`) |
| `catboost-confirm-glm` / `glm` | 0.837208 | -0.000512 | Strong standalone linear/GLM |
| `catboost-confirm-glm` / `digit_cat` | 0.835825 | -0.001895 | `+0.000236` over `raw_cat` |
| `catboost-confirm-glm` / `raw_cat` | 0.835589 | -0.002131 | — |

*Important distinction:* In `catboost-confirm-glm/test_predictions.parquet`, `Part4_v35` (the OOF-validated prediction) has `rho = 0.99905` vs `submission.csv` (`0.83915`), because `submission.csv` applies an additional public-LB-tuned step without matching OOF.

---

## 6. Key Discussion Clues (`KaggleApi` Forum Dump)

- **`[769820]` "How did everyone suddenly get 0.84+ scores in short while?"** — 0 replies; no public hint yet on URAD (`0.84164`) or `#2–#5` (`0.84007–0.84085`).
- **`[769787]` "I did the accounting on the public board"** (`mikhail84`) — Empirical mapping across clean seed-42 5-fold runs is **`LB ≈ OOF + 0.0011 ± 0.0002`**. Adding 44 members from mismatched fold splits raised nested OOF by `+0.00016` (`0.837695 → 0.837852`) but public LB by only **`+0.00002`** — critical warning against mixing 10-fold / alternate-split OOFs blindly.
- **`[769344]` "Is a +0.0003 public gain real?"** (`ik786786`) — Single-submission public LB (60k rows) SD ≈ `0.0021`; **paired-difference SD ≈ `0.0001–0.0002`** (matching `~0.00013` on 5-fold OOF). Selection bias from trying many blends inflates `+0.0001`–`+0.0003` public gains.
- **`[769367]` "Why is everyone stuck at 0.838?"** (`asteriospanoras`) — ~41% of ranking errors sit in the 50th–90th risk percentile; risk-varying blend weights lost to global weights in all 8 checks. Residual modeling on a 112-model stack dropped OOF `0.83762 → 0.83750`.
- **`[767798]` "Which public OOFs are 10-fold?"** — 36 of 342 bank columns were detected as seed-42 10-fold (Sofiya's 30 `our10_*`, etc.).
- **`[764528]` "best single model score"** — Best reported single tree model: `0.837429`. Best reported GenTF: `0.83731` (3-seed avg, 39 tokens/row splitting one-decimal columns, `log P(row|Yes) - log P(row|No)`). Fast.ai NN with integer/decimal digit splitting: `0.83667` LB.
- **`Part 4` notebook §1.4–1.5:** `monthly_income` leading 3-digit chunk is a stronger TE key than raw value or fixed rounding (reflecting how the synthetic LLM generator tokenizes numbers). No duplicate rows or train-test exact overlap; original-data label rates add signal.

---

## 7. Quota & `0.90` CV Gate Assessment

- **2026-12-19 UTC submissions:** **0 / 5 used** (`5 / 5` remaining, verified at `2026-12-19T00:17:01 UTC`).
- **Realism note on `0.90` local CV gate:** Under the current canonical 5-fold split, verified public OOF SOTA is **`0.837823`** (`Part4_v35`), the public LB ceiling is **`0.83918`**, and `#1` overall is **`0.84164`** (`≈ 0.8405` OOF equivalent). Reaching **`0.90`** ROC AUC requires **`+0.062`** over verified SOTA — unachievable via incremental ensembling alone; it would require a major undiscovered leak or structural breakthrough in the synthetic generator. All submissions remain strictly frozen until that gate is met or revised by the user.
