# S6E12 #1-gap analysis (`2026-12-20 UTC`)

Canonical CV: `StratifiedKFold(5, shuffle=True, random_state=42)`.  
Honest baseline: `Part4_v35` OOF **`0.837823`**. Previous nested local best: **`0.837890`**.  
Live public path: **`0.83925`**. **0 submissions.**

## 1. Current best public file vs train labels
The live `0.83925` file has **no matching OOF**. Kernel outputs are submission CSVs only.

| File | MD5 / identity |
|---|---|
| our `submission_part4_083925_prepared.csv` | identical ranks to goodpjw / katsudonchan `0.83925` |
| goodpjw `submission.csv` | `9fa86209fa153f98d6a2da08bc537b9d` |
| katsudonchan `submission.csv` | same MD5 |
| vs `Part4_v35` test | Spearman `0.999644`, mean `|dRank|` `1706.9` |

Residual analysis therefore uses `Part4_v35` OOF against train labels.

Pair-error rate vs sampled negatives, by `Part4_v35` score decile:

| Band | Pos rate | Pair-error rate |
|---:|---:|---:|
| 0 | 0.0067 | 0.922 |
| 4 | 0.0845 | 0.472 |
| 5 | 0.1239 | 0.363 |
| 6 | 0.1781 | 0.259 |
| 9 | 0.6270 | 0.017 |

Most remaining AUC lives in mid-risk reordering, matching discussion `769367`. Mid-band `50–90` AUC: `Part4_v35` `0.662113`, Davut `0.662609`, v20 `0.663256`.

## 2. Generator residuals
Discussion `764069` burnout / work-life equations were scored as leftover features vs isotonic `Part4_v35` residuals.

| Feature | corr vs residual | solo AUC |
|---|---:|---:|
| `burn_resid_recipe` | `-0.00163` | `0.60968` |
| `wlb_resid_recipe` | `+0.00034` | `0.49771` |
| `remote_commute_gt12` | `+0.00262` | `0.50001` |

Nested ridge residual correction: OOF **`0.837727`** (`-0.000096`, **0/5** folds). Generator leftovers do not beat `Part4_v35`.

DGP 3-leaf LGBM: solo **`0.837005`**, nested add vs `Part4_v35` **`-0.000001`** (3/5).

## 3. New public OOF banks

### denpugovkin negative-weight notebook
Fold match **`1.000000`**. Independent CPU model `nested` solo **`0.836014`**, nested add **`+0.000000`**.

| Member | Solo OOF | Nested vs Part4 | Folds won | Beats Part4 on 5/5 solo folds |
|---|---:|---:|---:|---|
| `Davut_shift` | **`0.837953`** | **`0.837955`** | 5/5 | yes |
| `Part4_shift` | `0.837902` | `0.837900` | 5/5 | yes |
| `glm` | `0.837208` | `0.837823` | 3/5 | no |

`Davut_shift` beats nested local best `0.837890`, but the author states the contrast direction was screened on the same labels and upstream splits are not fully reconstructable. Mapped LB using the Super-Bank offset `0.83772 → 0.83882` is about **`0.83905`**, below the live `0.83925` path.

### amanatar canonical bank (missed by the 403-model audit)
Fold match **`1.000000`**. Claimed AUCs match local scoring to 6 decimals.

| Member | Solo OOF | Nested vs Part4 | Nested w | Folds won | 5/5 solo vs Part4 |
|---|---:|---:|---:|---:|---|
| **`v20_pure`** | **`0.838120`** | **`0.838123`** | `0.90` | **5/5** | **yes** |
| `v19_pure` | `0.838061` | `0.838065` | `0.86` | 5/5 | yes |
| `v17_pure` | `0.838029` | `0.838043` | `0.80` | 5/5 | yes |
| `v10` | `0.837997` | `0.838012` | `0.76` | 5/5 | yes |

- Nested LR of the 40 non-meta bank members: **`0.837055`**
- Nested ridge reconstruction of `v20_pure` from bank members + `Part4_v35` + `Davut_shift`: Spearman **`0.999799`**, recon AUC **`0.838057`**. `v20` is essentially `v19_pure` plus a small contrast
- Nested add of `Davut_shift` onto `v20_pure`: **`0.838128`**, only **3/5** folds
- Nested add of `v20_pure` onto previous audit best `0.837876`: weight **`1.00`**, 5/5, AUC **`0.838120`**

`v20_pure` is the first locally verified signal that beats `Part4_v35` on all 5 folds by more than `+0.00020`.

## 4. Can `v20_pure` beat live `0.83925`?
Prepared locally, **not submitted**:

- `submissions/submission_amanatar_v20_pure.csv` — rank of `test_v20_pure.npy`, 299,867 rows, 0 NaNs
- Spearman vs live `0.83925` file: **`0.998512`**, mean `|dRank|` **`3559.6`**

LB mapping:
- Super-Bank analog: OOF `0.83772` → LB `0.83882` (offset `+0.00110`)
- `0.838120 + 0.00110 = 0.83922`, **below** live `0.83925`
- amanatar’s own Dec 19 notebook keeps `v20` as a pure-CV file (`0.8381+`) and uses a **public-leader blend** to chase `0.83924+`. Their published `submission.csv` is Spearman `0.999989` with our live `0.83925` file, not with `v20`
- Even a successful `0.8393x` public score would leave the `#1` gap near `0.0027`

Submit bar: beat nested OOF `0.837890` on 5/5 **and** plausibly beat live `0.83925`. The OOF half is met. The live-path half is not.

## Decision
**Do not submit.** Hold `1/5` used. Keep `submission_part4_083925_prepared.csv` as the live best.

Next toward #1: wait for Gemma / YDF OOF, then test whether a genuinely new generator-inversion model adds `~+0.002` OOF on top of `v20_pure`. Public blends cannot close `0.00278`.
