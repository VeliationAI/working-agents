# S6E12 afternoon recon (`2026-12-20 14:35 UTC`)

Canonical CV: `StratifiedKFold(5, shuffle=True, random_state=42)`. Honest OOF anchor: amanatar `v20_pure` **`0.838120`**. Live public path before this pass: **`0.83925`**, rank **#72 / 2,335**. Public #1: **proofbytrustmebro `0.84225`**. Gap **`0.00300`**.

## Leaderboard
- Teams `>= 0.84000`: **7**
- Public pack moved from `0.83925` to **`0.83936`**
- 0.84 teams still have **no public S6E12 method**. Discussion `769820` remains unanswered.

## Public notebooks
| Notebook | Claimed / scored LB | Identity vs our `0.83925` |
|---|---:|---|
| `mzishran/employee-attrition-residual-rank-fusion` | **0.83936** | Spearman `0.999747`, mean `|dRank|` `1485.9` |
| `kalidenaiarys/s6e12-oof-residual-fusion-0-83934` | 0.83934 notebook; author LB later `0.83936` | rank-identical to katsudonchan `0.83934` |
| `superduperspacezebra/s6e12-two-world-curvature-fusion-lb-0-83934` | 0.83934 | Spearman `0.999665` |
| `goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83932` | 0.83932 | rank-identical to mikeyu `0.83932` |

These files are public residual / curvature blends. Their published OOF is about `0.83784–0.83788`, below `v20_pure`. They raise public LB by reordering a public-leader file.

Submitted: `submission_mzishran_083936.csv`, SHA-256 `203ee8f7a93cd280bb528d4df0060ef9e903cf049a1d8abfddfba0e170f1592e`, matching the scored V23 notebook output. Live result: **`0.83936`**, ref `60170759`, rank **#17 / 2,335**.

## New honest OOF vs `v20_pure`
Fold match on next2060 bank: **`1.000000`**.

| Member | Solo OOF | Nested vs v20 | Folds won |
|---|---:|---:|---:|
| next2060 GPT-2 | 0.836297 | **0.838122** (`+0.000002`) | 3/5 |
| golden DeepFM | 0.835559 | 0.838121 (`+0.000001`) | 2/5 |
| next2060 GenTF bag4 | 0.837350 | 0.838120 (`-0.000001`) | 2/5 |
| GIRAFFE v5 9-fam | 0.837504 | 0.838120 (`-0.000000`) | 0/5 |
| YDF axis GBDT | 0.835768 | 0.838119 (`-0.000001`) | 2/5 |
| YDF oblique GBDT | 0.834521 | 0.838120 (`+0.000000`) | 0/5 |

YDF Random Forest OOF `0.890781` is invalid: the notebook trained the forest on the validation fold.

Gemma-3 270M LoRA fold 0 AUC `0.835050` vs v20 fold 0 `0.838033`. Kernel cancelled during fold 1.

## Decision
Public `0.83936` recovers pack rank. It does not close the `0.00300` gap to #1. No new public OOF beats `v20_pure` by a usable margin. #1 still needs a new generator-inversion signal that the public 0.84 teams have not published.
