# S6E12 alternative models — Hugging Face, TabPFN API, H2O

Checked 2026-12-20 22:10 UTC. **Competition submissions: 0.** The top-3 gate remains `0.84164`.

Canonical validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
Anchor: `v20_pure` OOF AUC **0.838120**.
Nested blend: rank blend with the candidate weight chosen on the outer training folds, weights from 0 to 0.50. Probit-rank blend uses the same weight selection.

Live public score remains **0.83936** (ref `60170759`). Public #1 Some Blend **0.84256**. #3 URAD **0.84164**.

## Scored results

| Model | Source | Solo OOF AUC | Spearman vs v20 | Nested rank AUC | Δ vs v20 | Folds won |
|---|---|---:|---:|---:|---:|---:|
| TabPFN-4, Prior Labs API | Philipp Singer public OOF | 0.836226 | 0.99393 | 0.838118 | -0.000002 | 0/5 |
| TabPFN v2 | zangar public OOF | 0.829701 | 0.97350 | 0.838120 | +0.000000 | 0/5 |
| FT-Transformer | zangar public OOF | 0.835256 | 0.98997 | 0.838118 | -0.000003 | 0/5 |
| MLP-PLR | zangar public OOF | 0.834413 | 0.98711 | 0.838120 | -0.000000 | 1/5 |
| CatBoost XAI | kirikiti public OOF | 0.835817 | 0.99222 | 0.838118 | -0.000002 | 0/5 |
| LGBM XAI | kirikiti public OOF | 0.835465 | 0.99156 | 0.838120 | +0.000000 | 0/5 |
| TabICLv2, Hugging Face `jingang/TabICL`, context = 5,000 original rows | local GPU | 0.825334 | 0.95654 | 0.838120 | +0.000000 | 0/5 |
| H2O AutoML stacked ensemble | Kaggle, 12 min per fold | 0.833479 | 0.98562 | 0.838120 | +0.000000 | 0/5 |
| DistilBERT, Hugging Face `distilbert-base-uncased`, rows written as text | Kaggle GPU, 1 epoch, 160,000 training rows per fold | 0.828694 | 0.97007 | 0.838120 | +0.000000 | 0/5 |

TabPFN-4 test predictions have Spearman correlation 0.99342 with the live 0.83936 submission. Liam O'Brien's TabPFN-4 test predictions have correlation 0.99514 with that submission. Gaurav Dutta's TabPFN-3.5 test predictions, titled with public score 0.83589, have correlation 0.98765.

H2O selected `StackedEnsemble_AllModels` on all five folds. Fold AUCs: 0.833544, 0.834038, 0.832721, 0.833769, 0.833347. Runtime 3769 s.

The original dataset has 5,000 rows and zero exact feature overlap with competition train. TabICLv2 used those rows as its in-context training set and predicted every competition training row.

## Still running

- [s6e12-tabicl-v2-5f-d20](https://www.kaggle.com/code/akhilchintu987/s6e12-tabicl-v2-5f-d20): TabICLv2, 100,000-row context drawn from each fold's training rows. Status RUNNING.
- [s6e12-distilbert-text-5f-d20](https://www.kaggle.com/code/akhilchintu987/s6e12-distilbert-text-5f-d20): finished. Fold AUCs 0.828153, 0.831805, 0.826586, 0.827629, 0.829892. Out-of-fold ids match `train.csv`. Runtime 6246 s. Nested blend weight is 0 on all five folds.
- [s6e12-google-ydf-oblique-5f](https://www.kaggle.com/code/akhilchintu987/s6e12-google-ydf-oblique-5f): corrected YDF version 3. Status RUNNING.

ChatGPT was not called: this machine has no OpenAI API key.

## Decision

None of the completed alternative models improves `v20_pure`. None reaches the top-3 submission bar. No competition submission was made.

Kaggle run that finished: [s6e12-h2o-automl-5f-d20](https://www.kaggle.com/code/akhilchintu987/s6e12-h2o-automl-5f-d20).
