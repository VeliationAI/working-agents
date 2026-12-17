# Disaster Tweets status — path to #1

**Competition:** [nlp-getting-started](https://www.kaggle.com/competitions/nlp-getting-started)  
**Metric:** F1  
**Deadline:** Getting Started (rolling)

**Best CV F1:** 0.80803 (`submission_ensemble.csv`, classic 0.45 + DistilBERT 0.55)  
**Best public F1:** **0.83205** (ref `60029936`)  
**Public #1:** 1.00000 (gap **0.16795**)

## Leaderboard bar (2026-12-17 snapshot, 818 teams)

| Tier | Public score | Notes |
|------|--------------|-------|
| #1 | **1.00000** | 9 teams; original-label / CrowdFlower DFE match |
| Near-perfect | 0.99785 | Same family |
| Partial leak | ~0.9629 | Incomplete match |
| Strong honest | ~0.8584 | Best <0.90 entry; transformer ensembles |
| Median | ~0.8124 | |

**Feasibility note:** this playground is saturated by exact-match reconstructions of the original CrowdFlower DFE labels. Pure NLP modeling cannot close the gap to 1.00000; realistic honest SOTA is roughly **0.84–0.86** (gap to best honest ~0.026).

## Runs

| Run | CV F1 | Public F1 | Submission ref | Notes |
|-----|-------|-----------|----------------|-------|
| TF-IDF LogReg (word+char+kw) | 0.76728 | 0.79711 | `59994128` | `class_weight="balanced"`, thr 0.4496 |
| DistilBERT-base 5-fold | 0.80464 | 0.82960 | `60005837` | 3 epochs, bs 32, max_len 96, lr 2e-5, thr 0.52 |
| TF-IDF + DistilBERT blend | **0.80803** | **0.83205** | `60029936` | classic_w 0.45, thr 0.52 |

Submission page: https://www.kaggle.com/competitions/nlp-getting-started/submissions

## Next ablations (honest NLP)

1. **Stronger backbones:** fine-tune `microsoft/deberta-v3-base` and `cardiffnlp/twitter-roberta-base-sentiment` (or `roberta-large`) with 5-fold CV and blend with DistilBERT.
2. **Text & target cleaning:** fix the 18 conflicting-label duplicate tweets in `train.csv` and try lightly uncleaned text for RoBERTa/DeBERTa (casing/punctuation/hashtags help).
3. **Keyword/location:** test out-of-fold regularized target encoding on `keyword` (and cleaned `location`) rather than raw one-hot; keep an eye on CV leakage.
4. **Pseudo-labeling:** add high-confidence test predictions and retrain fold models.
5. **Literal #1 (meta-game, not NLP):** exact-match test tweets against the original CrowdFlower DFE CSV (note: only 78 exact text overlaps exist between `train.csv` and `test.csv`).
