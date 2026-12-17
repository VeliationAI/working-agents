# NLP Getting Started — Disaster Tweets

Kaggle: [nlp-getting-started](https://www.kaggle.com/competitions/nlp-getting-started)

Binary tweet classification (disaster vs not). Metric: **F1**.

## LB reality check

This Getting Started playground is **saturated**. Public #1 is **1.00000** via original CrowdFlower / DFE label reconstruction (exact text/id match), not from modeling. Strong honest NLP typically lands around **~0.83–0.86** F1.

## Approach

1. Light tweet cleaning (URLs, mentions, hashtags) — `src/clean.py`
2. **TF-IDF** word(1–2) + char(3–5) + keyword one-hot → LogisticRegression + LinearSVC, threshold-tuned OOF F1
3. **DistilBERT** (optional DeBERTa-v3-small) fine-tune, 5-fold, threshold-tuned
4. Rank/probability blend → `submissions/submission.csv`

Keyword is used as a **feature**, not as a hard label from keyword→target rates (historical leakage trap).

## Run

```powershell
cd competitions\nlp-getting-started
..\..\.venv\Scripts\python -u -m src.train_tfidf
..\..\.venv\Scripts\python -u -m src.train_bert --model distilbert-base-uncased --epochs 3
..\..\.venv\Scripts\python -u -m src.ensemble
..\..\.venv\Scripts\python -m src.submit --message "ensemble tfidf+distilbert"
..\..\.venv\Scripts\python -m src._lb
```

## Data

Downloaded via Kaggle API into `data/` (`train.csv`, `test.csv`, `sample_submission.csv`).
