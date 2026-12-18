# Movie Review Sentiment Analysis (Kernels Only)

Rotten Tomatoes / Stanford Sentiment Treebank phrase-level **5-class** sentiment (0 = negative … 4 = positive).

- Competition: https://www.kaggle.com/competitions/movie-review-sentiment-analysis-kernels-only
- Metric: **categorical accuracy**
- Deadline: **2018-09-24** (ended; late Knowledge submissions open)
- Constraint: **Kernels Only** — direct CSV upload is rejected (HTTP 400); submit via notebook output (`competition_submit_code` or UI)

## Data

| File | Rows | Notes |
|---|---|---|
| `train.tsv` | 156,060 | `PhraseId`, `SentenceId`, `Phrase`, `Sentiment` |
| `test.tsv` | 66,292 | labels held out |
| `sampleSubmission.csv` | 66,292 | `PhraseId`, `Sentiment` |

Download:

```bash
python -m kaggle competitions download -c movie-review-sentiment-analysis-kernels-only -p data
```

## Results snapshot

| Model | Val / CV | Public LB | Kernel |
|---|---|---|---|
| TF-IDF + LinearSVC/LogReg | 0.6602 (3-fold strat) | **0.64579** | https://www.kaggle.com/code/akhilchintu987/mrs-tfidf-svc-baseline |
| DistilBERT-base-uncased | 0.7037 (8% holdout) | **0.68999** | https://www.kaggle.com/code/akhilchintu987/mrs-distilbert-fine-tune |
| DeBERTa-v3-base | 0.7104 (8% holdout) | **0.71691** *(honest #1)* | https://www.kaggle.com/code/akhilchintu987/mrs-deberta-v3-base |

## Layout

```
competitions/movie-review-sentiment/
  STATUS.md
  README.md
  .gitignore                  # ignores local data/ and submission artifacts
  src/train_tfidf.py          # 5-fold stratified + SentenceId GroupKFold + submission CSV
  reports/baseline_cv.json
  kaggle/
    mrs_tfidf_svc/            # CPU baseline notebook + metadata
    mrs_distilbert/           # GPU DistilBERT notebook + metadata
    mrs_deberta/              # GPU DeBERTa-v3-base notebook + metadata
```

## Honest top-1 note

Historic #1 (`0.99284`) is consistent with test probing / leakage rather than a generalizable model. The real competitive #1 (LB #2) is **0.71468**; #3 is **0.70172**. See `STATUS.md` for next ablations.
