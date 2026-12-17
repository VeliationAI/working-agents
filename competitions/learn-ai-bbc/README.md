# Learn AI BBC — BBC News Classification

Kaggle: https://www.kaggle.com/competitions/learn-ai-bbc

## Task
Classify BBC news articles into one of five categories: `business`, `entertainment`, `politics`, `sport`, `tech`.

## Metric
**Accuracy** (fraction of correct `Category` labels on the test set).

Public leaderboard top (historical): **0.98231** ≈ **722 / 735** correct.

## Data
| File | Rows | Columns |
|------|------|---------|
| `BBC News Train.csv` | 1490 | ArticleId, Text, Category |
| `BBC News Test.csv` | 735 | ArticleId, Text |
| `BBC News Sample Solution.csv` | 735 | ArticleId, Category |

## Pipeline
1. Word TF-IDF (1–2 grams) + char_wb TF-IDF (3–5) via `FeatureUnion`
2. Models: LinearSVC, LogisticRegression (saga), SGD (modified_huber)
3. Soft-vote blend of decision/proba scores
4. Stratified 5-fold CV for model selection; full-data refit for submission

```powershell
.\.venv\Scripts\python.exe competitions\learn-ai-bbc\src\train_baseline.py
.\.venv\Scripts\python.exe competitions\learn-ai-bbc\src\submit.py --file competitions\learn-ai-bbc\submissions\submission.csv
```

## Layout
```
competitions/learn-ai-bbc/
  data/           # competition CSVs (gitignored zip / local)
  src/            # training + submit scripts
  notebooks/      # optional Kaggle kernels
  submissions/    # submission CSVs
  reports/        # CV JSON / OOF
  STATUS.md       # live campaign log
```
