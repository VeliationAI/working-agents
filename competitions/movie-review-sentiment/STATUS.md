# Movie Review Sentiment — Campaign Status

## Goal
Maximize **categorical accuracy** under Kernels Only. Historic #1 (**0.99284**) is not realistic (probe / leakage, not a generalizable model). **Honest #1 achieved:** DeBERTa-v3-base FP32 v5 scored **0.71691**, beating LB #2 (`BigBugTheory`, `0.71468`) by **+0.00223**.

## Competition
- https://www.kaggle.com/competitions/movie-review-sentiment-analysis-kernels-only
- Metric: categorical accuracy (5-class phrase sentiment 0–4)
- Deadline: 2018-09-24 (ended; Knowledge / late submissions open)
- Kernels Only → direct CSV upload returns HTTP 400; must submit via `competition_submit_code` / notebook UI

## Leaderboard bar (API, 2026-12-17)
| Rank | Team | Score |
|---|---|---|
| 1 | Raeid Saqur | **0.99284** (probe / non-ML) |
| **Ours** | `akhilchintu987` (late) | **0.71691** (DeBERTa-v3-base v5 — **#1 honest / #2 overall equiv**) |
| 2 | BigBugTheory | **0.71468** (prior honest #1 bar) |
| 3 | Prithiviraj Damodaran | 0.70172 |
| 4 | binrui shen | 0.69970 |
| ~20 | Welinder | 0.69032 |

- Margin over prior honest #1 (`0.71468`): **+0.00223**
- Margin over #3 (`0.70172`): **+0.01519**
- Gap to historic #1 (`0.99284`): **0.27593** (not reachable honestly)

## Kernels
| Kernel | Role | URL | Status |
|---|---|---|---|
| TF-IDF + LinearSVC/LogReg | Fast CPU baseline | https://www.kaggle.com/code/akhilchintu987/mrs-tfidf-svc-baseline | COMPLETE (v1) |
| DistilBERT fine-tune | GPU transformer climb | https://www.kaggle.com/code/akhilchintu987/mrs-distilbert-fine-tune | COMPLETE (v1) |
| DeBERTa-v3-base fine-tune | Best honest model (FP32) | https://www.kaggle.com/code/akhilchintu987/mrs-deberta-v3-base | COMPLETE (v5) |

## Local / Val CV
| Model | Split | Accuracy | Notes |
|---|---|---|---|
| TF-IDF word(1–2)+char(3–5) LinearSVC | Stratified 3-fold (local) | **0.66019** | Folds: 0.6599, 0.6592, 0.6615 (`reports/baseline_cv.json`) |
| DistilBERT-base-uncased (3 ep, 64 tok) | Stratified 8% holdout (Kaggle GPU) | **0.70372** | Best epoch val |
| DeBERTa-v3-base FP32 (3 ep, 72 tok) | Stratified 8% holdout (Kaggle GPU) | **0.71037** | Best epoch 3 val (`val_loss=0.6988`); beat val on LB (`0.71691`) |

*(Full 5-fold + SentenceId GroupKFold script is in `src/train_tfidf.py`.)*

## Submit ladder
| Ver | Date | Public / Private | Notes | Ref |
|---|---|---|---|---|
| TF-IDF baseline v1 | 2026-12-17 | **0.64579** / 0.64579 | Word(1–3)+char(3–5) LinearSVC+LogReg | `59994239` |
| DistilBERT v1 | 2026-12-17 | **0.68999** / 0.68999 | 3 ep, `distilbert-base-uncased` (val 0.7037) | `60000890` (dup `60000933`) |
| **DeBERTa-v3-base v5** | 2026-12-18 | **0.71691** / 0.71691 | 3 ep FP32, `microsoft/deberta-v3-base` (val 0.7104) — **best** | `60036866` |

## Optional further climb (0.72+)
1. **5-fold / multi-seed DeBERTa-v3-base** (or `deberta-v3-large`) + **parent-sentence context** paired with each phrase.
2. **Soft-vote logits/probabilities** across DeBERTa-v3-base + RoBERTa-large/base + DistilBERT in one blend kernel.
3. Validate ablations with **`SentenceId` GroupKFold** so CV tracks LB cleanly.

## Do not
- Attempt test-label probing to chase 0.99284
- Modify unrelated campaigns (`name-that-llm`, `generalist-gaming-agent`, `titanic`, `playground-s6e12`, `petfinder`)
