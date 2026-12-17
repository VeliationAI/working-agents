# Movie Review Sentiment — Campaign Status

## Goal
Maximize **categorical accuracy** under Kernels Only. Honest top-1 vs historic **0.99284** is **not realistic** (probe / leakage, not a generalizable model). Target the real competitive band (**≥0.70**, chase **~0.715**).

## Competition
- https://www.kaggle.com/competitions/movie-review-sentiment-analysis-kernels-only
- Metric: categorical accuracy (5-class phrase sentiment 0–4)
- Deadline: 2018-09-24 (ended; Knowledge / late submissions open)
- Kernels Only → direct CSV upload returns HTTP 400; must submit via `competition_submit_code` / notebook UI

## Leaderboard bar (API, 2026-12-17)
| Rank | Team | Score |
|---|---|---|
| 1 | Raeid Saqur | **0.99284** (probe / non-ML) |
| 2 | BigBugTheory | **0.71468** ← honest #1 bar |
| 3 | Prithiviraj Damodaran | 0.70172 |
| 4 | binrui shen | 0.69970 |
| ~10 | akashdeepjassal | 0.69344 |
| ~20 | Welinder | 0.69032 |
| **Ours** | `akhilchintu987` (late) | **0.68999** (DistilBERT v1, ~top-21 equiv) |

- Gap to honest #2 (`0.71468`): **0.02469**
- Gap to #3 (`0.70172`): **0.01173**
- Gap to historic #1 (`0.99284`): **0.30285** (not reachable honestly)

## Kernels
| Kernel | Role | URL | Status |
|---|---|---|---|
| TF-IDF + LinearSVC/LogReg | Fast CPU baseline | https://www.kaggle.com/code/akhilchintu987/mrs-tfidf-svc-baseline | COMPLETE (v1) |
| DistilBERT fine-tune | GPU transformer climb | https://www.kaggle.com/code/akhilchintu987/mrs-distilbert-fine-tune | COMPLETE (v1) |
| DeBERTa-v3-base fine-tune | Next transformer climb | https://www.kaggle.com/code/akhilchintu987/mrs-deberta-v3-base | RUNNING (v5, FP32 fix) |

## Local / Val CV
| Model | Split | Accuracy | Notes |
|---|---|---|---|
| TF-IDF word(1–2)+char(3–5) LinearSVC | Stratified 3-fold (local) | **0.66019** | Folds: 0.6599, 0.6592, 0.6615 (`reports/baseline_cv.json`) |
| DistilBERT-base-uncased (3 ep, 64 tok) | Stratified 8% holdout (Kaggle GPU) | **0.70372** | Best epoch val; note holdout is phrase-level, slightly optimistic vs sentence-level |

*(Full 5-fold + SentenceId GroupKFold script is in `src/train_tfidf.py` — run if you want conservative CV.)*

## Submit ladder
| Ver | Date | Public / Private | Notes | Ref |
|---|---|---|---|---|
| TF-IDF baseline v1 | 2026-12-17 | **0.64579** / 0.64579 | Word(1–3)+char(3–5) LinearSVC+LogReg | `59994239` |
| DistilBERT v1 | 2026-12-17 | **0.68999** / 0.68999 | 3 ep, `distilbert-base-uncased` (val 0.7037) | `60000890` (dup `60000933`) |

## Next steps (honest climb toward 0.71+)
1. Wait for **DeBERTa-v3-base** (`akhilchintu987/mrs-deberta-v3-base`) to finish; submit `submission.csv` via `competition_submit_code` (or background poller will submit automatically). Expected ~**0.70–0.71**.
2. **Soft-vote ensemble** inside a single inference/blend notebook: DeBERTa-v3-base + DistilBERT + RoBERTa-base (+ small weight on TF-IDF/LogReg) using saved logits/probabilities rather than hard argmax.
3. **5-fold DeBERTa-v3-base** (or multi-seed) + full-sentence context (concatenate/format parent sentence with phrase) — parent sentence helps disambiguate short subphrases on SST-5.
4. **DeBERTa-v3-large** (if Kaggle GPU budget permits) + threshold/temperature calibration.
5. Switch validation to **SentenceId GroupKFold** when comparing ablations so CV tracks LB faithfully (current phrase-level holdout slightly overstates gains).

## Do not
- Attempt test-label probing to chase 0.99284
- Modify unrelated campaigns (`name-that-llm`, `generalist-gaming-agent`, `titanic`, `playground-s6e12`, `petfinder`)
