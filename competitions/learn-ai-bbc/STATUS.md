# Learn AI BBC — Campaign Status

## Goal
Top-1 vs historical public leaderboard on BBC News 5-way classification.

## Competition
- https://www.kaggle.com/competitions/learn-ai-bbc
- Metric: **accuracy**
- Deadline: 2019-03-23 (community / Learn AI; submissions still score)
- Train 1490 / Test 735 / 5 classes: business, entertainment, politics, sport, tech
- Historical public top: **0.98231** (= 722/735)

## Result (current best)
| Field | Value |
|---|---|
| Best CV (OOF) | **0.98255** (`blend_top3` = SVC C=1 + SVC C=2 + SGD log) |
| Public score | **0.98367** (= 723/735) |
| Private score | **0.98367** |
| Submission ref | **59994472** |
| Gap to historical #1 | **+0.00136** (beat 0.98231) |
| Feasibility note | Historical LB API still lists 2019 freeze (9 teams, top 0.98231). Our scored run exceeds that bar. |

## Kernels / artifacts
| Artifact | Role | Path / URL |
|---|---|---|
| Kaggle notebook | Public repro | https://www.kaggle.com/code/akhilchintu987/bbc-tfidf-blend-top1 |
| Local blend notebook | Same recipe | `notebooks/bbc_tfidf_blend.ipynb` |
| Train baseline | CV + submissions | `src/train_baseline.py` |
| Train strong | Multi-seed C-grid bag (optional ablation) | `src/train_strong.py` |
| Submit helper | Kaggle API | `src/submit.py` |

## Submit ladder
| Ver | Date | Public | Private | Notes | Ref |
|---|---|---|---|---|---|
| v1 blend_top3 | 2026-12-17 | **0.98367** | 0.98367 | TF-IDF word(1–2)+char_wb(3–5); Calibrated LinearSVC C∈{1,2} + SGD log soft-vote | 59994472 |

## Local CV (stratified 5-fold)
| Model | OOF acc | Fold mean±std |
|---|---|---|
| svc (C=1, calibrated) | 0.98054 | 0.98054±0.00251 |
| svc_c2 | 0.98054 | 0.98054±0.00251 |
| sgd_log | 0.97987 | 0.97987±0.00475 |
| ridge | 0.98054 | 0.98054±0.00251 |
| cnb | 0.97181 | 0.97181±0.00658 |
| blend (all) | 0.98188 | 0.98188±0.00455 |
| **blend_top3** | **0.98255** | **0.98255±0.00391** |

## Path / next ablations (if chasing further)
1. Finish `train_strong.py` multi-seed × C-grid bag; submit if OOF > 0.98255
2. Error analysis on OOF confusions (politics↔business, tech↔entertainment)
3. Optional: sentence-transformer embeddings + linear head stacked with TF-IDF (only if offline packages available)
4. Push public Kaggle notebook + attach as code submission for reproducibility

## Do not
- Touch unrelated campaigns (name-that-llm, titanic, playground-s6e12, …)
- Commit `.env` / kaggle.json / raw zip caches with secrets
