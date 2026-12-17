# Name That LLM — Top-1 Campaign Status

## Goal
Maximize **private** balanced accuracy (18-way model attribution). Public LB ≈ 40% of test; private decides rank.

## Competition
- https://www.kaggle.com/competitions/name-that-llm
- Metric: balanced accuracy (macro recall)
- Deadline: Jan 13, 2027
- Code competition → `submission.parquet`
- Top public ≈ **0.84** (as of Dec 2026)

## Kernels
| Kernel | Role | URL |
|---|---|---|
| TF-IDF + LinearSVC | Fast board score | https://www.kaggle.com/code/akhilchintu987/ntl-tfidf-svc-baseline |
| Top-stack fork (0.744 lineage) | Competitive public stack | https://www.kaggle.com/code/akhilchintu987/ntl-top-stack-calibration-fork |

## Local CV (prompt-grouped)
- TF-IDF word(1–2)+char(3–5) LinearSVC: **OOF balanced_acc ≈ 0.299**

## Submit ladder
| Ver | Date | Public | Notes | Finalist? |
|---|---|---|---|---|
| baseline v1 | 2026-12-16 | pending | Submitted ref=59993635 (TF-IDF SVC) | |
| topstack v1 | 2026-12-16 | pending | Submitted ref=59993640 (0.744 lineage fork) | |

## Path to top-1
1. Land baseline on LB
2. Run top-stack fork (LoRA readers + ATLAS + calibration) once datasets attach cleanly
3. Iterate sibling odds / Sinkhorn / typography guards with one change per submit
4. Validate with fresh host-style generations (CV that tracks LB)

## Do not
- Trust full 18-per-prompt Hungarian CV (overfits vs sparse test groups)
- Chase public-only decoy hyperparameters from forked notebooks without ablations
