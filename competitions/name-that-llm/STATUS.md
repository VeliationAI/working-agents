# Name That LLM — Top-1 Campaign Status

## Goal
Maximize **private** balanced accuracy (18-way model attribution). Public LB ≈ 40% of test; private decides rank.

## Competition
- https://www.kaggle.com/competitions/name-that-llm
- Metric: balanced accuracy (macro recall)
- Deadline: **2027-01-14 23:59 UTC** (verified live via `KaggleApi` on 2026-12-18)
- Code competition (`isKernelsOnly=True`) → `submission.parquet` (`id`, `model`)
- Teams: **10,472** (as of 2026-12-20)
- Top public LB: **#1 `0.844`** (NguyenThanhNhan), #2 UC Berkeley `0.842`, #10 `0.825`
- Our live score: **`0.744`**, rank **#1679**
- Daily submission quota: **5 / day**

## Kernels & Artifacts
| Artifact | Role | URL / Path |
|---|---|---|
| TF-IDF + LinearSVC | Fast board score | https://www.kaggle.com/code/akhilchintu987/ntl-tfidf-svc-baseline |
| Top-stack fork (0.744 lineage) | Competitive public stack (35-input GPU ensemble: 6 LoRA readers + GLM-5.3 INT4 + Kimi-K3 INT3 + GPT CLM + ATLAS) | https://www.kaggle.com/code/akhilchintu987/ntl-top-stack-calibration-fork |
| EDA & plots | 4 EDA plots + 1 CV/confusion plot + summary | `reports/eda_summary.md`, `reports/eda/` |
| EDA-v2 local pipeline | Multi-view TF-IDF + 140 stylometric features + 10-model nested blend + hard typo mask + Sinkhorn | `src/features.py`, `src/train_eda_v2.py`, `reports/oof_eda_v2.npz` |
| `pngy_residual` EDA upgrade | Drop-in replacement for 0.744 stack cell 15 (fixes `""` bug, drops all-zero markdown cols, adds spaced em-dash / quote ratios / rhythm; 90f, `C=0.010`) | `kaggle/ntl_top_stack/pngy_residual_eda_v2.py` |

## Local CV (5-fold `GroupKFold` by `prompt_id`, row-independent, unseen prompts)
| Pipeline | OOF Balanced Acc | Family BA (6-way) | LogLoss | Delta vs Baseline |
|---|---:|---:|---:|---:|
| TF-IDF word(1–2)+char_wb(3–5) LinearSVC (v1) | `0.2989` | — | — | — |
| `logreg_dense` (140 EDA tabular features only) | `0.3101` | `0.5380` | `1.9848` | `+0.0111` |
| `svc_style_only` (topic-stripped views only) | `0.3449` | `0.5621` | `2.0412` | `+0.0459` |
| `svc_mv_strong_reg` (`C=0.18`, multi-view) | `0.3834` | `0.5928` | `1.9033` | `+0.0845` |
| `logreg_multiview` (best single model) | `0.3878` | `0.6072` | `1.7922` | `+0.0889` |
| Nested SLSQP blend (10 models) | `0.3919` | `0.5821` | `1.7649` | `+0.0930` |
| + Hard typography mask (train-fold zeros) | `0.3923` | — | — | `+0.0934` |
| **+ Damped Sinkhorn (`lam=0.75`, unsupervised)** | **`0.4016`** | **`0.6114`** | — | **`+0.1026`** |

- Note: Verified local submission saved to `submissions/submission_eda_v2.parquet` (3 visible rows). **Not submitted** because `0.4016` standalone CPU CV does not beat our `0.744` GPU LLM-stack submission (`59993640`); 5/5 daily quota preserved.
- `pngy_residual_eda_v2.py` within-family 5-fold `GroupKFold` vs upstream `pngy_residual.py` (52f, `C=0.03`): improves Log-Loss on **all 4 families** (Claude `1.3910 → 1.3040`, BA `+0.0362`; GPT `1.4371 → 1.4288`, BA `+0.0173`; GLM `0.7220 → 0.6895`, BA `+0.0467`; Gemini `1.2734 → 1.2614`, BA `-0.0050`).

## Submit ladder
| Ver | Date (UTC) | Public LB | Ref | Notes | Finalist? |
|---|---|---:|---|---|---|
| baseline v1 | 2026-12-17 | `0.296` | `59993635` | TF-IDF LinearSVC baseline (`ntl-tfidf-svc-baseline`) | |
| topstack v1 | 2026-12-17 | **`0.744`** | `59993640` | 0.744 lineage fork (`ntl-top-stack-calibration-fork`) | ✓ |
| eda-v2 (local) | 2026-12-18 | *not submitted* | — | `0.4016` OOF CV (`+0.1026` vs baseline); quota preserved vs `0.744` GPU stack | |
| 0.754 reader 2.20 | 2026-12-20 | *pending* | `60139339` | Fork of `kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20` (`ntl-0754-reader220-fork` v1). Preview wrote 3 valid rows. Full scoring rerun pending. | |

## Path to top-1
1. ~~Land baseline on LB~~ (`0.296`, ref `59993635`)
2. ~~Run top-stack fork (0.744 lineage)~~ (`0.744`, ref `59993640`)
3. **In flight:** public stack moved from `0.744` to `0.754`. Submitted `ntl-0754-reader220-fork` (ref `60139339`). After the score lands, only then try the `pngy_residual_eda_v2` swap or sibling-odds changes, one change per submit.
4. Iterate sibling odds / Sinkhorn / GLM–Claude (47% confusion without GLM weights) & Kimi–GPT (41% confusion without Kimi weights) / GPT-5.6 sibling discrimination, with one change per submit.
5. Validate with fresh host-style generations (CV that tracks LB).

## Do not
- Trust full 18-per-prompt Hungarian CV (overfits vs sparse test groups)
- Chase public-only decoy hyperparameters from forked notebooks without ablations
- Use supervised per-class multiplier tuning on OOF (overfit `0.3923 → 0.3901` in nested CV; use unsupervised damped Sinkhorn instead)
