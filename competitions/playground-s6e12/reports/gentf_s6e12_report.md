# Transductive Multi-Order Digit-Level `GenTF-Small` Report — `playground-series-s6e12`

Canonical split: **`StratifiedKFold(5, shuffle=True, random_state=42)`** (`699,689` rows + `5,000` `orig_2026` augmented inside each train fold).  
Hardware: **`NVIDIA GeForce RTX 4050 Laptop GPU`** (`torch.bfloat16`). Runtime: **`76.1 min`**. Params: **`2,806,848`** (`M=42` lossless slots, `V=648` disjoint tokens, `bs=1024`, `pre_ep=6`, `ft_ep=6`, `K_tta=6`).  
**Submissions made:** **0** (all `5/5` daily slots held).

## 1. Column-Order Perplexity Probe (`GenTF-Tiny`, 160k/40k, 2 ep, X-only)
| Column Order | Val NLL (nats/row) | Val Bits/Row | Time (s) |
|---|---:|---:|---:|
| `train_native` | `72.50999` | `104.6098` | 32.0 |
| `orig_native` **(best)** | `72.47841` | `104.5642` | 31.7 |
| `train_reverse` | `72.56377` | `104.6874` | 32.7 |
| `importance_desc` | `72.57157` | `104.6987` | 31.7 |

## 2. Full 5-Fold OOF Performance (`GenTF-Small`)
| Model Variant | OOF AUC | OOF LogLoss | Notes |
|---|---:|---:|---|
| `gentf_small_gen` | **`0.832176`** | `0.35435` | Pure Bayes LLR (`y`-first, `K=6` perms) |
| `gentf_small_disc` | **`0.835703`** | `0.35110` | Discriminative (`y`-last, `K=6` perms) |
| **`gentf_small_joint`** | **`0.835808`** | — | Nested probit blend (`w_gen=0.15`, `corr=0.98268`) |

### Per-Fold Breakdown
| Fold | Best Ep | `gen` AUC | `disc` AUC | `joint50` AUC |
|---:|---:|---:|---:|---:|
| 0 | - | `0.831804` | `0.835651` | `0.835023` |
| 1 | - | `0.833128` | `0.835976` | `0.835763` |
| 2 | - | `0.831302` | `0.835167` | `0.834561` |
| 3 | 6 | `0.832456` | `0.836435` | `0.835567` |
| 4 | 6 | `0.832306` | `0.835615` | `0.835088` |

## 3. Strictly Nested `adds_anything` vs `Part4_v35` (`0.837823` OOF SOTA)
| Candidate | Rank Corr | Nested `w` | Blend AUC | Δ AUC | Folds Won |
|---|---:|---:|---:|---:|---:|
| `gentf_small_gen` | `0.98250` | `0.000` | `0.837823` | **`+0.000000`** | 0/5 |
| `gentf_small_disc` | `0.99297` | `0.015` | `0.837821` | **`-0.000002`** | 1/5 |
| `gentf_small_joint` | `0.99359` | `0.011` | `0.837822` | **`-0.000002`** | 1/5 |
| `gentf_nll` | `0.13566` | `0.000` | `0.837823` | **`+0.000000`** | 0/5 |

## 4. Strictly Nested `adds_anything` vs Own `av_stack` (`0.836618` OOF)
| Candidate | Rank Corr | Nested `w` | Blend AUC | Δ AUC | Folds Won |
|---|---:|---:|---:|---:|---:|
| `gentf_small_gen` | `0.98394` | `0.025` | `0.836941` | **`-0.000000`** | 3/5 |
| `gentf_small_disc` | `0.99381` | `0.154` | `0.836979` | **`+0.000038`** | 4/5 |
| `gentf_small_joint` | `0.99451` | `0.155` | `0.836975` | **`+0.000034`** | 4/5 |

## 5. Unsupervised Row Perplexity `NLL(x)` Diagnostic
- Mean = `72.0136` nats/row (std `5.0175`), `corr(y) = +0.08196`, `corr(Part4_v35) = +0.13566`, dampen interaction `Δ AUC = +0.000000` (`w=0.000`).
