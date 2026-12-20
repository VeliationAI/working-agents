# S6E12 live recon (`2026-12-20 03:10 UTC`)

Read-only Kaggle refresh via `KaggleApi`. **0 submissions** in this pass.

## Leaderboard
| Rank | Team | Public LB | Subs |
|---:|---|---:|---:|
| 1 | proofbytrustmebro | **0.84203** | 60 |
| 2 | Some Blend | **0.84187** | 14 |
| 3 | URAD | **0.84164** | 10 |
| 4 | Anes Meftah | **0.84066** | 24 |
| 5 | Forever21 | **0.84007** | 5 |
| 10 | VELVRIN | **0.83930** | 54 |
| 26 | Akhil Vydyula | **0.83925** | 16 |

- Teams: **2,277**
- Our score: **`0.83925`** (ref `60139138`, `submission_part4_083925_prepared.csv`)
- Rank moved `#23` → `#26` because more teams reached `0.83925` / `0.83926`
- Gap to #1: **`0.00278`**
- Teams `>= 0.84000`: **5**
- Daily quota: **1 / 5** used on 2026-12-20 UTC

## 0.84 teams
- `proofbytrustmebro`, `imdonut` / Some Blend, `chenghangliu`: **no public kernels**
- `uradkr`: only unrelated ARC kernels
- Discussion `769820` (“How did everyone suddenly get 0.84+”): still **0 comments**
- No public 0.84 method appeared

## Public kernels / datasets since last recon
- Public ceiling remains **`0.83925`**: `goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83925`
- Sibling lab: `katsudonchan/road-to-19th-0-83925-s6e12-public-lab` — same 4 CSVs, MD5-identical to goodpjw `0.83925`
- New analysis notebook: `denpugovkin/attrition-when-does-a-negative-weight-help` (OOF published; independent model `0.836014`)
- New DGP kernel: `baseershah/s6e12-lgbm-3leaf-dgp-cv-0-83704` (OOF `0.837005`)
- Dataset `amanatar/s6e12-5fold-canonical-oof-bank` updated `2026-12-19 10:16 UTC` — **49 canonical members, v20_pure claimed `0.838120`**. This bank was **not** in the 403-model audit.
- No new `orig_2026` v2 dataset
- Newest unrelated kernels after 00:39 UTC: shallow trees / daily experiments; none published a 0.84 method

## Discussions
- `769820`: still unanswered
- `769367`: ranking errors concentrate in mid-risk pairs; residual models have not lifted stacks
- `764069`: original-data generator reconstruction; burnout/WLB equations published. Competition-data slopes are shrunk vs the original recipe
- `769787` / `769344`: CV→LB offset and public-LB noise floor unchanged

## Our kernels
- Gemma-3 270M LoRA v5: **RUNNING**
- YDF oblique 5-fold: **RUNNING**
- Local GenTF-Base: still no checkpoint from the earlier abort
