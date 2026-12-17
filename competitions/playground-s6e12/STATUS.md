# S6E12 status — path to top-10

**Best public so far: 0.83900** (`submission_cons_top5.csv` — part4-family + FO rank mean)  
**Current rank ≈ #193 / ~1991** (team Akhil Vydyula)  
**Top-10 threshold ≈ 0.83914** (VELVRIN)  
**Public #1 ≈ 0.84164** (URAD) — large jump; not explained by 0.83907 notebooks  
**Gap to top-10 ≈ 0.00014**  
**Daily limit:** 5 — **used** on 2026-12-17 UTC window (v5–v9). Next window after reset.

Metric: **ROC AUC**. Target: `attrition` (Yes/No).

## Own model CV (full-data OOF)
| Member | OOF AUC |
|---|---|
| Super-Bank 352 nested stack | **0.83772** |
| stack133 public | 0.83744 |
| Field-LLR (FO10 + token LR) | 0.83721 |
| FO10 mean | 0.83698 |
| Own XGB shallow | 0.83630 |
| Own LGB shallow + original | 0.83619 |
| Own CatBoost value-token | 0.83472 |

Logistic-on-ranks of Super+s133+FieldLLR+GIRAFFE+own: **OOF 0.83749** (worse than Super alone — collinear, skip).

## Submit log (2026-12-17)
| File | Public LB | Note |
|---|---|---|
| `submission_cons_top5.csv` | **0.83900** | Best — part4/hal/giraffe_v4/who + FO |
| `submission_p4_fo_r60.csv` | 0.83889 | part4 0.60 + FO 0.40 |
| `submission_stack133.csv` | 0.83884 | prior best (Dec 14) |
| `submission_super_only.csv` | 0.83882 | first Super-Bank submit |
| `submission_fo_pure.csv` | **0.83824** | FO main CSV ≠ advertised 0.83903 |
| `submission_fo_super_r90.csv` | 0.83835 | FO-heavy residual hurt |

## What worked
- Public **part4-family** notebooks (~0.83907 advertised) dominate current LB ceiling for us
- Small FO residual into part4-family (top5) beat FO-heavy and Super-alone
- Super-Bank is strong alone (0.83882) but below part4 consensus

## What did not
- FO notebook `submission.csv` is **not** a 0.83903 file for us (0.83824)
- Hand FE / naive FO+super+s133 ledger (prior 0.83873)
- Own LGB/XGB do **not** add to Super-Bank (`adds_anything` ≈ tie)
- Stacking all unique OOF members with logit-on-ranks **hurt** vs Super (0.83749 < 0.83772)

## Next submit window — exact playbook
`python -m src.top_playbook` then `--submit` when quota opens (also `python -m src.build_next_subs`):

1. `submission_part4_pure.csv` — Part-4 bag alone (~0.83907 claimed; **untested**)
2. `submission_p4_fo_r95.csv` — part4 0.95 + FO 0.05 rank
3. `submission_p4_fo_r90.csv` — part4 0.90 + FO 0.10 rank
4. `submission_cons_top5.csv` — known **0.83900** floor
5. FO alt that differs from FO main: `submission_foalt_leader_wide_blend.csv` / `local_pair_final` / `v49_refinement`

## Next ablation (to close 0.00014 → top-10)
1. **Submit part4 pure** — if it lands ≥0.83907, gap shrinks to ~0.00007; may need one more nudge for #10
2. **Probe FO alts** — notebook ships 25+ CSVs; main file flopped; find which one actually scored 0.83903
3. **adds_anything on Field-LLR / FO10** into Super-Bank (bank README claims +0.00001 on 470-stack) — tiny but directional
4. **Hunt #1 (0.84164) method** — public kernels still advertise 0.83907; #1 is a different regime (likely private OOF / newer bank)
5. Multi-seed GenTF / RealMLP only if GPU time; shallow GBDT alone will not beat public stacks

## Selected for final (when ready)
Keep **cons_top5 (0.83900)** + best of next window’s part4-pure / p4-FO residual / FO-alt probes.
