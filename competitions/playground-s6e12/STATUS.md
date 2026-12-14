# S6E12 status — path to #1

**Best public so far: 0.83884** (`submission_stack133.csv`)  
**Current public #1 ≈ 0.83903** (gap ≈ 0.00019)  
**Daily limit:** 5 — used today; next window tomorrow UTC.

## What worked
- Shallow LightGBM (5 leaves, colsample 0.34, L1=4) + original 5k: **OOF 0.83619**
- Public stack133 OOF bank: **LB 0.83884** (best submit)
- Super-Bank 352 nested stack: **OOF 0.83772** (strong; not submitted alone yet)

## What did not
- Hand FE (known day-1 hurt)
- Own LGB does **not** add to Super-Bank (`adds_anything` = tie)
- Naive FO+super+s133 ledger blend: **LB 0.83873** (worse than stack133)

## Tomorrow (5 submits) — ordered plan
1. `submission_super_only.csv` — Super-Bank nested stack alone (expect ~0.8389+)
2. `submission_super_s133.csv` — OOF-tuned rank blend super↔133
3. `submission_fo_pure.csv` — Fixed-Order public file (match 0.83903)
4. Rank-blend FO × Super at 0.8/0.2 and 0.9/0.1 (small FO weight of unique residual)
5. Hold for any new own member that `adds_anything` says helps

## Own model backlog (need unique signal)
- CatBoost **value-token** / staircase (top public members are Field-LLR / GenTF / GLM-boost)
- Shallow XGB depth-2 (training done — check OOF)
- Proper sparse staircase GLM (current GLM OOF 0.831 — too weak)
- Multi-seed GenTF / RealMLP if GPU available

## Selected for final (when ready)
Keep **stack133 (0.83884)** + best of tomorrow’s FO/Super runs.
