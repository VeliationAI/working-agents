# Titanic (Kaggle) — STATUS

Competition: https://www.kaggle.com/competitions/titanic  
Goal: strongest **legitimate** public score (competition train/test only — no encyclopedia / leaked test labels). Perfect `1.00000` on the public LB (~319 teams) is treated as leakage, not a fair #1 target.

## Best results (this campaign)

| Submission | Public LB | Approx rank / ~10.6k | Notes |
|---|---|---|---|
| **v3d kill uncertain Pclass 2+3 women + boyfam** | **0.81339** | **~490** (ties) | **Best.** File: `submissions/submission_p23_boyfam.csv` |
| v3c kill3 + boyfam | 0.81100 | ~574 | Kill boys in families where ML killed 3rd-class women |
| v3b WCG + ML kill uncertain 3rd-class women | 0.80861 | ~670 | |
| v3 hybrid WCG-homogeneous + full stack | 0.80382 | ~715 | |
| v3b WCG-first strong ML flips | 0.80143 | | |
| v3 WCG homogeneous family overrides | 0.79904 | | |
| **EDA-v2 `ens4_eq` (LR+SVC+RF+Cat, 10×5 RSKF)** | **0.79186** | — | Ref `60077083`. `submissions/submission_eda_v2.csv`. 10×5 RSKF `0.85073` (+0.00225 vs `p23` LOO `0.84848`); +0.03110 over prior pure ensemble (`0.76076`), but WCG-first hybrid `0.81339` stays best (preserved `submission.csv`). |
| Prior WCG / companion flips | 0.77511 | ~median | Campaign start |
| v3 ensemble-only (LR-heavy OOF) | 0.76076 | | Overfit OOF; worse LB |
| v2 Cat+LGB+RF | 0.77272 | | |
| v1 Cat+LGB+XGB | 0.77033 | | |

### Local metrics (v3 / v3b)

- WCG LOO train accuracy: **0.84736** (improved group IDs vs prior 0.835)
- kill3+boyfam / p23 train accuracy: **0.84848**
- Ensemble OOF: **0.85297** — did **not** beat WCG-first hybrids on LB
- Gender baseline train: 0.78676
- **EDA-v2 (2026-12-18):**
  - `WCG-v2` exact LOO (with `Ticket[:-1]` + exact-ticket companion + cabin-sharing rescue): **0.84961** (`+0.00225` vs prior WCG `0.84736`)
  - Repeated 10×5-fold `StratifiedKFold` (fixed `@0.5`): `SVC` `0.85522`, `LGBM` `0.85522`, `ENS4_EQ` (`LR+SVC+RF+Cat`) **0.85073** (LL `0.36415`), `ENS6_EQ` `0.84961` (AUC `0.89884`, LL `0.36456`), `NOWCG_6` `0.83165`
  - `StratifiedGroupKFold(5)` (grouped by `Ticket`): `ENS6_EQ` `0.80135` (AUC `0.86587`, LL `0.42920`)
  - EDA artifacts: `reports/eda_summary.md` and `reports/eda/*.png` (3 plots). Key finding: `TicketGroupSize != FamilySize` for `284/1,309` (`21.7%`) passengers (fixed `FarePerPerson = Fare / TicketGroupSize`), and within-ticket homogeneity for women/boys (`n>=2`) is `96.88%` (`64` tickets).

### Leaderboard honesty check (public CSV snapshot 2026-12-17)

- ~10,656 teams; median ≈ **0.77511**
- `Score == 1.0`: ~319 teams (leakage / non-generalizing)
- Strong honest band historically: **~0.82–0.83** (e.g. Deotte-style WCG ≈0.83253 → rank ~380 **including** cheaters)
- Our **0.81339** is well above gender baseline and prior 0.775, still **~0.02** short of the classic honest ceiling and far from true #1 while 1.0s dominate the top

## Approach

1. **Woman-Child-Group (WCG)** defaults: women/boys live, adult men die, large 3rd-class families die; **homogeneous** train WC group overrides with ticket + surname/fare family IDs (`train_v3.py`).
2. **Logistic OOF** with fold-safe `GrpWCSurv` features.
3. **Winning rule layer**: start from WCG; use ML to **kill uncertain Pclass 2–3 women** (no homogeneous evidence) when `p(survive) < thr`; also kill **boys in those same families** (`submission_p23_boyfam.csv`).
4. No external passenger fate list.

## Next ablations (toward ~0.82–0.83)

1. Closer Deotte WCG+XGB reproduction (group construction / boy rescue edge cases).
2. Cabin-sharing groups for singleton tickets that are still families.
3. Nested CV for any blend weights (simplex search overfit OOF badly).
4. Pseudo-label only high-confidence test members that complete a train family; rebuild group rates once.
5. Do **not** chase `1.00000` via leaked labels.

## Reproduce / submit

```bash
.\.venv\Scripts\python.exe competitions\titanic\src\train_v3.py
# from competitions/titanic/src:
.\.venv\Scripts\python.exe train_v3b.py
.\.venv\Scripts\python.exe competitions\titanic\src\submit.py --file competitions\titanic\submissions\submission_p23_boyfam.csv --message "p23 boyfam"
```

`submissions/submission.csv` currently mirrors the best public file (`submission_p23_boyfam.csv`).

Do not commit `.env` / Kaggle credentials.
