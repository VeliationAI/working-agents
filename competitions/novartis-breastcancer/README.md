# Novartis — Breast Cancer Progression Prediction (`novartis-breastcancer`)

End-to-end survival-ranking solution for the Kaggle Featured competition [Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer/overview).

## Problem & Metric
- **Task**: Day-99 landmark survival ranking (`PROGRESSDAY > 99`, all features collected `<= Day 99`) for Ribociclib-treated HR+/HER2− advanced breast cancer patients.
- **Evaluation**: **Domain-Stratified Harrell's Concordance Index (C-index)** (higher is better):
  $$\text{Score} = \frac{1}{2} C(\text{STUDYTYPE} = 1) + \frac{1}{2} C(\text{STUDYTYPE} = 2)$$
- **Core Challenge — Zero-Shot Cross-Study Domain Shift**:
  - `train.csv` (`n = 1,146`, 606 events / 540 censored) contains **100% `STUDYTYPE = 2`** (observational registry).
  - The hidden test set (`~920` patients, swapped at rerun; 35% public / 65% private) contains both **`STUDYTYPE = 1`** (interventional Phase III RCT, `~346` patients, 50% of score) and **`STUDYTYPE = 2`** (registry, `~574` patients, 50% of score).
  - 60 columns are all-zero in train (`THERAPY5`, 56 `CMATC_` columns with disjoint codes in `STUDYTYPE = 1`, 3 `SAEHLG_` columns); `ECG.csv` lacks `QRSINTERV`/`PRINTERV` in `STUDYTYPE = 1` and contains raw `QTCFTIME` outliers requiring Fridericia recomputation from `QTINTERV` and `RRINTERV`; `HISTGRAD = 99` encodes Unknown.

## Key Engineering & Modeling Ideas
1. **Clinical Feature Engineering (`V2` + `V3`)**:
   - Decomposed `PriorMED` into **Endocrine Therapy (`PTMEDNAM 1–4`)** vs **Chemotherapy (`PTMEDNAM 5`)** with smooth exponential decay (`exp(-TFI / tau)`, `0` for de novo, `1` for ongoing) plus last ET drug class, duration, span, progression-induced discontinuation, and chemo-before-ET ordering.
   - Conditioned Disease-Free Interval (DFI) on **recurrent** (`STAGEINIT < 8`) vs **de novo** (`STAGEINIT = 8`) patients.
   - Cleaned `HISTGRAD = 99 -> NaN`, Fridericia-recomputed `QTCFTIME`, Day-99 exponentially weighted `ECOG`, `PriorRAD` lymph-node / palliative indicators, unified `QS1`/`QS2` symptom-minus-function QoL composites, and metastatic site interactions (`METALOC4` liver, `METALOC3` CNS, `RECSTATUS2` PR−).
   - Removed recording-intensity count columns (`CMCOUNT`, `MHCOUNT`, `CTCCOUNT`, `SAECOUNT` ratios/logs), schedule/visit-count columns, `QRS/PR`, `CMATC_`, and `_isna` missingness flags from the `STUDYTYPE = 1` trial-safe feature views.
2. **Multi-Family Survival Models** (zero external internet dependencies):
   - **Landmark-shifted (`T - 99`) & unshifted Parametric AFT Ridge**: Log-Logistic, Student-t (`df=3`), Log-Normal, Weibull, plus RCT-eligibility propensity-weighted Log-Logistic AFT (`1.8×`).
   - **Spectral RKHS Kernel AFT & CoxPH**: Exact centered kernel eigendecomposition (`Poly-2`, `RBF`, `Laplacian`) with Log-Logistic AFT and Breslow CoxPH heads.
   - **Direct Pairwise RankNet-Ridge & Breslow CoxPH-Ridge**.
   - **IPCW Multi-Horizon Classifiers & Discrete-Time Hazard**: Inverse-probability-of-censoring-weighted (`h = 249, 399, 639, 999` days) Logistic Regression, CatBoost, and ExtraTrees, plus discrete-time hazard CatBoost (RMST risk).
   - **Bounded Tree Survival Models**: CatBoost `SurvivalAft` (`Normal` / `Logistic`), XGBoost `survival:cox` (depth 1–2), ExtraTrees on Breslow martingale residuals.
   - **Orthogonal Heavy-L2 Multi-View Experts**: Dedicated `exp_ecg` (`alpha=50`, 38 shared ECG features incl. on-treatment RR/HR/QTcF) and `exp_vs` (`alpha=80`, 84 longitudinal VS features) late-fusion risk scores (`r ≈ 0.04–0.15` with core AFT).
3. **Two-Head Domain-Shift Blending**:
   - Separate `STUDYTYPE = 1` (trial-safe, higher bounded-tree share) and `STUDYTYPE = 2` (registry, higher linear/kernel AFT share) rank-blend heads applied independently within each `STUDYTYPE` stratum.
4. **Validation**:
   - Repeated stratified K-fold CV (stratified on event × 5-quantile time) tracking `all`, `rct_elig`, `complete`, `rct_nsai`, `young_premeno`, and `fulvestrant` proxy slices, plus a synthetic 920-row hidden-test stress suite.

## Directory Layout
```
competitions/novartis-breastcancer/
├── .gitignore
├── README.md
├── STATUS.md              # Live LB bar, CV progression, submission log, next steps
├── notebooks/
│   ├── sub1/, sub1_nb/    # Sub 1: 17-model 5x10 Kernel/Parametric AFT ensemble (LB 0.70)
│   ├── sub2/, sub2_nb/    # Sub 2: 27-model 5x5 Two-Head V3 + Trees + IPCW + ECG/VS experts
│   └── sub3/, sub3_nb/    # Sub 3: (if pushed)
├── src/                   # EDA, ablations, metrics, feature pipelines, experiments, packagers
├── reports/               # Local notes / gitignored LB archives
└── submissions/           # Gitignored local CSV outputs
```
