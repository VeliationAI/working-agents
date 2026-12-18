import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore
from models import preprocess_fold
from exp4_breakthroughs import ParametricAFTRidge
from exp5_aft_and_kmodels import get_feature_sets

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_tr)

# 1. Inspect ALL ECG shared features univariate C-index & check ECG in test!
print("=== 1. Univariate C-index of Shared ECG Features (non-NaN subset) ===")
ecg_cols = [c for c in feat_tr.columns if c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day"))]
rows = []
for c in ecg_cols:
    v = feat_tr[c].values
    ok = np.isfinite(v)
    if ok.sum() < 100 or len(np.unique(v[ok])) < 2:
        continue
    ci = concordance_index(T[ok], E[ok], v[ok])
    rows.append((abs(ci - 0.5), ci, ok.sum(), c))
rows.sort(reverse=True)
for _, ci, n, c in rows[:18]:
    print(f"  {c:28s} n={n:4d} C={ci:.4f}")

# 2. Check ECG, VS, QoL, PriorMED pharmacodynamic exposure features directly on raw tables
print("\n=== 2. Check ALL CTCHLG / CTCSOC / SAESOC / MHSOC / MHHLG shared columns ===")
# Remember: in train, all 1146 are STUDYTYPE=2. Check placeholder test STUDYTYPE=1 non-zero overlap + biological plausibility
test_m = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
s1_m = test_m[test_m["STUDYTYPE"] == 1]
med_rows = []
for pfx in ("MHSOC_", "MHHLG_", "CTCSOC_", "CTCHLG_", "SAESOC_", "SAEHLG_"):
    for c in [x for x in main_tr.columns if x.startswith(pfx)]:
        v = (main_tr[c].fillna(0) > 0).astype(float).values
        n = int(v.sum())
        if n < 15:
            continue
        ci = concordance_index(T, E, v)
        s1_any = int((s1_m[c].fillna(0) > 0).sum()) if c in s1_m.columns else 0
        # Compute simple z-stat proxy
        med_rows.append((abs(ci - 0.5) * np.sqrt(n * (len(v)-n) / len(v)**2), ci, n, s1_any, c))
med_rows.sort(reverse=True)
print("  Top 25 by |C-0.5|*sqrt(p*(1-p)):")
for sc, ci, n, s1a, c in med_rows[:25]:
    print(f"  {c:14s} n={n:4d} s1_ph={s1a} C={ci:.4f} z_proxy={sc:.4f}")

# 3. Check raw ECG table for QTcF prolongation (delta from baseline <= 0 to on-treatment > 0)!
print("\n=== 3. Raw ECG Pharmacodynamic (Baseline <=0 vs On-Tx >0) ===")
ecg = pd.read_csv(os.path.join(DATA_DIR, "train", "ECG.csv"))
ids = main_tr["USUBJID"].values
print("  ECG columns:", list(ecg.columns), "rows:", len(ecg))
ecg["qtcf_recomp"] = np.where(
    (ecg["QTINTERV"].between(200, 650)) & (ecg["RRINTERV"].between(300, 2000)),
    ecg["QTINTERV"] / ((ecg["RRINTERV"] / 1000.0) ** (1.0 / 3.0)),
    np.nan,
)
ecg["qtcf_clean"] = np.where(ecg["QTCFTIME"].between(300, 600), ecg["QTCFTIME"], ecg["qtcf_recomp"])
ecg["qtcf_hybrid"] = ecg["qtcf_recomp"].fillna(ecg["qtcf_clean"])
ecg["hr_ecg"] = np.where(ecg["RRINTERV"].between(300, 2000), 60000.0 / ecg["RRINTERV"], np.nan)
base_e = ecg[ecg["ECGDAY"] <= 0].groupby("USUBJID")[["qtcf_hybrid", "qtcf_recomp", "QTINTERV", "RRINTERV", "hr_ecg"]].mean().reindex(ids)
ontx_e = ecg[ecg["ECGDAY"] > 0].groupby("USUBJID")[["qtcf_hybrid", "qtcf_recomp", "QTINTERV", "RRINTERV", "hr_ecg"]].mean().reindex(ids)
max_ontx_e = ecg[ecg["ECGDAY"] > 0].groupby("USUBJID")[["qtcf_hybrid", "QTINTERV", "RRINTERV"]].max().reindex(ids)
all_e = ecg.groupby("USUBJID")[["qtcf_hybrid", "QTINTERV", "RRINTERV", "hr_ecg"]].agg(["mean", "max", "min", "std"]).reindex(ids)
for nm, s in [
    ("qtcf_base", base_e["qtcf_hybrid"]),
    ("qtcf_ontx", ontx_e["qtcf_hybrid"]),
    ("qtcf_delta_ontx", ontx_e["qtcf_hybrid"] - base_e["qtcf_hybrid"]),
    ("qtcf_max_delta", max_ontx_e["qtcf_hybrid"] - base_e["qtcf_hybrid"]),
    ("qtcf_recomp_base", base_e["qtcf_recomp"]),
    ("qtcf_recomp_ontx", ontx_e["qtcf_recomp"]),
    ("qtcf_recomp_delta", ontx_e["qtcf_recomp"] - base_e["qtcf_recomp"]),
    ("qt_delta_ontx", ontx_e["QTINTERV"] - base_e["QTINTERV"]),
    ("rr_delta_ontx", ontx_e["RRINTERV"] - base_e["RRINTERV"]),
    ("rr_ontx_mean", ontx_e["RRINTERV"]),
    ("rr_ontx_max", max_ontx_e["RRINTERV"]),
    ("hr_ecg_ontx", ontx_e["hr_ecg"]),
    ("hr_ecg_delta", ontx_e["hr_ecg"] - base_e["hr_ecg"]),
    ("qtcf_all_std", all_e[("qtcf_hybrid", "std")]),
    ("rr_all_std", all_e[("RRINTERV", "std")]),
]:
    v = s.values
    ok = np.isfinite(v)
    if ok.sum() >= 50:
        print(f"  {nm:22s} n={ok.sum():4d} C={concordance_index(T[ok], E[ok], v[ok]):.4f}")

# 4. Also check PriorMED + train.csv timing & clinical variables we might have missed!
print("\n=== 4. Check baseline numeric/categorical columns in train.csv ===")
used_base = set(c for c in main_tr.columns if any(c.startswith(p) for p in ("MHSOC_","MHHLG_","CTCSOC_","CTCHLG_","SAESOC_","SAEHLG_","CMATC_","USUBJID","PROGRESS","STUDYTYPE")))
other = [c for c in main_tr.columns if c not in used_base]
print(f"  Non-MedDRA/CMATC baseline cols ({len(other)}):")
print(" ", other)
