import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore
from exp4_breakthroughs import ParametricAFTRidge
from exp5_aft_and_kmodels import get_feature_sets

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, _ = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_tr)

# Add V3 features
ids_ = main_tr["USUBJID"].values
m_ = main_tr.set_index("USUBJID").loc[ids_]
sdir = os.path.join(DATA_DIR, "train")
pm = pd.read_csv(os.path.join(sdir, "PriorMED.csv"))
pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
pm_et = pm[pm["PTMEDNAM"].isin([1, 2, 3, 4])].sort_values(["USUBJID", "eff_end"])
last_et = pm_et.groupby("USUBJID").last()
for cls in [1, 2, 3, 4]:
    feat_tr[f"v3_last_et_cls{cls}"] = (last_et["PTMEDNAM"] == cls).reindex(ids_, fill_value=False).astype(float).values
feat_tr["v3_last_et_dur_log"] = np.log1p(last_et["dur"].reindex(ids_, fill_value=0.0).fillna(0.0).values / 365.25)
feat_tr["v3_last_et_prog"] = (last_et["PTMEDREAS"] == 1).reindex(ids_, fill_value=False).astype(float).values
feat_tr["v3_et_span_log"] = np.log1p((pm_et.groupby("USUBJID")["eff_end"].max() - pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min()).reindex(ids_, fill_value=0.0).fillna(0.0).clip(lower=0).values / 365.25)
ch_first = pm[pm["PTMEDNAM"] == 5].groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids_)
et_first = pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids_)
feat_tr["v3_ch_before_et"] = ((ch_first.notna()) & (et_first.notna()) & (ch_first < et_first)).astype(float).values
pr = pd.read_csv(os.path.join(sdir, "PriorRAD.csv"))
feat_tr["v3_pr_ln"] = (pr[pr["RADIOLOC"] == 1].groupby("USUBJID").size() > 0).reindex(ids_, fill_value=False).astype(float).values
feat_tr["v3_pr_breast"] = (pr[pr["RADIOLOC"] == 2].groupby("USUBJID").size() > 0).reindex(ids_, fill_value=False).astype(float).values
feat_tr["v3_pr_palliative"] = (pr[(pr["RADIOSET"] == 3) & (pr["RADIOENDDAY"] >= -365)].groupby("USUBJID").size() > 0).reindex(ids_, fill_value=False).astype(float).values
ecog = pd.read_csv(os.path.join(sdir, "ECOG.csv")).dropna(subset=["ECOG", "ECOGDAY"])
ecog["w60"] = np.exp((ecog["ECOGDAY"].values - 99.0) / 60.0)
ecog["we"] = ecog["w60"] * ecog["ECOG"]
g = ecog.groupby("USUBJID")[["we", "w60"]].sum()
feat_tr["v3_ecog_ewm60"] = (g["we"] / g["w60"]).reindex(ids_).values
feat_tr["v3_ecog_max_d30"] = ecog[ecog["ECOGDAY"] >= 30].groupby("USUBJID")["ECOG"].max().reindex(ids_).values
for c in ["CTCHLG_11", "MHSOC_5", "MHHLG_10", "SAESOC_16", "MHSOC_3", "MHSOC_21", "MHHLG_25"]:
    feat_tr[f"v3_{c}_bin"] = (m_[c].fillna(0) > 0).astype(float).values

fsets = get_feature_sets(feat_tr)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
v3_clin = [c for c in feat_tr.columns if c.startswith(("v3_last_et","v3_et_","v3_ch_","v3_pr_","v3_ecog_"))]
v3_med = [c for c in feat_tr.columns if c.endswith("_bin") and c.startswith("v3_")]

CNT_COLS = ["cm_count_log", "cm_mh_ratio", "cm_minus_mh_log", "ctc_count_log", "mh_count_log", "sae_count_log", "sae_ctc_ratio"]
AE_COLS = ["ae_action_1", "ae_action_2"]
print("Univariate C of count/AE cols:")
for c in CNT_COLS + AE_COLS:
    if c in feat_tr.columns:
        v = feat_tr[c].values
        ok = np.isfinite(v)
        print(f"  {c:20s} mean={np.nanmean(v):.3f} std={np.nanstd(v):.3f} C={concordance_index(T[ok], E[ok], v[ok]):.4f}")

fs_base = [c for c in (fsets["qol"] + v3_clin) if c in nonconst]
fs_nocnt = [c for c in fs_base if c not in CNT_COLS]
fs_nocnt_noae = [c for c in fs_nocnt if c not in AE_COLS]
fs_qolv3 = [c for c in (fs_base + v3_med) if c in nonconst]
fs_qolv3_nocnt = [c for c in fs_qolv3 if c not in CNT_COLS]

splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=5, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

def eval_set(nm, cols, alpha=0.5, shift_cnt=False):
    reps = np.zeros((5, len(T)))
    for r, ti, vi in flat:
        Ftr = feat_tr.iloc[ti][cols].astype(float)
        Fva = feat_tr.iloc[vi][cols].astype(float).copy()
        if shift_cnt:
            rng = np.random.default_rng(1000 + r)
            for c in CNT_COLS:
                if c in Fva.columns:
                    Fva[c] = Fva[c] + rng.normal(1.2, 0.4, len(Fva))
        med = Ftr.median().fillna(0.0)
        A = Ftr.fillna(med).values; B = Fva.fillna(med).values
        lo, hi = np.quantile(A, 0.01, axis=0), np.quantile(A, 0.99, axis=0)
        A = np.clip(A, lo, hi); B = np.clip(B, lo, hi)
        mu, sd = A.mean(0), A.std(0); sd[sd < 1e-8] = 1.0
        Xtr, Xva = (A - mu)/sd, (B - mu)/sd
        reps[r, vi] = ParametricAFTRidge("logistic", alpha, 99.0).fit(Xtr, T[ti], E[ti]).predict(Xva)
    avg = np.mean([to_zscore(reps[r]) for r in range(5)], axis=0)
    print(f"  {nm:28s} (p={len(cols):3d}) | all={concordance_index(T,E,avg):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],avg[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],avg[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],avg[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],avg[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],avg[proxies['fulvestrant']]):.4f}")
    return avg

print("\n=== 5x10-fold CV: Effect of Dropping Recording-Intensity Counts ===")
eval_set("fs_base (with cnt)", fs_base)
eval_set("fs_base + CNT_SHIFT", fs_base, shift_cnt=True)
eval_set("fs_nocnt (NO cnt)", fs_nocnt)
eval_set("fs_nocnt_noae (NO cnt/ae)", fs_nocnt_noae)
eval_set("fs_qolv3 (with cnt+med)", fs_qolv3)
eval_set("fs_qolv3_nocnt (med, no cnt)", fs_qolv3_nocnt)

print("\n=== Alpha sweep on fs_nocnt (5x10-fold CV) ===")
for a in [0.3, 0.5, 0.8, 1.2, 2.0]:
    eval_set(f"fs_nocnt a={a}", fs_nocnt, alpha=a)

print("\n=== Cross-Cohort Transfer Test (Train on complement -> Eval on subgroup) ===")
for grp, mask in [("fulv (n=238)", proxies["fulvestrant"]), ("yng (n=371)", proxies["young_premeno"]), ("non_complete", ~proxies["complete"])]:
    ti = np.where(~mask)[0]; vi = np.where(mask)[0]
    for nm, cols in [("fs_base", fs_base), ("fs_nocnt", fs_nocnt), ("fs_qolv3_nocnt", fs_qolv3_nocnt)]:
        Ftr = feat_tr.iloc[ti][cols].astype(float); Fva = feat_tr.iloc[vi][cols].astype(float)
        med = Ftr.median().fillna(0.0)
        A = Ftr.fillna(med).values; B = Fva.fillna(med).values
        lo, hi = np.quantile(A, 0.01, 0), np.quantile(A, 0.99, 0)
        A = np.clip(A, lo, hi); B = np.clip(B, lo, hi)
        mu, sd = A.mean(0), A.std(0); sd[sd < 1e-8] = 1.0
        p = ParametricAFTRidge("logistic", 0.5, 99.0).fit((A-mu)/sd, T[ti], E[ti]).predict((B-mu)/sd)
        # AdaBN (align continuous cols with >5 unique vals to target batch mean/std)
        cont = np.array([Ftr[c].nunique() > 5 for c in cols])
        B2 = B.copy()
        for j in np.where(cont)[0]:
            bmu, bsd = B2[:, j].mean(), B2[:, j].std()
            if bsd > 1e-6:
                B2[:, j] = (B2[:, j] - bmu) / bsd
        Xva_adabn = (B - mu)/sd
        Xva_adabn[:, cont] = B2[:, cont]
        p2 = ParametricAFTRidge("logistic", 0.5, 99.0).fit((A-mu)/sd, T[ti], E[ti]).predict(Xva_adabn)
        print(f"  {grp:14s} | {nm:15s} | raw={concordance_index(T[vi], E[vi], p):.4f} | adabn={concordance_index(T[vi], E[vi], p2):.4f}")
