import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier, CatBoostRegressor
import xgboost as xgb

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore, breslow_martingale_target
from exp4_breakthroughs import ParametricAFTRidge
from exp5_aft_and_kmodels import StudentTAFTRidge, get_feature_sets, make_spectral
from models import CoxPHRidge

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, _ = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_tr)

def add_v3(feat, main_df, split="train"):
    feat = feat.copy()
    ids_ = main_df["USUBJID"].values
    m_ = main_df.set_index("USUBJID").loc[ids_]
    sdir = os.path.join(DATA_DIR, split)
    pm = pd.read_csv(os.path.join(sdir, "PriorMED.csv"))
    pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
    pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
    pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
    pm_et = pm[pm["PTMEDNAM"].isin([1, 2, 3, 4])].sort_values(["USUBJID", "eff_end"])
    last_et = pm_et.groupby("USUBJID").last()
    for cls in [1, 2, 3, 4]:
        feat[f"v3_last_et_cls{cls}"] = (last_et["PTMEDNAM"] == cls).reindex(ids_, fill_value=False).astype(float).values
    feat["v3_last_et_dur_log"] = np.log1p(last_et["dur"].reindex(ids_, fill_value=0.0).fillna(0.0).values / 365.25)
    feat["v3_last_et_prog"] = (last_et["PTMEDREAS"] == 1).reindex(ids_, fill_value=False).astype(float).values
    feat["v3_et_span_log"] = np.log1p(
        (pm_et.groupby("USUBJID")["eff_end"].max() - pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min())
        .reindex(ids_, fill_value=0.0).fillna(0.0).clip(lower=0).values / 365.25
    )
    ch_first = pm[pm["PTMEDNAM"] == 5].groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids_)
    et_first = pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids_)
    feat["v3_ch_before_et"] = ((ch_first.notna()) & (et_first.notna()) & (ch_first < et_first)).astype(float).values
    pr = pd.read_csv(os.path.join(sdir, "PriorRAD.csv"))
    feat["v3_pr_ln"] = (pr[pr["RADIOLOC"] == 1].groupby("USUBJID").size() > 0).reindex(ids_, fill_value=False).astype(float).values
    feat["v3_pr_breast"] = (pr[pr["RADIOLOC"] == 2].groupby("USUBJID").size() > 0).reindex(ids_, fill_value=False).astype(float).values
    feat["v3_pr_palliative"] = (pr[(pr["RADIOSET"] == 3) & (pr["RADIOENDDAY"] >= -365)].groupby("USUBJID").size() > 0).reindex(ids_, fill_value=False).astype(float).values
    ecog = pd.read_csv(os.path.join(sdir, "ECOG.csv")).dropna(subset=["ECOG", "ECOGDAY"])
    if len(ecog) > 0:
        ecog["w60"] = np.exp((ecog["ECOGDAY"].values - 99.0) / 60.0)
        ecog["we"] = ecog["w60"] * ecog["ECOG"]
        g = ecog.groupby("USUBJID")[["we", "w60"]].sum()
        feat["v3_ecog_ewm60"] = (g["we"] / g["w60"]).reindex(ids_).values
        feat["v3_ecog_max_d30"] = ecog[ecog["ECOGDAY"] >= 30].groupby("USUBJID")["ECOG"].max().reindex(ids_).values
    ecg = pd.read_csv(os.path.join(sdir, "ECG.csv"))
    ecg["rr_c"] = ecg["RRINTERV"].where(ecg["RRINTERV"].between(300, 2000))
    ecg["qt_c"] = ecg["QTINTERV"].where(ecg["QTINTERV"].between(200, 650))
    ecg["qtcf_r"] = ecg["qt_c"] / ((ecg["rr_c"] / 1000.0) ** (1.0 / 3.0))
    ecg["qtcf_c"] = ecg["qtcf_r"].fillna(ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(300, 600)))
    ecg["hr_c"] = ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"].between(30, 200)).fillna(60000.0 / ecg["rr_c"])
    ontx = ecg[ecg["ECGDAY"] > 0]; base = ecg[ecg["ECGDAY"] <= 0]
    feat["v3_ecg_rr_ontx_mean"] = ontx.groupby("USUBJID")["rr_c"].mean().reindex(ids_).values
    feat["v3_ecg_rr_ontx_max"] = ontx.groupby("USUBJID")["rr_c"].max().reindex(ids_).values
    feat["v3_ecg_hr_ontx_mean"] = ontx.groupby("USUBJID")["hr_c"].mean().reindex(ids_).values
    feat["v3_ecg_qtcf_ontx_mean"] = ontx.groupby("USUBJID")["qtcf_c"].mean().reindex(ids_).values
    feat["v3_ecg_qt_delta_ontx"] = (ontx.groupby("USUBJID")["qt_c"].mean() - base.groupby("USUBJID")["qt_c"].mean()).reindex(ids_).values
    for c in ["CTCHLG_11", "MHSOC_5", "MHHLG_10", "SAESOC_16", "MHSOC_3", "MHSOC_21", "MHHLG_25"]:
        feat[f"v3_{c}_bin"] = (m_[c].fillna(0) > 0).astype(float).values if c in m_.columns else 0.0
    return feat

feat_v3 = add_v3(feat_tr, main_tr, "train")
nonconst = set(c for c in feat_v3.columns if feat_v3[c].nunique(dropna=True) > 1)
fsets = get_feature_sets(feat_tr)
v3_clin = [c for c in feat_v3.columns if c.startswith(("v3_last_et","v3_et_","v3_ch_","v3_pr_","v3_ecog_"))]
v3_med = [c for c in feat_v3.columns if c.endswith("_bin") and c.startswith("v3_")]

fs_tsafe = [c for c in (fsets["qol"] + v3_clin) if c in nonconst]
fs_tnoecg = [c for c in (fsets["noecg"] + v3_clin) if c in nonconst]
fs_qolv3 = [c for c in (fsets["qol"] + v3_clin + v3_med) if c in nonconst]
ecg_shared = [c for c in feat_v3.columns if ((c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day"))) or c.startswith("v3_ecg_")) and c in nonconst]

# Print ALL columns of fsets["qol"] grouped cleanly to verify zero count/schedule leakage
print("All fsets['noecg'] (first 40):", sorted(fsets["noecg"])[:40])
print("All fsets['noecg'] (40-80):", sorted(fsets["noecg"])[40:80])
print("All fsets['noecg'] (80+):", sorted(fsets["noecg"])[80:])

def rank01(x): return (rankdata(x) - 0.5) / len(x)
def censor_km(duration, observed, query):
    times, inv, counts = np.unique(duration, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    cens = np.bincount(inv, weights=(1 - observed))
    surv = np.r_[1.0, np.cumprod(1.0 - cens / np.maximum(at_risk, 1))]
    return np.clip(surv[np.searchsorted(times, query, side="left")], 0.2, 1.0)
def prep_nona(Ftr, Fva, cols, clip_q=0.01):
    Xtr = Ftr[cols].astype(float); Xva = Fva[cols].astype(float)
    med = Xtr.median().fillna(0.0)
    A = Xtr.fillna(med).fillna(0.0).values; B = Xva.fillna(med).fillna(0.0).values
    lo = np.quantile(A, clip_q, axis=0); hi = np.quantile(A, 1.0 - clip_q, axis=0)
    A = np.clip(A, lo, hi); B = np.clip(B, lo, hi)
    mu = A.mean(axis=0); sd = A.std(axis=0); sd[sd < 1e-8] = 1.0
    return (A - mu) / sd, (B - mu) / sd

splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
flat_folds = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

def eval_one(nm, cols, fn, raw=False):
    t0 = time.time()
    reps = np.zeros((4, len(T)))
    for r, ti, vi in flat_folds:
        Ftr, Fva = feat_v3.iloc[ti], feat_v3.iloc[vi]
        if raw:
            p = fn(Ftr[cols], T[ti], E[ti], Fva[cols], r)
        else:
            Xtr, Xva = prep_nona(Ftr, Fva, cols)
            p = fn(Xtr, T[ti], E[ti], Xva, r)
        reps[r, vi] = p
    avg = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
    print(f"  {nm:20s} | all={concordance_index(T,E,avg):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],avg[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],avg[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],avg[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],avg[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],avg[proxies['fulvestrant']]):.4f} [{time.time()-t0:.1f}s]", flush=True)
    return avg

oofs = {}
# Anchor linear/kernel + ECG (total ~30s)
oofs["aft_tsafe"] = eval_one("aft_tsafe", fs_tsafe, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 0.5, 99.0).fit(X,t,e).predict(Xv))
oofs["aft_qolv3"] = eval_one("aft_qolv3", fs_qolv3, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 0.5, 99.0).fit(X,t,e).predict(Xv))
def _kaft(X,t,e,Xv,r, k, g, a, s):
    Zt, Zv = make_spectral(X, Xv, k, g, rank=180)
    return ParametricAFTRidge("logistic", a, s).fit(Zt,t,e).predict(Zv)
oofs["kaft_p2_tsafe"] = eval_one("kaft_p2_tsafe", fs_tsafe, lambda X,t,e,Xv,r: _kaft(X,t,e,Xv,r,"poly2",1.0,0.015,99.0))
oofs["kaft_p2_qolv3"] = eval_one("kaft_p2_qolv3", fs_qolv3, lambda X,t,e,Xv,r: _kaft(X,t,e,Xv,r,"poly2",1.0,0.015,99.0))
oofs["exp_ecg_a30"] = eval_one("exp_ecg_a30", ecg_shared, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 30.0, 99.0).fit(X,t,e).predict(Xv))

# Trees & Horizons (total ~140s)
def ipcw_cb(Ftr, t, e, Fva, r, horizons=(249, 399, 639)):
    ps = []
    Xt, Xv = Ftr.values.astype(float), Fva.values.astype(float)
    for h in horizons:
        sel = (t >= h) | ((e == 1) & (t < h))
        y = ((e == 1) & (t < h))[sel].astype(int)
        w = 1.0 / censor_km(t, e, np.minimum(t[sel], h))
        m = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.032, l2_leaf_reg=25, rsm=0.35,
                               subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+r,
                               thread_count=4, verbose=0, allow_writing_files=False)
        m.fit(Xt[sel], y, sample_weight=w)
        ps.append(rank01(m.predict_proba(Xv)[:, 1]))
    return np.mean(ps, axis=0)

def ipcw_et(Ftr, t, e, Fva, r, horizons=(249, 399, 639)):
    med = Ftr.median().fillna(0.0)
    Xt, Xv = Ftr.fillna(med).values, Fva.fillna(med).values
    ps = []
    for h in horizons:
        sel = (t >= h) | ((e == 1) & (t < h))
        y = ((e == 1) & (t < h))[sel].astype(int)
        w = 1.0 / censor_km(t, e, np.minimum(t[sel], h))
        m = ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=14, max_features=0.25, random_state=42+r, n_jobs=1)
        ps.append(rank01(m.fit(Xt[sel], y, sample_weight=w).predict_proba(Xv)[:, 1]))
    return np.mean(ps, axis=0)

def dthaz_cb(Ftr, t, e, Fva, r):
    edges = np.array([99, 200, 320, 480, 680, 960, 1400])
    Xt, Xv = Ftr.values.astype(float), Fva.values.astype(float)
    ps, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        prog = (e == 1) & (t > lo) & (t <= hi)
        ar = prog | (t > hi) | ((t == hi) & (e == 0))
        ps.append(np.column_stack([Xt[ar], np.full(ar.sum(), float(hi))]))
        ys.append(prog[ar].astype(int))
    m = CatBoostClassifier(iterations=260, depth=3, learning_rate=0.04, l2_leaf_reg=25, rsm=0.35,
                           subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+r,
                           thread_count=4, verbose=0, allow_writing_files=False)
    m.fit(np.vstack(ps), np.concatenate(ys))
    grid = np.vstack([np.column_stack([Xv, np.full(len(Xv), float(hi))]) for hi in edges[1:]])
    haz = m.predict_proba(grid)[:, 1].reshape(len(edges)-1, len(Xv))
    return -np.average(np.cumprod(1.0 - haz, axis=0), axis=0, weights=np.diff(edges))

def cb_aft(Ftr, t, e, Fva, r):
    y = np.column_stack([t, np.where(e == 1, t, -1.0)])
    m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=420,
                          depth=3, learning_rate=0.022, l2_leaf_reg=45, rsm=0.35,
                          subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+r,
                          thread_count=4, verbose=0, allow_writing_files=False)
    m.fit(Ftr.values, y)
    return -m.predict(Fva.values)

def xgb_cox(Ftr, t, e, Fva, r, depth=2, l2=15.0, rounds=300):
    y = np.where(e == 1, t, -t)
    bst = xgb.train({"objective": "survival:cox", "max_depth": depth, "min_child_weight": 12,
                     "lambda": l2, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.30,
                     "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": 42+r, "verbosity": 0},
                    xgb.DMatrix(Ftr.values, label=y), num_boost_round=rounds)
    return bst.predict(xgb.DMatrix(Fva.values))

def et_mart(Ftr, t, e, Fva, r):
    med = Ftr.median().fillna(0.0)
    y = breslow_martingale_target(t, e)
    return ExtraTreesRegressor(n_estimators=240, max_depth=7, min_samples_leaf=14, max_features=0.22, random_state=42+r, n_jobs=1).fit(Ftr.fillna(med).values, y).predict(Fva.fillna(med).values)

oofs["cb_aft_norm"] = eval_one("cb_aft_norm", fs_tnoecg, cb_aft, raw=True)
oofs["ipcw_cb"] = eval_one("ipcw_cb", fs_tnoecg, ipcw_cb, raw=True)
oofs["dthaz_cb"] = eval_one("dthaz_cb", fs_tnoecg, dthaz_cb, raw=True)
oofs["xgb_cox_d2"] = eval_one("xgb_cox_d2", fs_tnoecg, lambda F,t,e,Fv,r: xgb_cox(F,t,e,Fv,r,2,15,300), raw=True)
oofs["xgb_cox_d1"] = eval_one("xgb_cox_d1", fs_tnoecg, lambda F,t,e,Fv,r: xgb_cox(F,t,e,Fv,r,1,20,400), raw=True)
oofs["et_mart"] = eval_one("et_mart", fs_tnoecg, et_mart, raw=True)
oofs["ipcw_et"] = eval_one("ipcw_et", fs_tnoecg, ipcw_et, raw=True)

np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp10b_oofs_4x5.npz"), **oofs)
print("\n=== Correlation with kaft_p2_tsafe ===")
for k, v in oofs.items():
    print(f"  {k:16s} r={np.corrcoef(oofs['kaft_p2_tsafe'], v)[0,1]:.3f}")
print("\n=== Blend Sweep ===")
def rb(wd): return sum(w * rank01(oofs[k]) for k, w in wd.items())
for nm, wd in [
    ("LIN_ONLY", {"aft_tsafe": 0.5, "kaft_p2_tsafe": 0.5}),
    ("LIN_QOLV3", {"aft_qolv3": 0.5, "kaft_p2_qolv3": 0.5}),
    ("LIN+10ECG", {"aft_qolv3": 0.45, "kaft_p2_qolv3": 0.45, "exp_ecg_a30": 0.10}),
    ("TREE_ONLY", {"cb_aft_norm": 0.30, "ipcw_cb": 0.20, "dthaz_cb": 0.15, "xgb_cox_d2": 0.15, "et_mart": 0.10, "ipcw_et": 0.10}),
    ("80L_12T_08E", {"aft_qolv3": 0.40, "kaft_p2_qolv3": 0.40, "cb_aft_norm": 0.04, "ipcw_cb": 0.03, "dthaz_cb": 0.02, "xgb_cox_d2": 0.02, "et_mart": 0.01, "exp_ecg_a30": 0.08}),
    ("70L_22T_08E", {"aft_qolv3": 0.35, "kaft_p2_qolv3": 0.35, "cb_aft_norm": 0.07, "ipcw_cb": 0.05, "dthaz_cb": 0.04, "xgb_cox_d2": 0.03, "et_mart": 0.02, "ipcw_et": 0.01, "exp_ecg_a30": 0.08}),
    ("55L_37T_08E_TS", {"aft_tsafe": 0.28, "kaft_p2_tsafe": 0.27, "cb_aft_norm": 0.11, "ipcw_cb": 0.08, "dthaz_cb": 0.06, "xgb_cox_d2": 0.05, "xgb_cox_d1": 0.02, "et_mart": 0.03, "ipcw_et": 0.02, "exp_ecg_a30": 0.08}),
    ("45L_47T_08E_TS", {"aft_tsafe": 0.23, "kaft_p2_tsafe": 0.22, "cb_aft_norm": 0.13, "ipcw_cb": 0.10, "dthaz_cb": 0.08, "xgb_cox_d2": 0.06, "xgb_cox_d1": 0.03, "et_mart": 0.04, "ipcw_et": 0.03, "exp_ecg_a30": 0.08}),
]:
    v = rb(wd)
    print(f"  {nm:16s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f}")
