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
from metrics import (
    concordance_index, make_repeated_stratified_splits, to_zscore,
    breslow_martingale_target, expected_rank_survival_target,
)
from models import preprocess_fold, CoxPHRidge, PairwiseRankNetRidge
from exp4_breakthroughs import ParametricAFTRidge
from exp5_aft_and_kmodels import get_feature_sets, make_spectral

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
    else:
        feat["v3_ecog_ewm60"] = np.nan
        feat["v3_ecog_max_d30"] = np.nan

    # On-tx ECG features (for ECG expert)
    ecg = pd.read_csv(os.path.join(sdir, "ECG.csv"))
    ecg["rr_c"] = ecg["RRINTERV"].where(ecg["RRINTERV"].between(300, 2000))
    ecg["qt_c"] = ecg["QTINTERV"].where(ecg["QTINTERV"].between(200, 650))
    ecg["qtcf_r"] = ecg["qt_c"] / ((ecg["rr_c"] / 1000.0) ** (1.0 / 3.0))
    ecg["qtcf_c"] = ecg["qtcf_r"].fillna(ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(300, 600)))
    ecg["hr_c"] = ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"].between(30, 200)).fillna(60000.0 / ecg["rr_c"])
    ontx = ecg[ecg["ECGDAY"] > 0]
    base = ecg[ecg["ECGDAY"] <= 0]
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

# STRICT trial-invariant feature set: NO recording-intensity counts (SAE/CTC/MH/CM), NO n_rows/has_*, NO _isna, NO MedDRA flags!
COUNT_DROP = ("saecount", "ctccount", "mhcount", "cmcount", "n_rows", "n_vs", "n_ecog", "n_ecg", "n_qs", "has_", "_isna", "_miss", "last_day", "span_day", "cmatc", "mhsoc", "ctcsoc", "saesoc", "mhhlg", "ctchlg", "saehlg", "ae_soc", "prop_mh")
def is_trial_safe(c):
    cl = c.lower()
    return not any(tok in cl for tok in COUNT_DROP)

fs_qolv3 = [c for c in (fsets["qol"] + v3_clin + v3_med) if c in nonconst]
fs_trial_safe = [c for c in (fsets["qol"] + v3_clin) if c in nonconst and is_trial_safe(c)]
fs_trial_noecg = [c for c in (fsets["noecg"] + v3_clin) if c in nonconst and is_trial_safe(c)]
fs_noecgv3 = [c for c in (fsets["noecg"] + v3_clin + v3_med) if c in nonconst]
print(f"fs_qolv3={len(fs_qolv3)}, fs_trial_safe={len(fs_trial_safe)}, fs_trial_noecg={len(fs_trial_noecg)}, fs_noecgv3={len(fs_noecgv3)}")
dropped = sorted(set(fs_qolv3) - set(fs_trial_safe))
print(f"Dropped for trial_safe ({len(dropped)}): {dropped}")

def rank01(x):
    return (rankdata(x) - 0.5) / len(x)

def censor_km(duration, observed, query):
    times, inv, counts = np.unique(duration, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    cens = np.bincount(inv, weights=(1 - observed))
    surv = np.r_[1.0, np.cumprod(1.0 - cens / np.maximum(at_risk, 1))]
    idx = np.searchsorted(times, query, side="left")
    return np.clip(surv[idx], 0.2, 1.0)

def trial_shift_df(Fva, Ftr, seed=0):
    rng = np.random.default_rng(seed)
    X = Fva.copy()
    for c in X.columns:
        cl = c.lower()
        if any(k in cl for k in ("saecount", "ctccount", "mhcount", "cmcount")) and not cl.endswith("_log"):
            lam = max(float(np.nanmean(Ftr[c].values)), 0.5)
            X[c] = X[c] + rng.poisson(lam, len(X))
        elif any(k in cl for k in ("saecount_log", "ctccount_log", "mhcount_log", "cmcount_log")):
            X[c] = X[c] + np.log(2.0) + rng.normal(0, 0.2, len(X))
        elif cl.startswith("has_") or cl.endswith("_has"):
            X[c] = 1.0
        elif "n_rows" in cl:
            X[c] = np.nanquantile(Ftr[c].values, 0.9)
        elif cl.startswith("v3_") and cl.endswith("_bin") and ("ctc" in cl or "sae" in cl or "mh" in cl):
            # simulate higher reporting rate in RCT
            p = max(float(np.nanmean(Ftr[c].values)), 0.05)
            X[c] = np.maximum(X[c], rng.binomial(1, min(p * 0.5, 0.5), len(X)))
    return X

splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)
flat_folds = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]
n_rep = 3

def prep_clean(Ftr, Fva, cols, add_isna=False, clip_q=0.01):
    Xtr = Ftr[cols].astype(float).copy()
    Xva = Fva[cols].astype(float).copy()
    med = Xtr.median().fillna(0.0)
    if add_isna:
        na_cols = [c for c in cols if Xtr[c].isna().mean() >= 0.02]
        for c in na_cols:
            Xtr[c + "__na"] = Xtr[c].isna().astype(float)
            Xva[c + "__na"] = Xva[c].isna().astype(float)
    Xtr = Xtr.fillna(med).fillna(0.0).values
    Xva = Xva.fillna(med).fillna(0.0).values
    lo = np.quantile(Xtr, clip_q, axis=0)
    hi = np.quantile(Xtr, 1.0 - clip_q, axis=0)
    Xtr = np.clip(Xtr, lo, hi)
    Xva = np.clip(Xva, lo, hi)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (Xtr - mu) / sd, (Xva - mu) / sd

def eval_model(nm, cols, fn, raw_df=False, add_isna=False):
    t0 = time.time()
    reps = np.zeros((n_rep, len(T)))
    reps_sh = np.zeros((n_rep, len(T)))
    for r, ti, vi in flat_folds:
        Ftr = feat_v3.iloc[ti]
        Fva = feat_v3.iloc[vi]
        Fsh = trial_shift_df(Fva, Ftr, seed=100 + r)
        if raw_df:
            p = fn(Ftr[cols], T[ti], E[ti], Fva[cols], r)
            psh = fn(Ftr[cols], T[ti], E[ti], Fsh[cols], r)
        else:
            Xtr, Xva = prep_clean(Ftr, Fva, cols, add_isna=add_isna)
            _, Xsh = prep_clean(Ftr, Fsh, cols, add_isna=add_isna)
            p = fn(Xtr, T[ti], E[ti], Xva, r)
            psh = fn(Xtr, T[ti], E[ti], Xsh, r)
        reps[r, vi] = p
        reps_sh[r, vi] = psh
    avg = np.mean([to_zscore(reps[r]) for r in range(n_rep)], axis=0)
    avg_sh = np.mean([to_zscore(reps_sh[r]) for r in range(n_rep)], axis=0)
    ca = concordance_index(T, E, avg)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
    cs = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg_sh[proxies["complete"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
    print(f"  {nm:30s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} shift={cs:.4f} (d={cs-cc:+.4f}) nsai={cn:.4f} [{time.time()-t0:.1f}s]", flush=True)
    return avg

oofs = {}
print("\n=== 1. Linear/Kernel AFT: trial_safe vs qolv3 (no _isna vs with _isna) ===", flush=True)
oofs["aft_qolv3_na"] = eval_model("aft_qolv3_na", fs_qolv3, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 0.5, 99.0).fit(X,t,e).predict(Xv), add_isna=True)
oofs["aft_qolv3_nona"] = eval_model("aft_qolv3_nona", fs_qolv3, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 0.5, 99.0).fit(X,t,e).predict(Xv), add_isna=False)
oofs["aft_tsafe_nona"] = eval_model("aft_tsafe_nona", fs_trial_safe, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 0.5, 99.0).fit(X,t,e).predict(Xv), add_isna=False)
oofs["aft_tnoecg_nona"] = eval_model("aft_tnoecg_nona", fs_trial_noecg, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 0.5, 99.0).fit(X,t,e).predict(Xv), add_isna=False)
oofs["cox_tsafe_nona"] = eval_model("cox_tsafe_nona", fs_trial_safe, lambda X,t,e,Xv,r: CoxPHRidge(alpha=1.2).fit(X,t,e).predict(Xv), add_isna=False)
oofs["rank_tsafe_nona"] = eval_model("rank_tsafe_nona", fs_trial_safe, lambda X,t,e,Xv,r: PairwiseRankNetRidge(alpha=0.6).fit(X,t,e).predict(Xv), add_isna=False)

def _kaft(X,t,e,Xv,r, k="poly2", g=1.0, a=0.015, s=99.0):
    Zt, Zv = make_spectral(X, Xv, k, g, rank=180)
    return ParametricAFTRidge("logistic", a, s).fit(Zt,t,e).predict(Zv)
oofs["kaft_p2_tsafe"] = eval_model("kaft_p2_tsafe", fs_trial_safe, lambda X,t,e,Xv,r: _kaft(X,t,e,Xv,r, "poly2", 1.0, 0.015, 99.0), add_isna=False)
oofs["kaft_p2_qolv3_nona"] = eval_model("kaft_p2_qolv3_nona", fs_qolv3, lambda X,t,e,Xv,r: _kaft(X,t,e,Xv,r, "poly2", 1.0, 0.015, 99.0), add_isna=False)
oofs["kaft_rbf_tsafe"] = eval_model("kaft_rbf_tsafe", fs_trial_safe, lambda X,t,e,Xv,r: _kaft(X,t,e,Xv,r, "rbf", 0.30, 0.0025, 0.0), add_isna=False)
oofs["kaft_lap_tnoecg"] = eval_model("kaft_lap_tnoecg", fs_trial_noecg, lambda X,t,e,Xv,r: _kaft(X,t,e,Xv,r, "laplacian", 0.45, 0.0025, 0.0), add_isna=False)

print("\n=== 2. IPCW Multi-Horizon & Discrete-Time Hazard & Tree Survival ===", flush=True)
def ipcw_cb(Ftr, t, e, Fva, r, horizons=(249, 399, 639, 999), depth=3, l2=25.0, iters=300, lr=0.03):
    preds = []
    Xtr = Ftr.values.astype(float)
    Xva = Fva.values.astype(float)
    for h in horizons:
        reached = t >= h
        prog = (e == 1) & (t < h)
        sel = reached | prog
        exp = np.minimum(t[sel], h)
        w = 1.0 / censor_km(t, e, exp)
        m = CatBoostClassifier(
            iterations=iters, depth=depth, learning_rate=lr, l2_leaf_reg=l2,
            rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=42 + r, thread_count=4, verbose=0, allow_writing_files=False,
        )
        m.fit(Xtr[sel], prog[sel].astype(int), sample_weight=w)
        preds.append(rank01(m.predict_proba(Xva)[:, 1]))
    return np.mean(preds, axis=0)

def ipcw_lr(Xtr, t, e, Xva, r, horizons=(249, 399, 639, 999), C=0.03):
    preds = []
    for h in horizons:
        reached = t >= h
        prog = (e == 1) & (t < h)
        sel = reached | prog
        exp = np.minimum(t[sel], h)
        w = 1.0 / censor_km(t, e, exp)
        m = LogisticRegression(C=C, max_iter=1000)
        m.fit(Xtr[sel], prog[sel].astype(int), sample_weight=w)
        preds.append(rank01(m.predict_proba(Xva)[:, 1]))
    return np.mean(preds, axis=0)

def ipcw_et(Ftr, t, e, Fva, r, horizons=(249, 399, 639, 999)):
    med = Ftr.median().fillna(0.0)
    Xtr = Ftr.fillna(med).values.astype(float)
    Xva = Fva.fillna(med).values.astype(float)
    preds = []
    for h in horizons:
        reached = t >= h
        prog = (e == 1) & (t < h)
        sel = reached | prog
        exp = np.minimum(t[sel], h)
        w = 1.0 / censor_km(t, e, exp)
        m = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=14, max_features=0.25, random_state=42+r, n_jobs=1)
        m.fit(Xtr[sel], prog[sel].astype(int), sample_weight=w)
        preds.append(rank01(m.predict_proba(Xva)[:, 1]))
    return np.mean(preds, axis=0)

def dt_haz_cb(Ftr, t, e, Fva, r, depth=3, l2=25.0, iters=380, lr=0.035):
    edges = np.array([99, 180, 270, 360, 480, 640, 840, 1100, 1500])
    pieces, evs = [], []
    Xtr = Ftr.values.astype(float)
    Xva = Fva.values.astype(float)
    for lo, hi in zip(edges[:-1], edges[1:]):
        prog = (e == 1) & (t > lo) & (t <= hi)
        at_risk = prog | (t > hi) | ((t == hi) & (e == 0))
        pieces.append(np.column_stack([Xtr[at_risk], np.full(at_risk.sum(), float(hi))]))
        evs.append(prog[at_risk].astype(int))
    Xexp = np.vstack(pieces)
    yexp = np.concatenate(evs)
    m = CatBoostClassifier(
        iterations=iters, depth=depth, learning_rate=lr, l2_leaf_reg=l2,
        rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
        random_seed=42 + r, thread_count=4, verbose=0, allow_writing_files=False,
    )
    m.fit(Xexp, yexp)
    grid = np.vstack([np.column_stack([Xva, np.full(len(Xva), float(hi))]) for hi in edges[1:]])
    haz = m.predict_proba(grid)[:, 1].reshape(len(edges)-1, len(Xva))
    surv = np.cumprod(1.0 - haz, axis=0)
    return -np.average(surv, axis=0, weights=np.diff(edges))

def et_mart(Ftr, t, e, Fva, r):
    med = Ftr.median().fillna(0.0)
    y = breslow_martingale_target(t, e)
    m = ExtraTreesRegressor(n_estimators=350, max_depth=7, min_samples_leaf=14, max_features=0.22, random_state=42+r, n_jobs=1)
    return m.fit(Ftr.fillna(med).values, y).predict(Fva.fillna(med).values)

def xgb_cox(Ftr, t, e, Fva, r, depth=2, l2=15.0, rounds=380, lr=0.02):
    y = np.where(e == 1, t, -t)
    dtr = xgb.DMatrix(Ftr.values, label=y)
    dva = xgb.DMatrix(Fva.values)
    bst = xgb.train({
        "objective": "survival:cox", "max_depth": depth, "min_child_weight": 12,
        "lambda": l2, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.30,
        "eta": lr, "tree_method": "hist", "nthread": 4, "seed": 42+r, "verbosity": 0,
    }, dtr, num_boost_round=rounds)
    return bst.predict(dva)

def cb_aft(Ftr, t, e, Fva, r, dist="Normal", l2=45.0, depth=3, iters=550, lr=0.02, shift=0.0):
    ts = np.maximum(t - shift, 1.0)
    y = np.column_stack([ts, np.where(e == 1, ts, -1.0)])
    m = CatBoostRegressor(
        loss_function=f"SurvivalAft:dist={dist};scale=1.0",
        iterations=iters, depth=depth, learning_rate=lr, l2_leaf_reg=l2,
        rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
        random_seed=42+r, thread_count=4, verbose=0, allow_writing_files=False,
    )
    m.fit(Ftr.values, y)
    return -m.predict(Fva.values)

oofs["ipcw_lr_tsafe"] = eval_model("ipcw_lr_tsafe", fs_trial_safe, ipcw_lr, raw_df=False)
oofs["ipcw_cb_tsafe"] = eval_model("ipcw_cb_tsafe", fs_trial_noecg, ipcw_cb, raw_df=True)
oofs["ipcw_cb_noecgv3"] = eval_model("ipcw_cb_noecgv3", fs_noecgv3, ipcw_cb, raw_df=True)
oofs["ipcw_et_tsafe"] = eval_model("ipcw_et_tsafe", fs_trial_noecg, ipcw_et, raw_df=True)
oofs["dthaz_cb_tsafe"] = eval_model("dthaz_cb_tsafe", fs_trial_noecg, dt_haz_cb, raw_df=True)
oofs["et_mart_tsafe"] = eval_model("et_mart_tsafe", fs_trial_noecg, et_mart, raw_df=True)
oofs["xgb_cox_tsafe"] = eval_model("xgb_cox_tsafe", fs_trial_noecg, xgb_cox, raw_df=True)
oofs["xgb_cox_d1_tsafe"] = eval_model("xgb_cox_d1_tsafe", fs_trial_noecg, lambda F,t,e,Fv,r: xgb_cox(F,t,e,Fv,r, depth=1, l2=20, rounds=500), raw_df=True)
oofs["cb_aft_tsafe"] = eval_model("cb_aft_tsafe", fs_trial_noecg, cb_aft, raw_df=True)
oofs["cb_aft_noecgv3"] = eval_model("cb_aft_noecgv3", fs_noecgv3, cb_aft, raw_df=True)

# ECG shared expert
ecg_shared = [c for c in feat_v3.columns if (c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day"))) or c.startswith("v3_ecg_")]
ecg_shared = [c for c in ecg_shared if c in nonconst]
oofs["exp_ecg_a15"] = eval_model("exp_ecg_a15", ecg_shared, lambda X,t,e,Xv,r: ParametricAFTRidge("logistic", 15.0, 99.0).fit(X,t,e).predict(Xv), add_isna=False)

np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp9_oofs_3x10.npz"), **oofs)

print("\n=== 3. Correlation with kaft_p2_tsafe & Blended Candidates ===")
ref = oofs["kaft_p2_tsafe"]
for k, v in oofs.items():
    print(f"  {k:22s} r={np.corrcoef(ref, v)[0,1]:.3f}")

def rblend(wdict):
    return sum(w * rank01(oofs[k]) for k, w in wdict.items())

for nm, wd in [
    ("PURE_TSAFE_LIN", {"kaft_p2_tsafe": 0.4, "aft_tsafe_nona": 0.3, "kaft_rbf_tsafe": 0.15, "ipcw_lr_tsafe": 0.15}),
    ("TREE_ONLY_TSAFE", {"cb_aft_tsafe": 0.30, "ipcw_cb_tsafe": 0.20, "dthaz_cb_tsafe": 0.15, "xgb_cox_tsafe": 0.15, "et_mart_tsafe": 0.10, "ipcw_et_tsafe": 0.10}),
    ("TRIAL_HEAD_50_50", {
        "kaft_p2_tsafe": 0.16, "aft_tsafe_nona": 0.12, "kaft_rbf_tsafe": 0.08, "kaft_lap_tnoecg": 0.05, "ipcw_lr_tsafe": 0.05,
        "cb_aft_tsafe": 0.14, "ipcw_cb_tsafe": 0.09, "dthaz_cb_tsafe": 0.07, "xgb_cox_tsafe": 0.07, "xgb_cox_d1_tsafe": 0.04, "et_mart_tsafe": 0.04, "ipcw_et_tsafe": 0.03,
        "exp_ecg_a15": 0.06,
    }),
    ("TRIAL_HEAD_65_35", {
        "kaft_p2_tsafe": 0.22, "aft_tsafe_nona": 0.15, "kaft_rbf_tsafe": 0.10, "kaft_lap_tnoecg": 0.06, "ipcw_lr_tsafe": 0.06,
        "cb_aft_tsafe": 0.10, "ipcw_cb_tsafe": 0.06, "dthaz_cb_tsafe": 0.05, "xgb_cox_tsafe": 0.05, "xgb_cox_d1_tsafe": 0.03, "et_mart_tsafe": 0.03, "ipcw_et_tsafe": 0.03,
        "exp_ecg_a15": 0.06,
    }),
    ("REG_HEAD_70_30", {
        "kaft_p2_qolv3_nona": 0.24, "aft_qolv3_nona": 0.16, "aft_qolv3_na": 0.08, "kaft_rbf_tsafe": 0.08, "kaft_lap_tnoecg": 0.06, "ipcw_lr_tsafe": 0.04,
        "cb_aft_noecgv3": 0.10, "ipcw_cb_noecgv3": 0.06, "dthaz_cb_tsafe": 0.04, "xgb_cox_tsafe": 0.04, "et_mart_tsafe": 0.02, "ipcw_et_tsafe": 0.02,
        "exp_ecg_a15": 0.06,
    }),
]:
    v = rblend(wd)
    ca = concordance_index(T, E, v)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
    print(f"  {nm:20s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f}")
