import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.kernel_ridge import KernelRidge

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import (
    concordance_index, make_repeated_stratified_splits, to_zscore,
    expected_rank_survival_target as make_borda_target,
    kaplan_meier_risk_target as make_km_target,
    breslow_martingale_target as make_martingale_target,
)
from models import preprocess_fold, CoxPHRidge, PairwiseRankNetRidge
from exp4_breakthroughs import ParametricAFTRidge
from exp5_aft_and_kmodels import StudentTAFTRidge, AFTElasticNet, get_feature_sets, make_spectral

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_tr)
ids = main_tr["USUBJID"].values
m = main_tr.set_index("USUBJID").loc[ids]
sub_dir = os.path.join(DATA_DIR, "train")

def add_v3_features(feat, main_df, split="train"):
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
        ecog_late = ecog[ecog["ECOGDAY"] >= 30]
        feat["v3_ecog_max_d30"] = ecog_late.groupby("USUBJID")["ECOG"].max().reindex(ids_).values
    else:
        feat["v3_ecog_ewm60"] = np.nan
        feat["v3_ecog_max_d30"] = np.nan

    # On-treatment ECG HR / RR / QTcF (robust to outliers & STUDYTYPE=1 missing QRS/PR)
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
    feat["v3_ecg_hr_ontx_min"] = ontx.groupby("USUBJID")["hr_c"].min().reindex(ids_).values
    feat["v3_ecg_qtcf_ontx_mean"] = ontx.groupby("USUBJID")["qtcf_c"].mean().reindex(ids_).values
    feat["v3_ecg_qt_delta_ontx"] = (
        ontx.groupby("USUBJID")["qt_c"].mean() - base.groupby("USUBJID")["qt_c"].mean()
    ).reindex(ids_).values
    # Pooled resting HR (average of VS on-tx HR & ECG on-tx HR when both exist)
    vs = pd.read_csv(os.path.join(sdir, "VS.csv"))
    vs_hr_col = "HEARTRAT" if "HEARTRAT" in vs.columns else ("PULSE" if "PULSE" in vs.columns else None)
    if vs_hr_col:
        vs["hr_v"] = vs[vs_hr_col].where(vs[vs_hr_col].between(30, 200))
        vs_hr_ontx = vs[vs["VSDAY"] > 0].groupby("USUBJID")["hr_v"].mean().reindex(ids_).values
        feat["v3_pooled_hr_ontx"] = np.nanmean(np.vstack([feat["v3_ecg_hr_ontx_mean"].values, vs_hr_ontx]), axis=0)
    else:
        feat["v3_pooled_hr_ontx"] = feat["v3_ecg_hr_ontx_mean"].values

    # On-treatment VS pulse pressure & SBP & weight rate
    for c in ["CTCHLG_11", "MHSOC_5", "MHHLG_10", "SAESOC_16", "MHSOC_3", "MHSOC_21", "MHHLG_25"]:
        feat[f"v3_{c}_bin"] = (m_[c].fillna(0) > 0).astype(float).values if c in m_.columns else 0.0

    # Key clinical interactions (domain-grounded)
    if "METALOC4" in m_.columns:
        liv = (m_["METALOC4"].fillna(0) > 0).astype(float).values
        age_mid = m_["AGEGROUP"].isin([2, 3]).astype(float).values if "AGEGROUP" in m_.columns else 0.0
        feat["v3_liv_x_age23"] = liv * age_mid
        if "RECSTATUS2" in m_.columns:
            pr_neg = (m_["RECSTATUS2"] == 0).astype(float).values
            feat["v3_liv_x_prneg"] = liv * pr_neg
    if "ecog_last" in feat.columns and "qol_comp_risk" in feat.columns:
        feat["v3_ecog_x_qol"] = feat["ecog_last"].fillna(0) * feat["qol_comp_risk"].fillna(0)

    return feat

feat_v3 = add_v3_features(feat_tr, main_tr, "train")
nonconst = set(c for c in feat_v3.columns if feat_v3[c].nunique(dropna=True) > 1)
fsets = get_feature_sets(feat_tr)

v3_clin = [c for c in feat_v3.columns if c.startswith(("v3_last_et","v3_et_","v3_ch_","v3_pr_","v3_ecog_"))]
v3_ecg_new = [c for c in feat_v3.columns if c.startswith(("v3_ecg_","v3_pooled_hr"))]
v3_med = [c for c in feat_v3.columns if c.endswith("_bin") and c.startswith("v3_")]
v3_inter = ["v3_liv_x_age23", "v3_liv_x_prneg", "v3_ecog_x_qol"]
v3_inter = [c for c in v3_inter if c in nonconst]

fs_qol_v3 = [c for c in (fsets["qol"] + v3_clin + v3_med) if c in nonconst]
fs_qol_v3_ecg = [c for c in (fs_qol_v3 + v3_ecg_new) if c in nonconst]
fs_noecg_v3 = [c for c in (fsets["noecg"] + v3_clin + v3_med) if c in nonconst]
fs_full_v3 = [c for c in (fs_noecg_v3 + v3_ecg_new + v3_inter) if c in nonconst]
print(f"Feature counts: qol={len(fsets['qol'])}, qol_v3={len(fs_qol_v3)}, qol_v3_ecg={len(fs_qol_v3_ecg)}, noecg_v3={len(fs_noecg_v3)}, full_v3={len(fs_full_v3)}")

splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=5, seed=42)
flat_folds = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

# Pre-load sub1 ensemble
sub1_d = np.load(os.path.join(os.path.dirname(__file__), "..", "models", "sub1_oofs_5x10.npz"))
w_s1 = {
    "aft_logi_qol_s99": 0.12, "aft_logi_noecg_s99": 0.08, "aft_logi_core_s99": 0.06,
    "aft_logi_qol_rg_s99": 0.06, "aft_t3_noecg_s99": 0.06, "aft_norm_qol_s99": 0.05,
    "aft_weib_core_s99": 0.05, "cox_qol": 0.04, "rank_qol": 0.06,
    "kaft_p2_qol_s99": 0.10, "kaft_p2_noecg_s0": 0.06, "kaft_p2_noecg_rg_s99": 0.07,
    "kcox_p2_qol": 0.04, "kaft_rbf_qol_s0": 0.05, "kaft_lap_noecg_s0": 0.03,
    "krr_rbf_noecg_borda": 0.03, "cb_aft_noecg_l120": 0.04,
}
sub1 = to_zscore(sum(w * to_zscore(sub1_d[k]) for k, w in w_s1.items()))

def score_vec(nm, v, ref=sub1):
    v = to_zscore(v)
    ca = concordance_index(T, E, v)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
    r = np.corrcoef(ref, v)[0, 1]
    print(f"  {nm:30s} | r={r:.3f} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f}", flush=True)
    return v

def run_cv(df, cols, scale, fit_pred_fn, use_kernel=None, clip_q=0.01):
    reps = np.zeros((5, len(T)))
    for r, ti, vi in flat_folds:
        Xtr, Xva, _ = preprocess_fold(df.iloc[ti], df.iloc[vi], cols=cols, scale=scale, clip_q=clip_q)
        if use_kernel is not None:
            ktype, gmult, rank = use_kernel
            Xtr, Xva = make_spectral(Xtr, Xva, ktype, gmult, rank=rank)
        reps[r, vi] = fit_pred_fn(Xtr, T[ti], E[ti], Xva, ti, vi)
    return np.mean([to_zscore(reps[r]) for r in range(5)], axis=0)

oofs = {}
score_vec("SUB1_BASE", sub1)

print("\n=== A. V3 Linear & Kernel AFT (5x10-fold CV) ===", flush=True)
t0 = time.time()
for nm, cols, sc, fn, kern in [
    ("aft_logi_qolv3_a0.6", fs_qol_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.6, 99.0).fit(X,t,e).predict(Xv), None),
    ("aft_logi_qolv3ecg_a0.6", fs_qol_v3_ecg, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.6, 99.0).fit(X,t,e).predict(Xv), None),
    ("aft_logi_fullv3_a0.6", fs_full_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.6, 99.0).fit(X,t,e).predict(Xv), None),
    ("aft_logi_fullv3_rg", fs_full_v3, "rankgauss", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.6, 99.0).fit(X,t,e).predict(Xv), None),
    ("aft_t3_fullv3", fs_full_v3, "std", lambda X,t,e,Xv,*_: StudentTAFTRidge(df=3.0, alpha=0.6, shift=99.0).fit(X,t,e).predict(Xv), None),
    ("aft_norm_fullv3", fs_full_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("normal", 0.6, 99.0).fit(X,t,e).predict(Xv), None),
    ("rank_fullv3", fs_full_v3, "std", lambda X,t,e,Xv,*_: PairwiseRankNetRidge(alpha=0.6).fit(X,t,e).predict(Xv), None),
    ("cox_fullv3", fs_full_v3, "std", lambda X,t,e,Xv,*_: CoxPHRidge(alpha=1.2).fit(X,t,e).predict(Xv), None),
    ("kaft_p2_qolv3", fs_qol_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.015, 99.0).fit(X,t,e).predict(Xv), ("poly2", 1.0, 200)),
    ("kaft_p2_fullv3", fs_full_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.015, 99.0).fit(X,t,e).predict(Xv), ("poly2", 1.0, 200)),
    ("kaft_p2_fullv3_s0", fs_full_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.025, 0.0).fit(X,t,e).predict(Xv), ("poly2", 1.0, 200)),
    ("kaft_p2_fullv3_rg", fs_full_v3, "rankgauss", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.015, 99.0).fit(X,t,e).predict(Xv), ("poly2", 1.0, 200)),
    ("kaft_rbf_fullv3_s0", fs_full_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.0025, 0.0).fit(X,t,e).predict(Xv), ("rbf", 0.30, 180)),
    ("kaft_lap_fullv3_s0", fs_full_v3, "std", lambda X,t,e,Xv,*_: ParametricAFTRidge("logistic", 0.0025, 0.0).fit(X,t,e).predict(Xv), ("laplacian", 0.45, 180)),
    ("kcox_p2_fullv3", fs_full_v3, "std", lambda X,t,e,Xv,*_: CoxPHRidge(alpha=0.025).fit(X,t,e).predict(Xv), ("poly2", 1.0, 200)),
]:
    v = run_cv(feat_v3, cols, sc, fn, use_kernel=kern)
    oofs[nm] = score_vec(nm, v)
print(f"  [Section A took {time.time()-t0:.1f}s]", flush=True)

print("\n=== B. Modality Expert: ECG Shared (alpha sweep + v3_ecg) ===", flush=True)
ecg_shared = [c for c in feat_v3.columns if (c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day"))) or c.startswith(("v3_ecg_","v3_pooled_hr"))]
ecg_shared = [c for c in ecg_shared if c in nonconst]
for a in [5.0, 15.0, 30.0]:
    nm = f"exp_ecg_a{int(a)}"
    v = run_cv(feat_v3, ecg_shared, "std", lambda X,t,e,Xv,*_, a=a: ParametricAFTRidge("logistic", a, 99.0).fit(X,t,e).predict(Xv))
    oofs[nm] = score_vec(nm, v)
# Also check per-repeat consistency of exp_ecg_a15 + SUB1!
reps_ecg = np.zeros((5, len(T)))
for r, ti, vi in flat_folds:
    Xtr, Xva, _ = preprocess_fold(feat_v3.iloc[ti], feat_v3.iloc[vi], cols=ecg_shared, scale="std", clip_q=0.01)
    reps_ecg[r, vi] = ParametricAFTRidge("logistic", 15.0, 99.0).fit(Xtr, T[ti], E[ti]).predict(Xva)
print("  exp_ecg_a15 per-repeat C:", [round(concordance_index(T, E, reps_ecg[r]), 4) for r in range(5)])
print("  SUB1 + 0.10*exp_ecg_a15 per-repeat delta:", [round(concordance_index(T, E, 0.9*sub1 + 0.1*to_zscore(reps_ecg[r])) - concordance_index(T, E, sub1), 4) for r in range(5)])

print("\n=== C. In-Fold Feature-Selected & ElasticNet Sparse Models ===", flush=True)
def enet_borda(X, t, e, Xv, *_):
    y = make_borda_target(t, e)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return ElasticNet(alpha=0.04, l1_ratio=0.35, max_iter=3000).fit(X, y).predict(Xv)

def enet_km(X, t, e, Xv, *_):
    y = make_km_target(t, e)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return ElasticNet(alpha=0.04, l1_ratio=0.35, max_iter=3000).fit(X, y).predict(Xv)

def topk_aft(X, t, e, Xv, *_, k=65, alpha=0.3):
    # In-fold Ridge AFT magnitude screening -> refit
    m0 = ParametricAFTRidge("logistic", 0.8, 99.0).fit(X, t, e)
    idx = np.argsort(np.abs(m0.coef_))[-k:]
    return ParametricAFTRidge("logistic", alpha, 99.0).fit(X[:, idx], t, e).predict(Xv[:, idx])

def topk_kaft(X, t, e, Xv, *_, k=70, alpha=0.012):
    m0 = ParametricAFTRidge("logistic", 0.8, 99.0).fit(X, t, e)
    idx = np.argsort(np.abs(m0.coef_))[-k:]
    Ktr, Kva = make_spectral(X[:, idx], Xv[:, idx], "poly2", 1.0, rank=180)
    return ParametricAFTRidge("logistic", alpha, 99.0).fit(Ktr, t, e).predict(Kva)

for nm, fn in [
    ("enet_borda_fullv3", enet_borda),
    ("enet_km_fullv3", enet_km),
    ("topk65_aft_fullv3", lambda X,t,e,Xv,*_: topk_aft(X,t,e,Xv, k=65, alpha=0.4)),
    ("topk45_aft_fullv3", lambda X,t,e,Xv,*_: topk_aft(X,t,e,Xv, k=45, alpha=0.3)),
    ("topk70_kaft_fullv3", lambda X,t,e,Xv,*_: topk_kaft(X,t,e,Xv, k=70, alpha=0.015)),
]:
    oofs[nm] = score_vec(nm, run_cv(feat_v3, fs_full_v3, "std", fn))

print("\n=== D. Low-Correlation Tree Families (CatBoost AFT, XGB AFT/Cox, LGB, ET) ===", flush=True)
t0 = time.time()
from catboost import CatBoostRegressor, Pool
import xgboost as xgb
import lightgbm as lgb

def make_aft_bounds(t, e, shift=0.0):
    ts = np.maximum(t - shift, 1.0)
    lo = ts.copy()
    hi = np.where(e == 1, ts, -1.0)  # CatBoost uses -1 for +inf
    return np.column_stack([lo, hi])

def cb_aft(X, t, e, Xv, *_, dist="Normal", l2=45.0, depth=3, iters=550, lr=0.02, rsm=0.35, shift=0.0, scale=1.0):
    y = make_aft_bounds(t, e, shift=shift)
    # Use log-scale bounds? CatBoost SurvivalAft takes raw positive T (internally logs it)
    p = CatBoostRegressor(
        loss_function=f"SurvivalAft:dist={dist};scale={scale}",
        iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
        rsm=rsm, subsample=0.75, bootstrap_type="Bernoulli",
        random_seed=42, thread_count=4, verbose=0,
    )
    p.fit(X, y)
    return -p.predict(Xv)  # higher log-time = lower risk

def xgb_aft(X, t, e, Xv, *_, dist="normal", scale=1.2, l2=30.0, depth=2, rounds=500, lr=0.015, shift=99.0):
    ts = np.maximum(t - shift, 1.0)
    dtr = xgb.DMatrix(X)
    dtr.set_float_info("label_lower_bound", ts)
    dtr.set_float_info("label_upper_bound", np.where(e == 1, ts, np.inf))
    dva = xgb.DMatrix(Xv)
    bst = xgb.train({
        "objective": "survival:aft", "aft_loss_distribution": dist,
        "aft_loss_distribution_scale": scale, "max_depth": depth,
        "min_child_weight": 20, "lambda": l2, "alpha": 1.0,
        "subsample": 0.75, "colsample_bytree": 0.30, "eta": lr,
        "tree_method": "hist", "nthread": 4, "seed": 42, "verbosity": 0,
    }, dtr, num_boost_round=rounds)
    return -bst.predict(dva)

def xgb_cox(X, t, e, Xv, *_, l2=30.0, depth=2, rounds=450, lr=0.015):
    y = np.where(e == 1, t, -t)
    dtr = xgb.DMatrix(X, label=y)
    dva = xgb.DMatrix(Xv)
    bst = xgb.train({
        "objective": "survival:cox", "max_depth": depth,
        "min_child_weight": 20, "lambda": l2, "alpha": 1.0,
        "subsample": 0.75, "colsample_bytree": 0.30, "eta": lr,
        "tree_method": "hist", "nthread": 4, "seed": 42, "verbosity": 0,
    }, dtr, num_boost_round=rounds)
    return bst.predict(dva)

def lgb_borda(X, t, e, Xv, *_, l2=40.0, rounds=450, lr=0.015):
    y = make_borda_target(t, e)
    dtr = lgb.Dataset(X, label=y)
    bst = lgb.train({
        "objective": "regression", "max_depth": 2, "num_leaves": 4,
        "min_child_samples": 35, "lambda_l2": l2, "lambda_l1": 1.0,
        "subsample": 0.75, "subsample_freq": 1, "colsample_bytree": 0.30,
        "learning_rate": lr, "n_jobs": 4, "seed": 42, "verbose": -1,
    }, dtr, num_boost_round=rounds)
    return bst.predict(Xv)

def et_borda(X, t, e, Xv, *_):
    y = make_borda_target(t, e)
    m = ExtraTreesRegressor(n_estimators=350, max_depth=7, min_samples_leaf=14, max_features=0.30, random_state=42, n_jobs=1)
    return m.fit(X, y).predict(Xv)

for nm, fn in [
    ("cb_aft_norm_l45_d3_s0", lambda X,t,e,Xv,*_: cb_aft(X,t,e,Xv, dist="Normal", l2=45, depth=3, iters=550, lr=0.02, shift=0.0)),
    ("cb_aft_norm_l45_d3_s99", lambda X,t,e,Xv,*_: cb_aft(X,t,e,Xv, dist="Normal", l2=45, depth=3, iters=550, lr=0.02, shift=99.0)),
    ("cb_aft_logi_l50_d3_s99", lambda X,t,e,Xv,*_: cb_aft(X,t,e,Xv, dist="Logistic", l2=50, depth=3, iters=550, lr=0.02, shift=99.0, scale=0.8)),
    ("cb_aft_norm_l60_d4_s0", lambda X,t,e,Xv,*_: cb_aft(X,t,e,Xv, dist="Normal", l2=60, depth=4, iters=500, lr=0.02, shift=0.0)),
    ("xgb_aft_logi_d2_l30", lambda X,t,e,Xv,*_: xgb_aft(X,t,e,Xv, dist="logistic", scale=0.9, l2=30, depth=2, rounds=500)),
    ("xgb_aft_norm_d2_l30", lambda X,t,e,Xv,*_: xgb_aft(X,t,e,Xv, dist="normal", scale=1.2, l2=30, depth=2, rounds=500)),
    ("xgb_cox_d2_l35", lambda X,t,e,Xv,*_: xgb_cox(X,t,e,Xv, l2=35, depth=2, rounds=450)),
    ("lgb_borda_d2_l40", lambda X,t,e,Xv,*_: lgb_borda(X,t,e,Xv, l2=40, rounds=450)),
    ("et_borda_d7_l14", et_borda),
]:
    oofs[nm] = score_vec(nm, run_cv(feat_v3, fs_full_v3, "std", fn))
print(f"  [Section D took {time.time()-t0:.1f}s]", flush=True)

os.makedirs(os.path.join(os.path.dirname(__file__), "..", "models"), exist_ok=True)
np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp8_oofs_5x10.npz"), **oofs)
print("Saved models/exp8_oofs_5x10.npz!")
