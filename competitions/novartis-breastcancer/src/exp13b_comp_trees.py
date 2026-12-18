import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from catboost import CatBoostRegressor, CatBoostClassifier
import xgboost as xgb

os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")
feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
feat_full, _, _ = bf_full(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_full)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
def uniq(lst): return [c for c in dict.fromkeys(lst) if c in nonconst]

compact_cols = uniq([
    "age_cap4", "age_sq", "is_premeno",
    "stage_init", "is_denovo", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_relapse_lt5y",
    "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
    "n_meta_sites", "bone_only", "liver_or_cns", "visceral_proxy", "any_cns",
    "rec_her2", "pr_neg", "er_neg", "histgrad", "histgrad_high",
    "therapy_fulv", "therapy_nsai", "therapy_sai",
    "pm_has", "pm_ongoing", "pm_prog_disc", "pm_tfi_decay_2y", "pm_tfi_decay_5y",
    "et_has", "et_n_lines", "et_tot_dur_log", "et_tfi_decay_2y", "et_tfi_decay_5y", "et_resistant_any", "et_has_ai_like",
    "ch_has", "ch_neoadj", "ch_tfi_decay_5y",
    "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_dur_log", "v3_last_et_prog", "v3_ch_before_et",
    "pr_has", "v3_pr_ln", "v3_pr_palliative", "ps_has", "ps_recent_decay_5y",
    "ecog_last", "ecog_max", "ecog_delta", "v3_ecog_ewm60",
    "qol_comp_risk", "qol_comp_risk_last", "qol_comp_risk_delta",
    "sbp_last", "pp_last", "pooled_hr_last", "wt_pct_delta", "bmi_last",
])
print(f"compact_cols (with 5 VS): {len(compact_cols)}", flush=True)
splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

def eval_raw(nm, fn):
    t0 = time.time()
    reps = np.zeros((4, len(T)))
    for r, ti, vi in flat:
        Xt = feat_tr.iloc[ti][compact_cols].to_numpy(float)
        Xv = feat_tr.iloc[vi][compact_cols].to_numpy(float)
        reps[r, vi] = fn(Xt, T[ti], E[ti], Xv, r)
    v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
    print(f"  {nm:24s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f} [{time.time()-t0:.1f}s]", flush=True)
    return v

def cb_aft_c(Xt, t, e, Xv, r):
    y = np.column_stack([t, np.where(e==1, t, -1.0)])
    return -CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=420, depth=3, learning_rate=0.022, l2_leaf_reg=35, rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+r, thread_count=4, verbose=0, allow_writing_files=False).fit(Xt, y).predict(Xv)

def xgb_cox_c(Xt, t, e, Xv, r):
    bst = xgb.train({"objective":"survival:cox","max_depth":2,"min_child_weight":12,"lambda":12,"alpha":0.5,"subsample":0.75,"colsample_bytree":0.40,"eta":0.02,"tree_method":"hist","nthread":4,"seed":42+r,"verbosity":0}, xgb.DMatrix(Xt, label=np.where(e==1,t,-t)), num_boost_round=320)
    return bst.predict(xgb.DMatrix(Xv))

def ipcw_cb_c(Xt, t, e, Xv, r):
    ps = []
    for h in (249.0, 399.0, 639.0):
        sel = (t >= h) | ((e == 1) & (t < h))
        y = ((e == 1) & (t < h))[sel].astype(int)
        w = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
        ps.append((rankdata(CatBoostClassifier(iterations=220, depth=3, learning_rate=0.032, l2_leaf_reg=20, rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+r, thread_count=4, verbose=0, allow_writing_files=False).fit(Xt[sel], y, sample_weight=w).predict_proba(Xv)[:,1])-0.5)/len(Xv))
    return np.mean(ps, axis=0)

v_cb = eval_raw("comp_cb_aft_norm_l35", cb_aft_c)
v_xgb = eval_raw("comp_xgb_cox_d2_l12", xgb_cox_c)
v_ipcw = eval_raw("comp_ipcw_cb_l20", ipcw_cb_c)
np.savez(os.path.join(BASE, "models", "exp13b_comp_trees.npz"), cb=v_cb, xgb=v_xgb, ipcw=v_ipcw)
