import os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata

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

# Compact universal oncology view (~48 core clinical predictors)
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
])
print(f"compact_cols: {len(compact_cols)}")

splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

def eval_c(nm, cols, fn):
    reps = np.zeros((4, len(T)))
    for r, ti, vi in flat:
        Xtr, Xva, _ = s2.preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_tr.iloc[:1], cols, "std", 0.01)
        reps[r, vi] = fn(Xtr, T[ti], E[ti], Xva)
    v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
    print(f"  {nm:26s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f}")
    return v

v_comp_aft = eval_c("compact_aft_logi_a0.3", compact_cols, lambda X,t,e,Xv: Xv @ s2.fit_aft_ridge(X,t,e,"logistic",0.3,99.0))
v_comp_aft5 = eval_c("compact_aft_logi_a0.5", compact_cols, lambda X,t,e,Xv: Xv @ s2.fit_aft_ridge(X,t,e,"logistic",0.5,99.0))
v_comp_t3 = eval_c("compact_aft_t3_a0.3", compact_cols, lambda X,t,e,Xv: Xv @ s2.fit_aft_ridge(X,t,e,"t3",0.3,99.0))
v_comp_cox = eval_c("compact_cox_a0.8", compact_cols, lambda X,t,e,Xv: Xv @ s2.fit_cox_ridge(X,t,e,0.8))
def _kaft(X,t,e,Xv):
    Zt, Zv, _ = s2.spectral_map(X, Xv, Xv[:1], "poly2", 1.0, 180)
    return Zv @ s2.fit_aft_ridge(Zt,t,e,"logistic",0.01,99.0)
v_comp_kp2 = eval_c("compact_kaft_p2", compact_cols, _kaft)

# Combine with exp10b + exp12
e10 = np.load(os.path.join(BASE, "models", "exp10b_oofs_4x5.npz"))
e12 = np.load(os.path.join(BASE, "models", "exp12_oofs_4x5.npz"))
def r01(x): return (rankdata(x) - 0.5) / len(x)

print("\n=== Combined Blend Check (4x5-fold CV) ===")
for nm, v in [
    ("e10_LIN_QOLV3", 0.5*r01(e10["aft_qolv3"]) + 0.5*r01(e10["kaft_p2_qolv3"])),
    ("+ECG50(0.08)+VS80(0.05)", 0.43*r01(e10["aft_qolv3"]) + 0.44*r01(e10["kaft_p2_qolv3"]) + 0.08*r01(e12["exp_ecg_a50"]) + 0.05*r01(e12["exp_vs_a80"])),
    ("+COMPACT(0.25)+ECG+VS", 0.30*r01(e10["aft_qolv3"]) + 0.32*r01(e10["kaft_p2_qolv3"]) + 0.15*r01(v_comp_aft5) + 0.10*r01(v_comp_kp2) + 0.08*r01(e12["exp_ecg_a50"]) + 0.05*r01(e12["exp_vs_a80"])),
    ("+RCTW(0.15)+COMPACT+E+V", 0.25*r01(e10["aft_qolv3"]) + 0.27*r01(e10["kaft_p2_qolv3"]) + 0.12*r01(e12["aft_rct_weighted"]) + 0.13*r01(v_comp_aft5) + 0.10*r01(v_comp_kp2) + 0.08*r01(e12["exp_ecg_a50"]) + 0.05*r01(e12["exp_vs_a80"])),
    ("+12%TREE+COMPACT+E+V", 0.24*r01(e10["aft_qolv3"]) + 0.26*r01(e10["kaft_p2_qolv3"]) + 0.10*r01(e12["aft_rct_weighted"]) + 0.10*r01(v_comp_aft5) + 0.06*r01(v_comp_kp2) + 0.05*r01(e10["cb_aft_norm"]) + 0.03*r01(e10["ipcw_cb"]) + 0.02*r01(e10["dthaz_cb"]) + 0.02*r01(e10["xgb_cox_d2"]) + 0.07*r01(e12["exp_ecg_a50"]) + 0.05*r01(e12["exp_vs_a80"])),
]:
    print(f"  {nm:26s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f}")
