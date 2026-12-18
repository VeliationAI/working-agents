import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore, to_rank01
from models import fit_predict_model, preprocess_fold, CoxPHRidge

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].values.astype(np.float64)
E = main_tr["PROGRESS"].values.astype(np.int32)
proxies = make_domain_proxies(main_tr, feat_tr)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)

# Winning strong blocks (without the 162 noisy redundant VS/QoL/ECG cols)
strong_core = [c for c in [
    # Demo
    "agegroup", "age_cap4", "age_sq", "age_lt50", "age_50_60", "age_60_70", "age_70_80", "age_young", "age_old", "is_premeno",
    # Stage & DFI
    "stage_init", "is_denovo", "is_recurrent", "stage_init_rec_only", "stage_progressed",
    "rec_dfi_decay_1y", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_dfi_inv",
    "rec_relapse_lt2y", "rec_relapse_2_5y", "rec_relapse_lt5y", "rec_relapse_gte10y",
    # Mets
    "loc", "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
    "n_meta_sites", "n_meta_gte2", "n_meta_gte3", "bone_only", "non_bone_meta",
    "liver_or_cns", "liver_and_multi", "liver_and_bone", "liver_x_recurrent", "visceral_proxy", "any_cns",
    # Bio
    "rec_her2", "pr_neg", "er_neg", "double_hr_pos", "pr_neg_x_liver",
    "histgrad", "histgrad_high", "histgrad_low", "histgrad_x_liver",
    # Therapy & AE & counts (minimal)
    "therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo",
    "ae_action_1", "ae_action_2",
    "sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "cm_mh_ratio", "cm_minus_mh_log", "sae_ctc_ratio",
] if c in nonconst]

# De-duplicated prior blocks
prior_all = list(dict.fromkeys([c for c in feat_tr.columns if (
    c.startswith(("pm_", "et_", "ch_", "pr_", "ps_", "prior_")) and c in nonconst
)]))

# Clean ECOG (12 cols, no raw count/day)
ecog_clean = [c for c in [
    "ecog_first", "ecog_last", "ecog_max", "ecog_mean", "ecog_delta",
    "ecog_bsl", "ecog_late", "ecog_ontx_delta", "ecog_worsened",
    "ecog_last_gte1", "ecog_last_gte2", "ecog_ever_gte1", "ecog_x_liver",
] if c in nonconst]

# Distilled VS / QoL / ECG (ONLY highest-signal non-redundant summaries!)
vs_distilled = [c for c in ["sbp_last", "pp_last", "pooled_hr_last", "pooled_shock_last", "bmi_last", "wt_pct_delta", "wt_loss_gt3pct"] if c in nonconst]
qol_distilled = [c for c in ["qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_func_mean", "qol_symp_mean"] if c in nonconst]
ecg_distilled = [c for c in ["ecg_rr_last", "ecg_qtcf_last", "ecg_qtcf_max", "ecg_qtcf_delta"] if c in nonconst]

mhsoc = [c for c in feat_tr.columns if c.startswith("MHSOC_") and (feat_tr[c] > 0).sum() >= 25]
ctcsoc = [c for c in feat_tr.columns if c.startswith("CTCSOC_") and (feat_tr[c] > 0).sum() >= 20]
cmatc = [c for c in feat_tr.columns if c.startswith("CMATC_") and (feat_tr[c] > 0).sum() >= 20]

# Remove any duplicate column names
def uniq(lst):
    return list(dict.fromkeys(lst))

fs_no_vqe = uniq(strong_core + prior_all + ecog_clean)
fs_dist = uniq(strong_core + prior_all + ecog_clean + vs_distilled + qol_distilled + ecg_distilled)
fs_dist_no_vs = uniq(strong_core + prior_all + ecog_clean + qol_distilled + ecg_distilled)
fs_dist_no_qol = uniq(strong_core + prior_all + ecog_clean + vs_distilled + ecg_distilled)
fs_dist_no_ecg = uniq(strong_core + prior_all + ecog_clean + vs_distilled + qol_distilled)
fs_dist_soc = uniq(fs_dist + mhsoc + ctcsoc)
fs_dist_s2 = uniq(fs_dist + mhsoc + ctcsoc + cmatc + ["ecg_qrs_last", "ecg_pr_last"])

# Ultra-lean distilled set (no collinear duplicates inside prior!)
prior_lean = [c for c in [
    "pm_has", "pm_n_regimens", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
    "pm_bresp_pd", "pm_bresp_pr_pd", "pm_set_neoadj", "pm_set_other",
    "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_inv",
    "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_last_start_decay_5y",
    "et_has", "et_n_lines", "et_multi_line", "et_prog_disc", "et_tot_dur_log",
    "et_tfi_decay_1y", "et_tfi_decay_2y", "et_tfi_decay_5y",
    "et_primary_res", "et_secondary_res", "et_dur_div_dfi",
    "et_has_ai_like", "et_cls2_decay_3y", "et_cls3_decay_3y",
    "et_resistant_any", "et_resistant_x_liver", "prior_ai_to_fulv", "et_and_chemo",
    "ch_has", "ch_neoadj", "ch_tfi_decay_3y", "ch_tfi_decay_5y",
    "pr_has", "pr_recent_decay_3y", "pr_loc_thorax", "pr_set_other",
    "ps_has", "ps_recent_decay_5y", "ps_recent_decay_2y", "ps_resid_yes", "prior_multimodal",
] if c in nonconst]
fs_lean = uniq(strong_core + prior_lean + ecog_clean + vs_distilled + qol_distilled + ecg_distilled)
fs_lean_no_vs = uniq(strong_core + prior_lean + ecog_clean + qol_distilled + ecg_distilled)

print(f"Sizes: no_vqe={len(fs_no_vqe)}, dist={len(fs_dist)}, lean={len(fs_lean)}, dist_soc={len(fs_dist_soc)}, dist_s2={len(fs_dist_s2)}", flush=True)

# 3 repeats x 10 folds (30 folds)
splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)

def run(label, spec, cols):
    t0 = time.time()
    rep_oofs = []
    for r, folds in enumerate(splits):
        oof = np.zeros(len(T))
        for tr_i, va_i in folds:
            p, _ = fit_predict_model(spec, feat_tr.iloc[tr_i], feat_tr.iloc[va_i], None, T[tr_i], E[tr_i], cols, seed=42+r*37)
            oof[va_i] = p
        rep_oofs.append(oof)
    avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
    ca = concordance_index(T, E, avg)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
    print(f"{label:30s} p={len(cols):3d} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {time.time()-t0:4.1f}s", flush=True)
    return avg

print("\n=== Feature Set Comparison (CoxRidge a=2.5, clip_q=0.01) ===", flush=True)
for nm, cols in [
    ("no_vqe", fs_no_vqe),
    ("dist (v+q+e)", fs_dist),
    ("dist_no_vs", fs_dist_no_vs),
    ("dist_no_qol", fs_dist_no_qol),
    ("dist_no_ecg", fs_dist_no_ecg),
    ("lean (v+q+e)", fs_lean),
    ("lean_no_vs", fs_lean_no_vs),
]:
    run(f"cox_{nm}", {"type": "cox_ridge", "alpha": 2.5}, cols)

print("\n=== Grouped-L2 / Diverse Models on fs_lean & fs_dist ===", flush=True)
cw_soc = {c: (1.0 if c in fs_dist else 10.0) for c in fs_dist_soc}
cw_s2 = {c: (1.0 if c in fs_dist else (6.0 if c.startswith("CMATC_") else 10.0)) for c in fs_dist_s2}

oofs = {}
models = [
    ("cox_lean_std_a1.5", {"type": "cox_ridge", "alpha": 1.5, "scale": "std"}, fs_lean),
    ("cox_lean_std_a3.0", {"type": "cox_ridge", "alpha": 3.0, "scale": "std"}, fs_lean),
    ("cox_lean_rg_a3.0", {"type": "cox_ridge", "alpha": 3.0, "scale": "rankgauss"}, fs_lean),
    ("cox_dist_std_a2.5", {"type": "cox_ridge", "alpha": 2.5, "scale": "std"}, fs_dist),
    ("cox_dist_rg_a2.5", {"type": "cox_ridge", "alpha": 2.5, "scale": "rankgauss"}, fs_dist),
    ("cox_soc_grp_a2.5", {"type": "cox_ridge", "alpha": 2.5, "col_weights": cw_soc}, fs_dist_soc),
    ("cox_s2_grp_a2.5", {"type": "cox_ridge", "alpha": 2.5, "col_weights": cw_s2}, fs_dist_s2),
    ("rank_lean_std_a1.0", {"type": "rank_ridge", "alpha": 1.0, "scale": "std"}, fs_lean),
    ("rank_lean_rg_a1.0", {"type": "rank_ridge", "alpha": 1.0, "scale": "rankgauss"}, fs_lean),
    ("rank_dist_rg_a1.0", {"type": "rank_ridge", "alpha": 1.0, "scale": "rankgauss"}, fs_dist),
    ("rank_soc_grp_a1.0", {"type": "rank_ridge", "alpha": 1.0, "col_weights": cw_soc}, fs_dist_soc),
    ("rank_s2_grp_a1.0", {"type": "rank_ridge", "alpha": 1.0, "col_weights": cw_s2}, fs_dist_s2),
    ("dt_lean_C0.004", {"type": "dt_logreg", "n_bins": 8, "C": 0.004}, fs_lean),
    ("km_ridge_lean_a800", {"type": "ridge", "target": "km", "alpha": 800.0}, fs_lean),
    ("borda_ridge_lean_a800", {"type": "ridge", "target": "borda", "alpha": 800.0}, fs_lean),
    ("na_ridge_lean_a800", {"type": "ridge", "target": "na", "alpha": 800.0}, fs_lean),
    # Centered Kernel Ridge (RBF) & SVR!
    ("krr_km_lean_a5", {"type": "krr", "target": "km", "kernel": "rbf", "alpha": 5.0}, fs_lean),
    ("krr_borda_lean_a5", {"type": "krr", "target": "borda", "kernel": "rbf", "alpha": 5.0}, fs_lean),
    ("krr_mart_lean_a5", {"type": "krr", "target": "mart", "kernel": "rbf", "alpha": 5.0}, fs_lean),
    ("krr_borda_lean_rg_a5", {"type": "krr", "target": "borda", "kernel": "rbf", "alpha": 5.0, "scale": "rankgauss"}, fs_lean),
    ("krr_km_dist_a5", {"type": "krr", "target": "km", "kernel": "rbf", "alpha": 5.0}, fs_dist),
    ("svr_borda_lean_C0.08", {"type": "svr", "target": "borda", "C": 0.08, "eps": 0.05}, fs_lean),
    ("svr_km_lean_C0.08", {"type": "svr", "target": "km", "C": 0.08, "eps": 0.05}, fs_lean),
    # Tree families (OMP=1, super clean & heavily regularized!)
    ("et_mart_lean", {"type": "et", "target": "mart", "n_estimators": 250, "leaf": 12, "mf": 0.25}, fs_lean),
    ("et_km_lean", {"type": "et", "target": "km", "n_estimators": 250, "leaf": 12, "mf": 0.25}, fs_lean),
    ("et_borda_lean", {"type": "et", "target": "borda", "n_estimators": 250, "leaf": 12, "mf": 0.25}, fs_lean),
    ("lgb_km_lean", {"type": "lgb", "target": "km", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.3}, fs_lean),
    ("lgb_borda_lean", {"type": "lgb", "target": "borda", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.3}, fs_lean),
    ("xgb_cox_lean_d2", {"type": "xgb_cox", "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
    ("xgb_cox_lean_d1", {"type": "xgb_cox", "rounds": 400, "lr": 0.01, "depth": 1, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
    ("xgb_aft_lean_T", {"type": "xgb_aft", "dist": "normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
    ("xgb_aft_lean_T99", {"type": "xgb_aft", "dist": "normal", "aft_scale": 1.4, "shift": 99.0, "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
    ("cb_aft_lean_T", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 450, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, fs_lean),
    ("cb_aft_lean_T99", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.4, "shift": 99.0, "rounds": 450, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, fs_lean),
    ("cb_aft_lean_d2", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 500, "lr": 0.02, "depth": 2, "l2": 30, "rsm": 0.35}, fs_lean),
]

for nm, spec, cols in models:
    oofs[nm] = run(nm, spec, cols)

np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp3_oofs.npz"), **oofs)
print("SAVED exp3_oofs.npz", flush=True)
