import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore, to_rank01
from models import fit_predict_model

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_LOG = os.path.join(os.path.dirname(__file__), "..", "reports", "exp2.txt")

t0 = time.time()
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].values.astype(np.float64)
E = main_tr["PROGRESS"].values.astype(np.int32)
proxies = make_domain_proxies(main_tr, feat_tr)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
print(f"Built V2 features: {feat_tr.shape} in {time.time()-t0:.2f}s", flush=True)

# Curated V2 domain-invariant compact set (~145 cols, strong clinical coverage, no raw noise)
s1_v2 = [c for c in [
    # Age & menopause
    "agegroup", "age_cap4", "age_sq", "age_lt50", "age_50_60", "age_60_70", "age_70_80", "age_young", "age_old", "is_premeno",
    # Staging & DFI
    "stage_init", "is_denovo", "is_recurrent", "stage_init_rec_only", "stage_progressed",
    "rec_dfi_decay_1y", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_dfi_inv",
    "rec_relapse_lt2y", "rec_relapse_2_5y", "rec_relapse_lt5y", "rec_relapse_gte10y",
    # Mets
    "loc", "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
    "n_meta_sites", "n_meta_gte2", "n_meta_gte3", "bone_only", "non_bone_meta",
    "liver_or_cns", "liver_and_multi", "liver_and_bone", "liver_x_recurrent", "visceral_proxy", "any_cns",
    # Receptors & grade
    "rec_her2", "pr_neg", "er_neg", "double_hr_pos", "pr_neg_x_liver",
    "histgrad", "histgrad_high", "histgrad_low", "histgrad_x_liver",
    # Therapy & AE
    "therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo", "n_therapies",
    "ae_any_action", "ae_action_1", "ae_action_2",
    # Summary counts (shared)
    "sae_count_log", "sae_any", "ctc_count_log", "ctc_any", "mh_count_log", "cm_count_log",
    "sae_ctc_ratio", "cm_mh_ratio", "cm_minus_mh_log", "mh_soc_n_unique", "sae_unmapped_any",
    # PriorMED overall
    "pm_has", "pm_n_regimens", "pm_n_classes", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
    "pm_bresp_pd", "pm_bresp_pr_pd", "pm_bresp_cr", "pm_set_adj", "pm_set_neoadj", "pm_set_other",
    "pm_cls_1", "pm_cls_2", "pm_cls_3", "pm_cls_4", "pm_cls_5",
    "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_inv",
    "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_tot_dur_log", "pm_last_start_decay_5y",
    # Pure ET & ESMO resistance
    "et_has", "et_n_lines", "et_n_classes", "et_multi_line", "et_ongoing", "et_prog_disc",
    "et_tot_dur_log", "et_tfi_decay_6m", "et_tfi_decay_1y", "et_tfi_decay_2y", "et_tfi_decay_5y", "et_tfi_inv",
    "et_end_lt1y", "et_end_lt2y", "et_end_lt5y", "et_primary_res", "et_secondary_res",
    "et_dur_div_dfi", "et_has_ai_like", "et_has_tam_like", "et_cls2_decay_3y", "et_cls3_decay_3y",
    "et_resistant_any", "et_resistant_x_liver", "prior_ai_to_fulv", "prior_ai_to_nsai", "et_and_chemo",
    # Pure Chemo
    "ch_has", "ch_n_regimens", "ch_neoadj", "ch_adj", "ch_tfi_decay_3y", "ch_tfi_decay_5y",
    # PriorRAD & SUR
    "pr_has", "pr_recent_decay_3y", "pr_loc_thorax", "pr_set_other",
    "ps_has", "ps_recent_decay_5y", "ps_recent_decay_2y", "ps_resid_yes", "prior_multimodal",
    # Longitudinal ECOG
    "ecog_first", "ecog_last", "ecog_max", "ecog_mean", "ecog_delta", "ecog_std",
    "ecog_bsl", "ecog_late", "ecog_ontx_delta", "ecog_worsened", "ecog_last_gte1", "ecog_last_gte2", "ecog_ever_gte1", "ecog_x_liver",
    # Longitudinal VS
    "sbp_first", "sbp_last", "sbp_mean", "sbp_bsl", "sbp_late", "sbp_std",
    "dbp_last", "dbp_mean", "pp_first", "pp_last", "pp_mean", "pp_late", "pp_ratio_sbp", "map_last",
    "hr_last", "hr_mean", "hr_std", "pooled_hr_last", "pooled_hr_mean", "pooled_hr_delta",
    "pooled_shock_last", "pooled_shock_mean", "shock_last",
    "wt_last", "wt_pct_delta", "wt_ontx_pct", "wt_loss_gt3pct", "bmi_last", "bmi_low", "bmi_dev25_sq", "ht_med",
    # Longitudinal QoL
    "qs1_s1_mean", "qs1_s2_mean", "qs1_s3_mean", "qs2_s4_mean", "qs2_s5_mean",
    "qs1_s1_first", "qs1_s2_first", "qs1_s3_first", "qs2_s4_first", "qs2_s5_first",
    "qol_func_mean", "qol_symp_mean", "qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_comp_risk_max",
    "qol_x_ecog", "physio_risk_proxy",
    # Longitudinal ECG (shared only)
    "ecg_rr_last", "ecg_rr_mean", "ecg_qtcf_last", "ecg_qtcf_max", "ecg_qtcf_delta", "ecg_qtcf_ontx_delta", "ecg_qtcf_gt450", "ecg_qt_last",
] if c in nonconst]

# Shared MedDRA columns
mhsoc = [c for c in feat_tr.columns if c.startswith("MHSOC_") and c in nonconst and (feat_tr[c] > 0).sum() >= 25]
ctcsoc = [c for c in feat_tr.columns if c.startswith("CTCSOC_") and c in nonconst and (feat_tr[c] > 0).sum() >= 20]
saesoc = [c for c in feat_tr.columns if c.startswith("SAESOC_") and c in nonconst and (feat_tr[c] > 0).sum() >= 15]
mhhlg = [c for c in feat_tr.columns if c.startswith("MHHLG_") and c in nonconst and (feat_tr[c] > 0).sum() >= 40]
prop_mhsoc = [c for c in feat_tr.columns if c.startswith("prop_MHSOC_") and c in nonconst and (feat_tr[c] > 0).sum() >= 25]
cmatc = [c for c in feat_tr.columns if c.startswith("CMATC_") and c in nonconst and (feat_tr[c] > 0).sum() >= 20]
s2_ecg = [c for c in ["ecg_qrs_last", "ecg_qrs_mean", "ecg_pr_last", "ecg_pr_mean"] if c in nonconst]

s1_v2_soc = s1_v2 + mhsoc + ctcsoc + saesoc
s2_v2 = s1_v2 + mhsoc + ctcsoc + saesoc + cmatc + s2_ecg

# Grouped L2 penalty weights (heavier penalty on noisy MedDRA / CMATC!)
cw_s1 = {c: 1.0 for c in s1_v2}
for c in mhsoc + ctcsoc + saesoc:
    cw_s1[c] = 8.0
cw_s2 = dict(cw_s1)
for c in cmatc:
    cw_s2[c] = 5.0
for c in s2_ecg:
    cw_s2[c] = 3.0

svd_s1 = [(mhsoc, 4), (ctcsoc + saesoc, 3), (mhhlg, 4)]
svd_s2 = [(mhsoc, 4), (ctcsoc + saesoc, 3), (cmatc, 4)]

print(f"s1_v2={len(s1_v2)}, s1_v2_soc={len(s1_v2_soc)}, s2_v2={len(s2_v2)}, cmatc={len(cmatc)}", flush=True)

splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)

def run(label, spec, cols):
    t0 = time.time()
    rep_oofs = []
    for r, folds in enumerate(splits):
        oof = np.zeros(len(T), dtype=np.float64)
        for tr_i, va_i in folds:
            p, _ = fit_predict_model(spec, feat_tr.iloc[tr_i], feat_tr.iloc[va_i], None, T[tr_i], E[tr_i], cols, seed=42 + r * 37)
            oof[va_i] = p
        rep_oofs.append(oof)
    avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
    ca = concordance_index(T, E, avg)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
    line = f"{label:32s} p={len(cols):3d} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {time.time()-t0:4.1f}s"
    print(line, flush=True)
    return line, avg

exps = [
    # 1. CoxPH Ridge & scaling sweep
    ("cox_s1_std_a3", {"type": "cox_ridge", "alpha": 3.0, "scale": "std"}, s1_v2),
    ("cox_s1_std_a6", {"type": "cox_ridge", "alpha": 6.0, "scale": "std"}, s1_v2),
    ("cox_s1_std_a12", {"type": "cox_ridge", "alpha": 12.0, "scale": "std"}, s1_v2),
    ("cox_s1_rg_a6", {"type": "cox_ridge", "alpha": 6.0, "scale": "rankgauss"}, s1_v2),
    ("cox_s1_svd_a6", {"type": "cox_ridge", "alpha": 6.0, "scale": "std", "svd_blocks": svd_s1}, s1_v2),
    ("cox_s1_grp_a4", {"type": "cox_ridge", "alpha": 4.0, "scale": "std", "col_weights": cw_s1}, s1_v2_soc),
    ("cox_s2_grp_a4", {"type": "cox_ridge", "alpha": 4.0, "scale": "std", "col_weights": cw_s2}, s2_v2),
    ("cox_s2_svd_a6", {"type": "cox_ridge", "alpha": 6.0, "scale": "std", "svd_blocks": svd_s2}, s1_v2),
    # 2. Pairwise RankNet Ridge
    ("rank_s1_std_a1.5", {"type": "rank_ridge", "alpha": 1.5, "scale": "std"}, s1_v2),
    ("rank_s1_rg_a1.5", {"type": "rank_ridge", "alpha": 1.5, "scale": "rankgauss"}, s1_v2),
    ("rank_s1_grp_a1.5", {"type": "rank_ridge", "alpha": 1.5, "scale": "std", "col_weights": cw_s1}, s1_v2_soc),
    ("rank_s2_grp_a1.5", {"type": "rank_ridge", "alpha": 1.5, "scale": "std", "col_weights": cw_s2}, s2_v2),
    # 3. Discrete-time & KM/Borda Ridge
    ("dt_s1_C0.003", {"type": "dt_logreg", "n_bins": 8, "C": 0.003, "scale": "std"}, s1_v2),
    ("km_ridge_s1_a1500", {"type": "ridge", "target": "km", "alpha": 1500.0}, s1_v2),
    ("borda_ridge_s1_a1500", {"type": "ridge", "target": "borda", "alpha": 1500.0}, s1_v2),
    # 4. Kernel Ridge & SVR (smooth nonlinear!)
    ("krr_km_rbf_a3", {"type": "krr", "target": "km", "kernel": "rbf", "alpha": 3.0}, s1_v2),
    ("krr_borda_rbf_a3", {"type": "krr", "target": "borda", "kernel": "rbf", "alpha": 3.0}, s1_v2),
    ("krr_mart_rbf_a3", {"type": "krr", "target": "mart", "kernel": "rbf", "alpha": 3.0}, s1_v2),
    ("krr_borda_rbf_a8", {"type": "krr", "target": "borda", "kernel": "rbf", "alpha": 8.0}, s1_v2),
    ("svr_borda_C0.1", {"type": "svr", "target": "borda", "C": 0.1, "eps": 0.05}, s1_v2),
    ("svr_km_C0.1", {"type": "svr", "target": "km", "C": 0.1, "eps": 0.05}, s1_v2),
    # 5. ExtraTrees (n_jobs=1, fast!)
    ("et_mart_s1", {"type": "et", "target": "mart", "n_estimators": 200, "leaf": 12, "mf": 0.2}, s1_v2),
    ("et_km_s1", {"type": "et", "target": "km", "n_estimators": 200, "leaf": 12, "mf": 0.2}, s1_v2),
    ("et_borda_s1", {"type": "et", "target": "borda", "n_estimators": 200, "leaf": 12, "mf": 0.2}, s1_v2),
    ("et_borda_s2", {"type": "et", "target": "borda", "n_estimators": 200, "leaf": 14, "mf": 0.18}, s2_v2),
    # 6. LightGBM (strongly regularized)
    ("lgb_km_s1", {"type": "lgb", "target": "km", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.25}, s1_v2),
    ("lgb_borda_s1", {"type": "lgb", "target": "borda", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.25}, s1_v2),
    ("lgb_mart_s1", {"type": "lgb", "target": "mart", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.25}, s1_v2),
    # 7. XGBoost Cox & AFT (heavily regularized + base_score + T vs T-99!)
    ("xgb_cox_s1_reg", {"type": "xgb_cox", "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.25}, s1_v2),
    ("xgb_cox_s2_reg", {"type": "xgb_cox", "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.25}, s2_v2),
    ("xgb_aft_s1_T", {"type": "xgb_aft", "dist": "normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.25}, s1_v2),
    ("xgb_aft_s1_T99", {"type": "xgb_aft", "dist": "normal", "aft_scale": 1.4, "shift": 99.0, "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.25}, s1_v2),
    # 8. CatBoost SurvivalAft (our exp1 star!)
    ("cb_aft_s1_T", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 400, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, s1_v2),
    ("cb_aft_s1_T99", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.4, "shift": 99.0, "rounds": 400, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, s1_v2),
    ("cb_aft_s2_T", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 400, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, s2_v2),
]

lines = []
oofs = {}
for label, spec, cols in exps:
    ln, oof = run(label, spec, cols)
    lines.append(ln)
    oofs[label] = oof

np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp2_oofs.npz"), **oofs)
with open(OUT_LOG, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("DONE! Saved to", OUT_LOG, flush=True)
