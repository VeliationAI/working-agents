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
OUT_LOG = os.path.join(os.path.dirname(__file__), "..", "reports", "exp1.txt")

feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].values.astype(np.float64)
E = main_tr["PROGRESS"].values.astype(np.int32)
proxies = make_domain_proxies(main_tr, feat_tr)

# Also trial-completeness mask (has VS, ECOG, ECG, QS1)
complete_mask = (
    feat_tr["wt_last"].notna()
    & feat_tr["ecog_last"].notna()
    & feat_tr["ecg_hr_last"].notna()
    & feat_tr["qs1_s1_mean"].notna()
).to_numpy()
proxies["complete"] = complete_mask

nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)

s1_compact = [c for c in [
    "age_cap4", "agegroup", "age_young", "is_premeno",
    "is_denovo", "is_recurrent", "stage_init",
    "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_inv", "rec_relapse_lt5y", "rec_relapse_2_5y",
    "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
    "n_meta_sites", "bone_only", "non_bone_meta", "liver_or_cns", "liver_and_multi", "liver_x_recurrent", "any_cns", "loc",
    "rec_her2", "pr_neg", "er_neg", "double_hr_pos", "pr_neg_x_liver",
    "histgrad", "histgrad_high", "histgrad_low", "histgrad_x_liver",
    "therapy_fulv", "therapy_nsai", "therapy_chemo",
    "ae_any_action", "ae_action_1", "ae_action_2",
    "sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "sae_ctc_ratio",
    "pm_has", "pm_n_regimens", "pm_n_classes", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
    "pm_bresp_pd", "pm_bresp_pr_pd", "pm_set_neoadj", "pm_set_other",
    "pm_cls_2", "pm_cls_3", "pm_cls_5",
    "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_inv",
    "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_tot_dur_log",
    "pm_last_start_decay_5y", "pm_primary_et_res", "pm_secondary_et_res",
    "pm_cls2_tfi_decay_3y", "pm_cls3_tfi_decay_3y", "pm_cls5_tfi_decay_3y",
    "et_resistant_any", "et_resistant_x_liver",
    "pr_has", "pr_recent_decay_3y", "pr_loc_thorax",
    "ps_has", "ps_recent_decay_5y",
    "ecog_first", "ecog_last", "ecog_max", "ecog_mean", "ecog_delta", "ecog_worsened", "ecog_last_gte1", "ecog_x_liver",
    "sbp_first", "sbp_last", "sbp_mean", "pp_first", "pp_last", "pp_mean", "map_last",
    "hr_last", "pooled_hr_last", "pooled_hr_mean", "pooled_hr_delta", "pooled_shock_last", "shock_last",
    "wt_last", "bmi_last", "wt_pct_delta", "wt_loss_gt3pct", "bmi_low",
    "qs1_s1_mean", "qs1_s2_mean", "qs1_s3_mean", "qs2_s4_mean", "qs2_s5_mean",
    "qol_func_mean", "qol_symp_mean", "qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta",
    "ecg_rr_last", "ecg_qtcf_last", "ecg_qtcf_max", "ecg_qtcf_delta", "ecg_qtcf_gt450",
] if c in nonconst]

s1_base = [c for c in (meta["core_inv"] + meta["prior_inv"] + meta["long_inv"]) if c in nonconst]
meddra_25 = [c for c in meta["meddra_shared"] if c in nonconst and (feat_tr[c].fillna(0) > 0).sum() >= 25]
cmatc_act = [c for c in meta["s2_only"] if c.startswith("CMATC_") and c in nonconst]
s2_no_sched = s1_compact + meddra_25 + cmatc_act + [c for c in ["ecg_qrs_last", "ecg_pr_last"] if c in nonconst]
s2_full = s1_base + meddra_25 + [c for c in meta["s2_only"] if c in nonconst]

# Ultra-tight clinical core (~45 features, minimal collinearity, max domain transfer!)
s1_tight = [c for c in [
    "age_cap4", "agegroup", "is_premeno",
    "is_denovo", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_relapse_2_5y", "stage_init",
    "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
    "n_meta_sites", "bone_only", "any_cns", "loc",
    "rec_her2", "pr_neg", "er_neg", "histgrad", "histgrad_x_liver",
    "therapy_fulv", "therapy_nsai", "ae_action_1", "ae_action_2",
    "sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log",
    "pm_has", "pm_n_regimens", "pm_prog_disc", "pm_bresp_pd", "pm_ongoing",
    "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_end_lt2y", "pm_end_lt5y",
    "pm_cls_2", "pm_cls_3", "pm_cls_5", "pm_set_neoadj", "et_resistant_any",
    "pr_has", "ps_has",
    "ecog_last", "ecog_max", "ecog_delta", "ecog_x_liver",
    "sbp_last", "pp_last", "pooled_hr_last", "pooled_shock_last", "bmi_last", "wt_pct_delta",
    "qol_comp_risk", "qol_func_mean", "qol_symp_mean",
    "ecg_rr_last", "ecg_qtcf_last", "ecg_qtcf_delta",
] if c in nonconst]

# 2 repeats x 10 folds for fast screening (20 folds)
splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=2, seed=42)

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

experiments = [
    # Linear / Cox / Rank / DT on s1_tight & s1_compact
    ("cox_tight_a1", {"type": "cox_ridge", "alpha": 1.0}, s1_tight),
    ("cox_tight_a3", {"type": "cox_ridge", "alpha": 3.0}, s1_tight),
    ("cox_compact_a2", {"type": "cox_ridge", "alpha": 2.0}, s1_compact),
    ("cox_compact_a5", {"type": "cox_ridge", "alpha": 5.0}, s1_compact),
    ("rank_tight_a0.5", {"type": "rank_ridge", "alpha": 0.5}, s1_tight),
    ("rank_tight_a1.5", {"type": "rank_ridge", "alpha": 1.5}, s1_tight),
    ("rank_compact_a1.0", {"type": "rank_ridge", "alpha": 1.0}, s1_compact),
    ("dt_tight_C0.01", {"type": "dt_logreg", "n_bins": 8, "C": 0.01}, s1_tight),
    ("dt_compact_C0.005", {"type": "dt_logreg", "n_bins": 8, "C": 0.005}, s1_compact),
    ("km_ridge_tight_a300", {"type": "ridge", "target": "km", "alpha": 300.0}, s1_tight),
    ("km_ridge_compact_a800", {"type": "ridge", "target": "km", "alpha": 800.0}, s1_compact),
    ("borda_ridge_tight_a300", {"type": "ridge", "target": "borda", "alpha": 300.0}, s1_tight),
    ("mart_ridge_tight_a300", {"type": "ridge", "target": "mart", "alpha": 300.0}, s1_tight),
    ("na_ridge_tight_a300", {"type": "ridge", "target": "na", "alpha": 300.0}, s1_tight),
    # XGB Cox & AFT
    ("xgb_cox_tight_d1", {"type": "xgb_cox", "depth": 1, "rounds": 450, "mcw": 10, "l2": 10}, s1_tight),
    ("xgb_cox_tight_d2", {"type": "xgb_cox", "depth": 2, "rounds": 300, "mcw": 12, "l2": 12}, s1_tight),
    ("xgb_cox_compact_d2", {"type": "xgb_cox", "depth": 2, "rounds": 300, "mcw": 12, "l2": 15}, s1_compact),
    ("xgb_cox_compact_d3", {"type": "xgb_cox", "depth": 3, "rounds": 220, "mcw": 15, "l2": 18}, s1_compact),
    ("xgb_cox_s2ns_d2", {"type": "xgb_cox", "depth": 2, "rounds": 300, "mcw": 12, "l2": 15}, s2_no_sched),
    ("xgb_aft_norm_tight_d2", {"type": "xgb_aft", "dist": "normal", "scale": 1.2, "depth": 2, "rounds": 300, "l2": 15}, s1_tight),
    ("xgb_aft_log_tight_d2", {"type": "xgb_aft", "dist": "logistic", "scale": 1.0, "depth": 2, "rounds": 300, "l2": 15}, s1_tight),
    ("xgb_aft_ext_tight_d2", {"type": "xgb_aft", "dist": "extreme", "scale": 1.0, "depth": 2, "rounds": 300, "l2": 15}, s1_tight),
    ("xgb_aft_norm_compact_d2", {"type": "xgb_aft", "dist": "normal", "scale": 1.2, "depth": 2, "rounds": 300, "l2": 15}, s1_compact),
    # CatBoost Cox & AFT
    ("cb_cox_tight_d2", {"type": "cb_cox", "depth": 2, "rounds": 500, "l2": 20}, s1_tight),
    ("cb_cox_tight_d3", {"type": "cb_cox", "depth": 3, "rounds": 450, "l2": 25}, s1_tight),
    ("cb_cox_compact_d3", {"type": "cb_cox", "depth": 3, "rounds": 450, "l2": 25}, s1_compact),
    ("cb_cox_s2ns_d3", {"type": "cb_cox", "depth": 3, "rounds": 450, "l2": 25}, s2_no_sched),
    ("cb_aft_norm_tight_d3", {"type": "cb_aft", "dist": "Normal", "scale": 1.2, "depth": 3, "rounds": 450, "l2": 25}, s1_tight),
    ("cb_aft_log_tight_d3", {"type": "cb_aft", "dist": "Logistic", "scale": 1.0, "depth": 3, "rounds": 450, "l2": 25}, s1_tight),
    # LightGBM
    ("lgb_km_tight", {"type": "lgb", "target": "km", "depth": 2, "leaves": 5, "rounds": 300, "mcs": 40, "l2": 20}, s1_tight),
    ("lgb_borda_tight", {"type": "lgb", "target": "borda", "depth": 2, "leaves": 5, "rounds": 300, "mcs": 40, "l2": 20}, s1_tight),
    ("lgb_mart_tight", {"type": "lgb", "target": "mart", "depth": 2, "leaves": 5, "rounds": 300, "mcs": 40, "l2": 20}, s1_tight),
    ("lgb_na_tight", {"type": "lgb", "target": "na", "depth": 2, "leaves": 5, "rounds": 300, "mcs": 40, "l2": 20}, s1_tight),
    ("lgb_borda_compact", {"type": "lgb", "target": "borda", "depth": 2, "leaves": 5, "rounds": 300, "mcs": 40, "l2": 25}, s1_compact),
    # ExtraTrees & RF
    ("et_mart_tight", {"type": "et", "target": "mart", "leaf": 12, "mf": 0.25, "depth": 10}, s1_tight),
    ("et_km_tight", {"type": "et", "target": "km", "leaf": 12, "mf": 0.25, "depth": 10}, s1_tight),
    ("et_borda_tight", {"type": "et", "target": "borda", "leaf": 12, "mf": 0.25, "depth": 10}, s1_tight),
    ("et_mart_compact", {"type": "et", "target": "mart", "leaf": 12, "mf": 0.20, "depth": 10}, s1_compact),
    ("et_borda_s2ns", {"type": "et", "target": "borda", "leaf": 14, "mf": 0.20, "depth": 10}, s2_no_sched),
    ("rf_borda_tight", {"type": "rf", "target": "borda", "leaf": 14, "mf": 0.25, "depth": 8}, s1_tight),
    # Also check S2_full & S2_no_sched with Cox & RankNet
    ("cox_s2ns_a5", {"type": "cox_ridge", "alpha": 5.0}, s2_no_sched),
    ("cox_s2ns_a10", {"type": "cox_ridge", "alpha": 10.0}, s2_no_sched),
    ("cox_s2full_a10", {"type": "cox_ridge", "alpha": 10.0, "miss_flags": True}, s2_full),
]

lines = []
oofs = {}
for label, spec, cols in experiments:
    line, oof = run(label, spec, cols)
    lines.append(line)
    oofs[label] = oof

# Simple equal-weight blend of top S1 diverse families
s1_top = [
    "cox_tight_a3", "rank_tight_a0.5", "dt_tight_C0.01", "borda_ridge_tight_a300",
    "xgb_cox_tight_d2", "xgb_aft_norm_tight_d2", "cb_cox_tight_d3", "cb_aft_norm_tight_d3",
    "lgb_borda_tight", "et_mart_tight", "et_borda_tight",
]
b_z = np.mean([to_zscore(oofs[k]) for k in s1_top], axis=0)
b_r = np.mean([to_rank01(oofs[k]) for k in s1_top], axis=0)
for nm, b in [("BLEND_S1_ZSCORE", b_z), ("BLEND_S1_RANK", b_r)]:
    ca = concordance_index(T, E, b)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], b[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], b[proxies["complete"]])
    ln = f"\n{nm:32s}       | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f}"
    print(ln, flush=True)
    lines.append(ln)

# Save OOFs for blending analysis
np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp1_oofs.npz"), **oofs)
with open(OUT_LOG, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("Saved to", OUT_LOG)
